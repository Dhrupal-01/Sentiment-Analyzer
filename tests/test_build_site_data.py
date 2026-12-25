"""scripts/build_site_data.py: the site's data, built from reports/ and data/ (ADR-072).

The tests build from a copy of the real inputs in a temporary folder, change one input, and
check what the script makes of it. The test that the committed copy is current is in
test_site_data_current.py.
"""

import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Any

import pytest
import scripts.build_site_data as site

ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> list[str]:
    """Every file the real build reads."""
    inputs = site.Inputs(ROOT)
    site.build(ROOT, inputs)
    return [*inputs.read, str(site.SCHEMA)]


INPUTS = _inputs()


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A copy of the inputs, to change one at a time."""
    for name in INPUTS:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def _edit(root: Path, name: Path | str, change: Any) -> None:
    path = root / name
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _numbers(value: Any, ints: bool) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, float) or (ints and isinstance(value, int)):
        return [value]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v, ints)]
    if isinstance(value, list):
        return [n for v in value for n in _numbers(v, ints)]
    return []


def test_every_fraction_in_the_data_is_a_value_of_an_input(tree: Path) -> None:
    """Nothing is computed or typed: each non-integer number is copied from a report."""
    data = site.build(tree)
    found: set[float] = set()
    for source in data["sources"]:
        if source["path"].endswith(".json"):
            found.update(_numbers(json.loads((tree / source["path"]).read_text()), ints=False))
    copied = _numbers(data, ints=False)
    assert copied
    assert [n for n in copied if n not in found] == []


def test_lists_every_input_with_its_sha256(tree: Path) -> None:
    data = site.build(tree)
    listed = {s["path"]: s["sha256"] for s in data["sources"]}
    assert set(listed) == set(INPUTS) - {str(site.SCHEMA)}
    for path, sha in listed.items():
        assert sha == hashlib.sha256((tree / path).read_bytes()).hexdigest()


def test_the_same_inputs_give_the_same_text(tree: Path) -> None:
    assert site.dumps(site.build(tree)) == site.dumps(site.build(tree))


def test_a_changed_input_changes_its_hash_and_its_value(tree: Path) -> None:
    before = site.build(tree)

    def change(d: dict[str, Any]) -> None:
        d["results"]["onnx_int8"]["macro_f1"] = 0.8962

    _edit(tree, site.ONNX_CHECK, change)
    after = site.build(tree)
    assert after["live_model"]["macro_f1_int8"] == 0.8962
    sha = {s["path"]: s["sha256"] for s in after["sources"]}
    assert (
        sha[str(site.ONNX_CHECK)]
        != {s["path"]: s["sha256"] for s in before["sources"]}[str(site.ONNX_CHECK)]
    )


def test_models_are_ordered_by_sentfin_macro_f1_and_the_default_is_kept(tree: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        for e in d["sentfin_single_test"]:
            if e["model_name"] == "vader":
                e["metrics"]["macro_f1"] = 0.99

    _edit(tree, site.BENCHMARK, change)
    data = site.build(tree)
    ids = [m["id"] for m in data["models"]]
    assert ids[0] == "vader"
    scores = {r["model"]: r["sentfin"]["macro_f1"] for r in data["results"]["domain_gap"]["rows"]}
    assert [scores[k] for k in ids] == sorted(scores.values(), reverse=True)
    assert data["default_model"] == "fine_tuned_sentfin"
    assert [r["model"] for r in data["results"]["domain_gap"]["rows"]] == ids
    # Each model's labels stay with it when the order changes.
    sentfin = data["explore"]["sets"][0]
    assert sentfin["models"] == ids


def _not_on_sentfin(model: str, reason: str | None) -> Any:
    def change(d: dict[str, Any]) -> None:
        d[site.SENTFIN_TEST_KEY] = [e for e in d[site.SENTFIN_TEST_KEY] if e["model_name"] != model]
        if reason is not None:
            d["not_run"][model] = reason

    return change


def test_a_model_the_benchmark_lists_as_not_run_stays_in_table_1_as_not_run(tree: Path) -> None:
    _edit(tree, site.BENCHMARK, _not_on_sentfin("majority", "could not load: test"))
    data = site.build(tree)
    rows = {r["model"]: r for r in data["results"]["domain_gap"]["rows"]}
    assert rows["majority"]["sentfin"] is None
    assert [m["id"] for m in data["models"]][-1] == "majority"


def test_a_model_neither_scored_nor_listed_as_not_run_is_refused(tree: Path) -> None:
    _edit(tree, site.BENCHMARK, _not_on_sentfin("majority", None))
    with pytest.raises(site.SiteDataError, match="majority"):
        site.build(tree)


def test_each_items_labels_are_the_models_own(tree: Path) -> None:
    data = site.build(tree)
    benchmark = json.loads((tree / site.BENCHMARK).read_text())
    for shown, key in zip(
        data["explore"]["sets"], ("sentfin_single_test", "financial_phrasebank"), strict=True
    ):
        for model_index, model in enumerate(shown["models"]):
            entry = next(e for e in benchmark[key] if e["model_name"] == model)
            labels = dict(zip(entry["item_ids"], entry["predicted_labels"], strict=True))
            assert all(i["predictions"][model_index] == labels[i["id"]] for i in shown["items"])


def test_models_trained_on_sentfin_have_no_phrasebank_score_or_drop(tree: Path) -> None:
    rows = {r["model"]: r for r in site.build(tree)["results"]["domain_gap"]["rows"]}
    for key in ("fine_tuned_sentfin", "tfidf_logreg_sentfin"):
        assert rows[key]["phrasebank"] is None and rows[key]["phrasebank_status"] == "not_scored"
        assert rows[key]["drop"] is None and rows[key]["drop_status"] == "not_scored"
    assert rows["finbert"]["phrasebank_status"] == "contaminated"
    assert rows["finbert"]["drop_status"] == "not_reported"
    assert "ADR-049" in rows["finbert"]["drop_reason"]
    assert rows["fine_tuned"]["drop"]["kind"] == "main"


def test_seed_statistics_of_other_weights_are_refused(tree: Path) -> None:
    rows = {r["model"]: r for r in site.build(tree)["results"]["domain_gap"]["rows"]}
    assert rows["fine_tuned_sentfin"]["seeds"] is not None

    def change(d: dict[str, Any]) -> None:
        d["best_checkpoint_sha256"] = "0" * 64

    _edit(tree, site.SENTFIN_SEEDS, change)
    with pytest.raises(site.SiteDataError, match="seeds"):
        site.build(tree)


def test_a_model_scored_on_other_items_is_refused(tree: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        d["sentfin_single_test"][0]["item_ids"][0] = -1

    _edit(tree, site.BENCHMARK, change)
    with pytest.raises(site.SiteDataError, match="scored other items"):
        site.build(tree)


def test_gold_labels_must_match_the_data(tree: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        first = d["financial_phrasebank"][0]
        first["true_labels"][0] = "negative" if first["true_labels"][0] != "negative" else "neutral"

    _edit(tree, site.BENCHMARK, change)
    with pytest.raises(site.SiteDataError, match="gold labels"):
        site.build(tree)


def test_the_six_main_faithfulness_comparisons_are_kept_apart(tree: Path) -> None:
    faith = site.build(tree)["results"]["faithfulness"]
    main = [c for c in faith["comparisons"] if c["kind"] == "main"]
    assert [c["id"] for c in main] == [1, 2, 3, 4, 5, 6]
    assert all(c["id"] is None for c in faith["comparisons"] if c["kind"] == "exploratory")
    # Only the pairs of the main comparisons, as Table 3 shows them: no random baseline pair.
    assert not any("random" in (c["a"], c["b"]) for c in faith["comparisons"])
    assert {c["type"] for c in faith["comparisons"] if c["kind"] == "exploratory"} == {
        "methods",
        "sets_exact_bounds",
    }


def test_a_missing_main_comparison_is_refused(tree: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        d["results"]["comparisons"] = [
            c for c in d["results"]["comparisons"] if c.get("id") != "main_5"
        ]

    _edit(tree, site.FAITHFULNESS, change)
    with pytest.raises(site.SiteDataError, match="not 1 to 6"):
        site.build(tree)


def test_approximations_are_labelled(tree: Path) -> None:
    methods = {m["key"]: m for m in site.build(tree)["results"]["faithfulness"]["methods"]}
    assert methods["integrated_gradients"]["approximation"]
    assert methods["shap"]["approximation"]
    assert methods["occlusion"]["approximation"] is None


def test_explanations_take_their_scores_from_the_faithfulness_run(tree: Path) -> None:
    data = site.build(tree)
    items = data["explore"]["explanations"]["items"]
    assert len(items) == 400
    first = items[0]
    run = json.loads(
        (
            tree / site.HEADLINE_RECORDS.format(model=first["model"], set="sentfin_single_test")
        ).read_text()
    )
    record = next(r for r in run["records"] if r["id"] == first["id"])
    assert first["comprehensiveness"]["shap"] == record["methods"]["shap"]["comprehensiveness"]
    assert first["bounds"] == record["bounds"]["source"]
    assert len(first["words"]) == len(first["weights"]["occlusion"])


def test_explanations_of_a_changed_run_are_refused(tree: Path) -> None:
    path = tree / site.HEADLINE_RECORDS.format(model="fine_tuned", set="sentfin_single_test")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(site.SiteDataError, match="changed since recompute"):
        site.build(tree)


def _items(data: dict[str, Any], model: str) -> list[dict[str, Any]]:
    return [i for i in data["explore"]["explanations"]["items"] if i["model"] == model]


def test_every_highlight_shown_passed_its_check(tree: Path) -> None:
    items = site.build(tree)["explore"]["explanations"]["items"]
    assert all(i["weights"] is not None for i in items)


def test_a_model_that_failed_the_recompute_check_keeps_its_scores_without_highlights(
    tree: Path,
) -> None:
    def change(d: dict[str, Any]) -> None:
        d["models"]["fine_tuned"]["check"]["passed"] = False

    _edit(tree, site.EXPLANATIONS, change)
    data = site.build(tree)
    failed = _items(data, "fine_tuned")
    assert len(failed) == 200
    assert all(i["weights"] is None and i["comprehensiveness"]["shap"] for i in failed)
    assert all(i["weights"] is not None for i in _items(data, "fine_tuned_sentfin"))


def test_a_headline_whose_replay_missed_keeps_its_scores_without_highlights(tree: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        first = d["models"]["fine_tuned_sentfin"]["records"][0]
        first["replay_gap"]["shap"] = d["settings"]["tolerance"] * 2

    _edit(tree, site.EXPLANATIONS, change)
    items = _items(site.build(tree), "fine_tuned_sentfin")
    assert items[0]["weights"] is None and items[0]["comprehensiveness"]
    assert all(i["weights"] is not None for i in items[1:])


@pytest.mark.parametrize("report", [site.ONNX_CHECK, site.BROWSER_CHECK])
def test_a_failed_demo_check_is_refused(tree: Path, report: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        d["passed"] = False

    _edit(tree, report, change)
    with pytest.raises(site.SiteDataError, match="did not pass"):
        site.build(tree)


def test_the_browser_check_must_be_of_the_measured_file(tree: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        d["provenance"]["onnx_sha256"] = "0" * 64

    _edit(tree, site.BROWSER_CHECK, change)
    with pytest.raises(site.SiteDataError, match="different files"):
        site.build(tree)


def test_each_macro_f1_and_its_interval_come_from_their_own_fields(tree: Path) -> None:
    benchmark = json.loads((tree / site.BENCHMARK).read_text())
    entries = {
        key: {e["model_name"]: e["metrics"] for e in benchmark[key]}
        for key in (site.FPB_KEY, site.SENTFIN_TEST_KEY)
    }
    rows = site.build(tree)["results"]["domain_gap"]["rows"]
    for row in rows:
        for column, key in (("phrasebank", site.FPB_KEY), ("sentfin", site.SENTFIN_TEST_KEY)):
            if row[column] is None:
                continue
            metrics = entries[key][row["model"]]
            low, high = metrics["bootstrap_ci_macro_f1"]
            assert row[column] == {"macro_f1": metrics["macro_f1"], "ci_low": low, "ci_high": high}


def test_the_live_model_takes_each_number_from_its_own_field(tree: Path) -> None:
    onnx = json.loads((tree / site.ONNX_CHECK).read_text())
    browser = json.loads((tree / site.BROWSER_CHECK).read_text())
    live = site.build(tree)["live_model"]
    assert live["bytes"] == onnx["files"]["int8"]["bytes"]
    assert live["headlines"] == onnx["results"]["headlines"]
    assert live["macro_f1_pytorch"] == onnx["results"]["pytorch"]["macro_f1"]
    assert live["macro_f1_int8"] == onnx["results"]["onnx_int8"]["macro_f1"]
    assert live["macro_f1_drop"] == onnx["macro_f1_drop"]
    assert live["drop_limit"] == onnx["drop_limit"]
    assert live["labels_as_pytorch"] == onnx["results"]["onnx_int8"]["labels_as_pytorch"]
    checked = browser["results"]
    assert live["browser_check"] == {
        "headlines": checked["headlines"],
        "labels_equal": checked["labels_equal"],
        "largest_probability_gap": checked["largest_probability_gap"],
        "largest_weight_gap": checked["largest_weight_gap"],
        "tolerance": browser["settings"]["tolerance"],
    }


def test_a_model_whose_recomputed_labels_differ_from_the_run_shows_no_highlights(
    tree: Path,
) -> None:
    def change(d: dict[str, Any]) -> None:
        d["models"]["fine_tuned"]["labels_match_run"] = False

    _edit(tree, site.EXPLANATIONS, change)
    data = site.build(tree)
    assert all(i["weights"] is None for i in _items(data, "fine_tuned"))
    assert all(i["weights"] is not None for i in _items(data, "fine_tuned_sentfin"))


def _hub_check(tree: Path, change: Any = None) -> None:
    onnx = json.loads((tree / site.ONNX_CHECK).read_text())
    int8 = onnx["files"]["int8"]
    report = {
        "provenance": {"run_mode": "real", "onnx_sha256": int8["sha256"]},
        "repo": site.LIVE_MODEL_REPO,
        "revision": "c" * 40,
        "files": {int8["path_in_repo"]: {"bytes": int8["bytes"], "sha256": int8["sha256"]}},
        "problems": [],
        "passed": True,
    }
    if change:
        change(report)
    (tree / site.HUB_CHECK).write_text(json.dumps(report), encoding="utf-8")


def test_a_live_model_without_a_hub_check_is_refused(tree: Path) -> None:
    (tree / site.HUB_CHECK).unlink()
    with pytest.raises(site.SiteDataError, match="hub_check.json is missing"):
        site.build(tree)


def test_the_live_model_is_loaded_at_the_commit_the_hub_check_recorded(tree: Path) -> None:
    _hub_check(tree)
    data = site.build(tree)
    assert data["live_model"]["revision"] == "c" * 40
    assert str(site.HUB_CHECK) in {s["path"] for s in data["sources"]}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(passed=False), "did not pass"),
        (lambda r: r.update(repo="someone/else"), "another repository"),
        (lambda r: r["provenance"].update(onnx_sha256="0" * 64), "another file"),
        (lambda r: r.update(files={}), "another file"),
    ],
)
def test_a_hub_check_that_does_not_vouch_for_the_measured_file_is_refused(
    tree: Path, change: Any, message: str
) -> None:
    _hub_check(tree, change)
    with pytest.raises(site.SiteDataError, match=message):
        site.build(tree)


def test_live_model_examples_are_test_headlines_drawn_with_the_seed(tree: Path) -> None:
    live = site.build(tree)["live_model"]
    rows = site.Inputs(tree).jsonl(site.SENTFIN_DIR / "test.jsonl")
    texts = {r["id"]: r["text"] for r in rows}
    assert len(live["examples"]) == site.EXAMPLES
    assert all(texts[e["id"]] == e["text"] for e in live["examples"])
    drawn = random.Random(site.EXAMPLE_SEED).sample(rows, site.EXAMPLES)
    assert [e["id"] for e in live["examples"]] == [r["id"] for r in drawn]
    assert (
        live["bytes"] == json.loads((tree / site.ONNX_CHECK).read_text())["files"]["int8"]["bytes"]
    )


def test_datasets_carry_their_licences_and_whose_text_they_are(tree: Path) -> None:
    sets = {d["key"]: d for d in site.build(tree)["datasets"]}
    sentfin = sets["sentfin_single_test"]
    assert sentfin["licence_notice"] == (tree / site.SENTFIN_DIR / "LICENSE").read_text().strip()
    assert sentfin["text_owner"] == "The Economic Times"
    assert "CC BY-NC-SA 3.0" in sets["financial_phrasebank_test"]["licence"]


def test_data_that_does_not_match_the_schema_is_refused(tree: Path) -> None:
    def change(d: dict[str, Any]) -> None:
        d["properties"]["schema_version"]["const"] = 2

    _edit(tree, site.SCHEMA, change)
    with pytest.raises(site.SiteDataError, match="schema_version"):
        site.build(tree)


def test_validate_names_every_place_that_does_not_match() -> None:
    schema = json.loads((ROOT / site.SCHEMA).read_text())
    data = site.build(ROOT)
    data["live_model"]["bytes"] = "85 MB"
    data["unknown"] = 1
    with pytest.raises(site.SiteDataError) as error:
        site.validate(data, schema)
    assert "live_model/bytes" in str(error.value)
    assert "unknown" in str(error.value)


def test_main_writes_nothing_when_the_inputs_fail(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def change(d: dict[str, Any]) -> None:
        d["passed"] = False

    _edit(tree, site.ONNX_CHECK, change)
    monkeypatch.setattr(site, "ROOT", tree)
    assert site.main([]) == 1
    assert not (tree / site.OUTPUT).exists()
    assert "did not pass" in capsys.readouterr().err


def test_main_check_compares_without_writing(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(site, "ROOT", tree)
    assert site.main(["--check"]) == 1
    assert not (tree / site.OUTPUT).exists()
    assert site.main([]) == 0
    assert site.main(["--check"]) == 0
    output = tree / site.OUTPUT
    output.write_text(output.read_text().replace("0.0007", "0.0008"))
    assert site.main(["--check"]) == 1
    assert "is not what the inputs give" in capsys.readouterr().err

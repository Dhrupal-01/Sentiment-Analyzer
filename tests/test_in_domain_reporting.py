"""The synthetic dev set must never be evaluated or reported as in-domain news."""

import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml

from news_sentiment.evaluation.benchmarks import BenchmarkItem
from news_sentiment.evaluation.runner import BenchmarkRunner, ModelEvaluationOutput
from news_sentiment.models.base import Prediction, SentimentModel

SYNTHETIC_PATH = "data/benchmarks/synthetic_dev_set.jsonl"

# Conclusions that were typed into generators before any real in-domain data existed.
PREWRITTEN_FINDINGS = [
    "Linguistic Drivers",
    "Headline Domain Gap",
    "Syntactic Shift",
    "Cross-Topic Ambiguity",
    "Neutrality Imbalance",
    "punchy editorial syntax",
    "Broad news beats",
    "N=300",
    "General News Headlines",
]


class FixedModel(SentimentModel):
    """Test double that always predicts the same label."""

    @property
    def name(self) -> str:
        return "fixed"

    @property
    def version(self) -> str:
        return "1.0"

    def predict(self, texts: list[str]) -> list[Prediction]:
        return [
            Prediction(
                label="positive",
                score=0.5,
                probabilities={"positive": 0.75, "neutral": 0.0, "negative": 0.25},
            )
            for _ in texts
        ]


def _items(n: int) -> list[BenchmarkItem]:
    labels = ["positive", "neutral", "negative"]
    return [BenchmarkItem(id=i, text=f"headline {i}", label=labels[i % 3]) for i in range(n)]


def _evaluations(tmp_path: Path) -> dict[str, list[ModelEvaluationOutput]]:
    runner = BenchmarkRunner(output_dir=tmp_path)
    model = FixedModel()
    return {
        "financial_phrasebank": [
            runner.evaluate_model_on_dataset(model, "financial_phrasebank", _items(9))
        ],
        "in_domain": [runner.evaluate_model_on_dataset(model, "in_domain", _items(5))],
    }


def _training_summary() -> dict[str, Any]:
    metrics = {"accuracy_mean": 0.8, "accuracy_std": 0.01, "macro_f1_mean": 0.7}
    metrics["macro_f1_std"] = 0.01
    return {
        "provenance": {"run_mode": "real"},
        "mode": "real",
        "best_seed": 42,
        "validation_metrics": dict(metrics),
        "financial_phrasebank_test_metrics": dict(metrics),
        "in_domain_news_test_metrics": dict(metrics),
        "domain_gap": {
            "macro_f1_drop": 0.0,
            "accuracy_drop": 0.0,
            "relative_f1_degradation_pct": 0.0,
        },
        "per_seed_results": [
            {
                "seed": 42,
                "val_accuracy": 0.8,
                "val_macro_f1": 0.7,
                "test_accuracy": 0.8,
                "test_macro_f1": 0.7,
                "indomain_accuracy": 0.8,
                "indomain_macro_f1": 0.7,
            }
        ],
    }


def _assert_no_prewritten_findings(text: str) -> None:
    for phrase in PREWRITTEN_FINDINGS:
        assert phrase not in text, f"pre-written finding {phrase!r} in generated output"
    assert "In-Domain News" not in text


# --------------------------------------------------------------------------------------
# Bug 4: the synthetic set is not evaluated outside tests and not labelled as news
# --------------------------------------------------------------------------------------


def test_train_config_leaves_in_domain_path_unset() -> None:
    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    assert config["data"].get("in_domain_path") is None


def test_train_main_refuses_synthetic_in_domain_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.train as train

    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["data"]["in_domain_path"] = SYNTHETIC_PATH
    config["training"]["logging_dir"] = str(tmp_path / "logs")
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    calls: list[Any] = []
    monkeypatch.setattr(train, "run_hf_training", lambda **kw: calls.append(kw))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg_path)])

    assert train.main() != 0
    assert calls == []


def test_evaluate_main_does_not_evaluate_synthetic_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.evaluate as evaluate

    captured: dict[str, Any] = {}

    class StopAfterEvaluation(Exception):
        pass

    class RecordingRunner:
        def __init__(self, output_dir: Path) -> None:
            pass

        def run_all_evaluations(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            raise StopAfterEvaluation

    monkeypatch.setattr(evaluate, "init_db", lambda: None)
    monkeypatch.setattr(evaluate, "ensure_financial_phrasebank", lambda: {})
    monkeypatch.setattr(evaluate, "get_model", lambda name: FixedModel())
    monkeypatch.setattr(evaluate, "BenchmarkRunner", RecordingRunner)
    monkeypatch.chdir(Path.cwd())
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--models", "fixed", "--output-dir", str(tmp_path)],
    )

    with pytest.raises(StopAfterEvaluation):
        evaluate.main()

    for value in captured.values():
        assert "synthetic_dev_set" not in str(value)
    assert captured.get("reference_file") is None
    assert captured.get("in_domain_items") is None


def test_evaluate_main_refuses_synthetic_in_domain_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.evaluate as evaluate

    monkeypatch.setattr(evaluate, "init_db", lambda: None)
    monkeypatch.setattr(evaluate, "ensure_financial_phrasebank", lambda: {})
    monkeypatch.setattr(evaluate, "get_model", lambda name: FixedModel())
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--models", "fixed", "--output-dir", str(tmp_path)]
        + ["--in-domain-path", SYNTHETIC_PATH],
    )
    assert evaluate.main() != 0


def test_runner_skips_in_domain_without_explicit_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import news_sentiment.evaluation.runner as runner_mod

    def _no_db() -> Any:
        raise AssertionError("runner read in-domain labels from the database implicitly")

    monkeypatch.setattr(runner_mod, "get_db_session", _no_db)
    runner = BenchmarkRunner(output_dir=tmp_path)
    monkeypatch.setattr(runner, "load_financial_phrasebank_test", lambda: _items(6))

    results = runner.run_all_evaluations(models=[FixedModel()])

    assert "in_domain" not in results
    assert len(results["financial_phrasebank"]) == 1


def test_evaluation_docs_have_no_prewritten_findings(tmp_path: Path) -> None:
    from scripts.evaluate import build_evaluation_docs_markdown

    results = {k: [asdict(o) for o in v] for k, v in _evaluations(tmp_path).items()}
    doc = build_evaluation_docs_markdown(results, training_summary=_training_summary())

    _assert_no_prewritten_findings(doc)
    assert "In-domain headlines (N=5)" in doc


def test_runner_markdown_has_no_prewritten_findings(tmp_path: Path) -> None:
    runner = BenchmarkRunner(output_dir=tmp_path)
    md = runner.render_markdown_report(_evaluations(tmp_path), _training_summary())

    _assert_no_prewritten_findings(md)
    assert "In-domain headlines (N=5)" in md


def test_report_figures_have_no_prewritten_findings(tmp_path: Path) -> None:
    from scripts.report_figures import generate_benchmark_table, generate_multiseed_table

    results = {k: [asdict(o) for o in v] for k, v in _evaluations(tmp_path).items()}
    bench_latex, bench_md = generate_benchmark_table(results)
    seed_latex, seed_md = generate_multiseed_table(_training_summary())

    for text in (bench_latex, bench_md, seed_latex, seed_md):
        _assert_no_prewritten_findings(text)


# --------------------------------------------------------------------------------------
# Item 6: with no in-domain set, write null and leave the rows out everywhere
# --------------------------------------------------------------------------------------


def _summary_without_in_domain() -> dict[str, Any]:
    summary = _training_summary()
    summary["in_domain_news_test_metrics"] = None
    summary["domain_gap"] = None
    for row in summary["per_seed_results"]:
        row["indomain_accuracy"] = None
        row["indomain_macro_f1"] = None
    return summary


def _assert_no_in_domain_rows(text: str) -> None:
    lowered = text.lower()
    assert "in-domain acc" not in lowered
    assert "in-domain macro-f1" not in lowered
    assert "domain gap" not in lowered
    assert "macro-f1 drop" not in lowered


def test_run_hf_training_writes_null_without_in_domain_set(tmp_path: Path) -> None:
    from scripts.train import MetricLogger, run_hf_training

    from tests.tiny_roberta import (
        build_tiny_roberta,
        load_phrasebank_train,
        require_ml_stack,
        tiny_train_config,
    )

    require_ml_stack()
    base_dir = build_tiny_roberta(tmp_path / "tiny_base")
    config = tiny_train_config(base_dir, tmp_path)
    records = load_phrasebank_train()

    summary = run_hf_training(
        config=config,
        train_data=records[:32],
        val_data=records[32:48],
        test_data=records[48:64],
        indomain_data=None,
        logger=MetricLogger(tmp_path / "metrics.csv"),
    )

    assert summary["in_domain_news_test_metrics"] is None
    assert summary["domain_gap"] is None
    assert summary["financial_phrasebank_test_metrics"] is not None
    for row in summary["per_seed_results"]:
        assert row["indomain_macro_f1"] is None
        assert row["indomain_accuracy"] is None


def test_train_main_omits_in_domain_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import scripts.train as train

    with Path("configs/train.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["training"]["logging_dir"] = str(tmp_path / "logs")
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    monkeypatch.setattr(train, "run_hf_training", lambda **kw: _summary_without_in_domain())
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg_path)])

    assert train.main() == 0
    _assert_no_in_domain_rows(capsys.readouterr().out)


def test_evaluation_docs_omit_in_domain_rows_when_null(tmp_path: Path) -> None:
    from scripts.evaluate import build_evaluation_docs_markdown

    evaluations = _evaluations(tmp_path)
    del evaluations["in_domain"]
    results = {k: [asdict(o) for o in v] for k, v in evaluations.items()}
    doc = build_evaluation_docs_markdown(results, training_summary=_summary_without_in_domain())

    _assert_no_in_domain_rows(doc)
    assert "Seed `42`" in doc


def test_runner_markdown_omits_in_domain_rows_when_null(tmp_path: Path) -> None:
    evaluations = _evaluations(tmp_path)
    del evaluations["in_domain"]
    runner = BenchmarkRunner(output_dir=tmp_path)
    md = runner.render_markdown_report(evaluations, _summary_without_in_domain())

    _assert_no_in_domain_rows(md)
    assert "Seed `42`" in md


def test_model_card_omits_in_domain_rows_when_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import scripts.check_claims as check_claims

    (tmp_path / "training").mkdir()
    (tmp_path / "training" / "run_summary.json").write_text(
        json.dumps(_summary_without_in_domain()), encoding="utf-8"
    )
    monkeypatch.setattr(check_claims, "REPORTS_DIR", tmp_path)

    card = check_claims.generate_model_card_results()

    _assert_no_in_domain_rows(card)
    assert "FPB Test Macro-F1" in card


def test_multiseed_table_omits_in_domain_columns_when_null() -> None:
    from scripts.report_figures import generate_multiseed_table

    latex, md = generate_multiseed_table(_summary_without_in_domain())

    for text in (latex, md):
        _assert_no_in_domain_rows(text)
        assert "in-domain" not in text.lower()
    assert "Seed 42" in md


# --------------------------------------------------------------------------------------
# Item 7: synthetic articles stay out of seeding outside tests, exports and the runner
# --------------------------------------------------------------------------------------


class SeedingProceeded(Exception):
    pass


def _seed_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    import scripts.seed_in_domain_data as seed

    def _stop() -> None:
        raise SeedingProceeded

    monkeypatch.setattr(seed, "DATA_PATH", tmp_path / "synthetic_dev_set.jsonl")
    monkeypatch.setattr(seed, "init_db", _stop)
    return seed


@pytest.mark.parametrize("environment", [None, "development", "production"])
def test_seed_script_refuses_outside_testing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, environment: str | None
) -> None:
    seed = _seed_module(tmp_path, monkeypatch)
    if environment is None:
        monkeypatch.delenv("ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("ENVIRONMENT", environment)

    with pytest.raises(RuntimeError, match="ENVIRONMENT=testing"):
        seed.seed_in_domain_corpus()
    assert not (tmp_path / "synthetic_dev_set.jsonl").exists()


def test_seed_script_runs_when_testing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seed = _seed_module(tmp_path, monkeypatch)
    monkeypatch.setenv("ENVIRONMENT", "testing")

    with pytest.raises(SeedingProceeded):
        seed.seed_in_domain_corpus()


def _session_with_real_and_synthetic_articles() -> Any:
    from datetime import UTC, datetime

    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from news_sentiment.storage.database import init_db
    from news_sentiment.storage.models import Article, ArticleAnnotation

    engine = create_engine("sqlite:///:memory:")
    init_db(engine)
    session = Session(engine)
    for provider, title, day in [
        ("rss", "Real wire headline", 15),
        ("synthetic_dev_set", "Author-written headline", 15),
        ("synthetic_dev_set", "Another author-written headline", 16),
    ]:
        art = Article(
            title=title,
            normalized_title=title.lower(),
            url=f"https://example.test/{provider}/{title.replace(' ', '-')}",
            provider=provider,
            topic="markets",
            published_at=datetime(2026, 10, day, 8, 0, tzinfo=UTC),
        )
        session.add(art)
        session.flush()
        session.add(
            ArticleAnnotation(article_id=art.id, annotator_id="annotator_1", label="neutral")
        )
    session.commit()
    return session


def _patch_db_session(monkeypatch: pytest.MonkeyPatch, module: Any, session: Any) -> None:
    from contextlib import contextmanager

    @contextmanager
    def _session_scope() -> Any:
        yield session

    monkeypatch.setattr(module, "get_db_session", _session_scope)


def test_export_daily_excludes_synthetic_articles(tmp_path: Path) -> None:
    import scripts.export_daily as export_daily

    session = _session_with_real_and_synthetic_articles()
    count = export_daily.export_date(session, "2026-10-15", tmp_path)

    content = (tmp_path / "2026-10-15.csv").read_text(encoding="utf-8")
    assert count == 1
    assert "Real wire headline" in content
    assert "Author-written" not in content


def test_export_daily_all_skips_synthetic_only_dates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.export_daily as export_daily

    session = _session_with_real_and_synthetic_articles()
    _patch_db_session(monkeypatch, export_daily, session)
    monkeypatch.setattr(sys, "argv", ["export_daily.py", "--all", "--output-dir", str(tmp_path)])

    assert export_daily.main() == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-10-15.csv"]


def test_runner_excludes_synthetic_database_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import news_sentiment.evaluation.runner as runner_mod

    session = _session_with_real_and_synthetic_articles()
    _patch_db_session(monkeypatch, runner_mod, session)

    items = BenchmarkRunner(output_dir=tmp_path).load_in_domain_dataset(annotator_id="annotator_1")

    assert [it.text for it in items] == ["Real wire headline"]


def test_evaluate_main_records_every_model_it_did_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """benchmark_results.json must say which models did not run, and why.

    Models left out of --models are "not requested in this run"; a requested model that
    fails to load keeps its error; the in-domain benchmark is not run without a path.
    """
    import json

    import scripts.evaluate as evaluate

    def fake_get_model(name: str) -> SentimentModel:
        if name == "broken":
            raise RuntimeError("Transformers or PyTorch is not installed.")
        return FixedModel()

    monkeypatch.setattr(evaluate, "init_db", lambda: None)
    monkeypatch.setattr(evaluate, "ensure_financial_phrasebank", lambda: {})
    monkeypatch.setattr(evaluate, "get_model", fake_get_model)
    monkeypatch.setattr(evaluate, "list_models", lambda: ["broken", "fixed", "other"])
    monkeypatch.setattr(BenchmarkRunner, "load_financial_phrasebank_test", lambda self: _items(6))
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--models", "fixed,broken", "--output-dir", str(tmp_path)]
        + ["--docs-path", str(tmp_path / "EVALUATION.md"), "--no-sentfin"],
    )

    assert evaluate.main() == 0

    results = json.loads((tmp_path / "benchmark_results.json").read_text())
    assert [o["model_name"] for o in results["financial_phrasebank"]] == ["fixed"]
    assert results["not_run"] == {
        "broken": "Could not load: Transformers or PyTorch is not installed.",
        "other": "not requested in this run",
        "in_domain_benchmark": "not requested in this run (no --in-domain-path given)",
        "sentfin": "not requested in this run (--no-sentfin given)",
    }


def test_faithfulness_loads_only_requested_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unrequested models are not loaded and are recorded as not requested."""
    import scripts.faithfulness as faithfulness

    loaded: list[str] = []

    def fake_get_model(name: str) -> SentimentModel:
        loaded.append(name)
        if name == "broken":
            raise RuntimeError("no weights")
        return FixedModel()

    monkeypatch.setattr(faithfulness, "get_model", fake_get_model)
    monkeypatch.setattr(faithfulness, "list_models", lambda: ["broken", "fixed", "other"])

    models, skipped = faithfulness.ensure_models_available(["fixed", "broken"])

    assert sorted(loaded) == ["broken", "fixed"]
    assert list(models) == ["fixed"]
    assert skipped == {"broken": "Could not load: no weights", "other": "not requested in this run"}


def test_not_run_reasons_contain_no_local_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load error naming an absolute path must not publish it in reports/."""
    import json

    import scripts.evaluate as evaluate
    import scripts.faithfulness as faithfulness

    def fake_get_model(name: str) -> SentimentModel:
        if name == "broken":
            raise RuntimeError(f"no weights in '{Path.cwd().resolve()}/models/fine_tuned/best'")
        return FixedModel()

    for module in (evaluate, faithfulness):
        monkeypatch.setattr(module, "get_model", fake_get_model)
        monkeypatch.setattr(module, "list_models", lambda: ["broken", "fixed"])
    monkeypatch.setattr(evaluate, "init_db", lambda: None)
    monkeypatch.setattr(evaluate, "ensure_financial_phrasebank", lambda: {})
    monkeypatch.setattr(BenchmarkRunner, "load_financial_phrasebank_test", lambda self: _items(6))
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--models", "fixed,broken", "--output-dir", str(tmp_path)]
        + ["--docs-path", str(tmp_path / "EVALUATION.md"), "--no-sentfin"],
    )

    assert evaluate.main() == 0
    eval_reason = json.loads((tmp_path / "benchmark_results.json").read_text())["not_run"]
    _, faith_reasons = faithfulness.ensure_models_available(["fixed", "broken"])

    expected = "Could not load: no weights in 'models/fine_tuned/best'"
    assert eval_reason["broken"] == expected
    assert faith_reasons["broken"] == expected


def test_explainability_docs_describe_the_methods_as_implemented() -> None:
    """SHAP is a Permutation explainer over words and IG maps pieces by offsets (ADR-034/035)."""
    from scripts.faithfulness import build_explainability_docs_markdown

    doc = build_explainability_docs_markdown(faith_data={"models": {}}, not_run={}, case_studies=[])

    assert "Partition" not in doc
    assert "shap.explainers.Permutation" in doc
    assert "one player per word" in doc
    assert "character offsets" in doc
    assert "path-integral approximation fallback" not in doc


def test_case_study_headlines_come_from_the_benchmark_test_split() -> None:
    """Case studies are published as real headlines, so each must be a real benchmark sentence."""
    import json
    from pathlib import Path

    from scripts.faithfulness import CASE_STUDIES

    split = Path("data/benchmarks/financial_phrasebank/test.jsonl")
    real = {json.loads(line)["text"] for line in split.read_text().splitlines() if line.strip()}

    assert CASE_STUDIES
    assert [c["text"] for c in CASE_STUDIES if c["text"] not in real] == []


def test_evaluation_markdown_lists_every_model_that_did_not_run(tmp_path: Path) -> None:
    """A results table without the models that never ran must say that they never ran."""
    from scripts.evaluate import build_evaluation_docs_markdown

    not_run = {"roberta": "not requested in this run", "fine_tuned": "Could not load: x"}
    results = {k: [asdict(o) for o in v] for k, v in _evaluations(tmp_path).items()}
    results["not_run"] = not_run
    doc = build_evaluation_docs_markdown(results)
    md = BenchmarkRunner(output_dir=tmp_path).render_markdown_report(
        _evaluations(tmp_path), not_run=not_run
    )

    for text in (doc, md):
        assert "- `fine_tuned`: Could not load: x" in text
        assert "- `roberta`: not requested in this run" in text


def test_no_synthetic_sentence_appears_in_the_docs() -> None:
    """synthetic_dev_set.jsonl is for tests only, so no document may quote one of its sentences."""
    import json
    from pathlib import Path

    synthetic = Path("data/benchmarks/synthetic_dev_set.jsonl")
    sentences = [json.loads(line)["text"] for line in synthetic.read_text().splitlines() if line]
    documents = [Path("README.md"), *sorted(p for p in Path("docs").rglob("*") if p.is_file())]

    found = []
    for doc in documents:
        try:
            text = doc.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        found.extend(f"{doc}: {s}" for s in sentences if s in text)

    assert sentences
    assert found == []


def test_case_study_numbers_are_saved_in_the_faithfulness_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every number in the docs comes from reports/, the case-study scores included."""
    import json

    import scripts.faithfulness as faithfulness

    monkeypatch.setattr(faithfulness, "run_database_caching_exercise", lambda models: 0)
    monkeypatch.setattr(
        sys,
        "argv",
        ["faithfulness.py", "--models", "vader", "--sample-size", "3", "--random-samples", "2"]
        + ["--output-dir", str(tmp_path), "--docs-path", str(tmp_path / "EXPLAINABILITY.md")],
    )

    assert faithfulness.main() == 0

    saved = json.loads((tmp_path / "faithfulness_results.json").read_text())["case_studies"]
    doc = (tmp_path / "EXPLAINABILITY.md").read_text()
    assert [c["text"] for c in saved] == [c["text"] for c in faithfulness.CASE_STUDIES]
    for study in saved:
        for row in study["rows"]:
            assert row["model"] == "vader"
            attrs = ", ".join(f"`{t}`: {w:+.3f}" for t, w in row["top_attrs"])
            assert f"| {row['score']:+.3f} | {attrs} |" in doc


def test_evaluation_docs_give_the_split_counts_from_metadata() -> None:
    """The split protocol in EVALUATION.md is read from metadata.json, not typed in."""
    import json
    from pathlib import Path

    from scripts.evaluate import build_evaluation_docs_markdown

    meta = Path("data/benchmarks/financial_phrasebank/metadata.json")
    counts = json.loads(meta.read_text())["split_counts"]
    doc = build_evaluation_docs_markdown({})

    assert f"Train ({counts['train']:,} sentences)" in doc
    assert f"Validation ({counts['val']:,} sentences)" in doc
    assert f"Test ({counts['test']:,} sentences)" in doc

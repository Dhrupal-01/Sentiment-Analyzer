"""A fake model for the faithfulness tests, whose true word importances are known."""

from pathlib import Path
from typing import Any

from news_sentiment.explain.base import Explanation, TokenAttribution
from news_sentiment.explain.tokenizer import tokenize_with_spans
from news_sentiment.models.base import Prediction, SentimentModel

EFFECTS = {"up": 0.3, "gain": 0.2, "firm": 0.1}
# A second model's effects, ranked differently, so two fake models never score alike
OTHER_EFFECTS = {"up": 0.2, "gain": 0.35, "firm": 0.25}


class AdditiveModel(SentimentModel):
    """P(positive) = 0.1 + the sum of each word's effect: every word acts on its own, so the
    true importance of a word is its effect and nothing else.

    It counts its calls and records every text it scores; fail_on makes it raise on a text,
    as a lost Colab runtime would stop a run.
    """

    def __init__(self, fail_on: str | None = None, effects: dict[str, float] = EFFECTS) -> None:
        self.calls = 0
        self.texts: list[str] = []
        self.fail_on = fail_on
        self.effects = effects

    @property
    def name(self) -> str:
        return "additive"

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        if self.fail_on is not None and self.fail_on in texts:
            raise RuntimeError("runtime disconnected")
        self.calls += 1
        self.texts.extend(texts)
        out = []
        for t in texts:
            pos = 0.1 + sum(self.effects.get(w, 0.0) for w in t.split())
            probs = {"positive": pos, "neutral": 0.9 - pos, "negative": 0.1}
            label = max(probs, key=lambda k: probs[k])
            out.append(Prediction(label=label, score=pos - 0.1, probabilities=probs))  # type: ignore[arg-type]
        return out


GROUP = ("a", "b", "c")


class GroupModel(SentimentModel):
    """P(positive) is 0.1 once a, b and c are all deleted, and otherwise 0.8 plus 0.01 for
    each other word left. The words of the group change nothing alone, so a narrow beam,
    drawn to the small drops of the other words, misses the best order."""

    @property
    def name(self) -> str:
        return "group"

    @property
    def version(self) -> str:
        return "1"

    def predict(self, texts: list[str]) -> list[Prediction]:
        out = []
        for t in texts:
            words = t.split()
            others = [w for w in words if w not in GROUP]
            pos = 0.8 + 0.01 * len(others) if any(w in GROUP for w in words) else 0.1
            probs = {"positive": pos, "neutral": 0.95 - pos, "negative": 0.05}
            label = max(probs, key=lambda k: probs[k])
            out.append(Prediction(label=label, score=pos, probabilities=probs))  # type: ignore[arg-type]
        return out


GROUP_OTHERS = tuple(f"d{i}" for i in range(10))


def group_text(others: int) -> str:
    """The group and the first `others` of the other words."""
    return " ".join([*GROUP, *GROUP_OTHERS[:others]])


class SteppedIG:
    """Integrated Gradients as the explainer reports it: the additive model's effects as
    weights, and the error of their sum against the two ends of the path (ADR-066). The fake
    models have no gradients.

    Given no gap and error, the gap is 0.2 and the error 0.004 per word, so the relative
    error is 2% per word; a headline of one word has two ends that score alike (gap 0).
    """

    def __init__(self, gap: float | None = None, error: float | None = None) -> None:
        self.gap, self.error = gap, error

    def explain(self, text: str, model: SentimentModel, target: str) -> Explanation:
        words = [s.token for s in tokenize_with_spans(text)]
        gap = self.gap if self.gap is not None else (0.0 if len(words) == 1 else 0.2)
        error = self.error if self.error is not None else 0.004 * len(words)
        return Explanation(
            text=text,
            model_name=model.name,
            model_version=model.version,
            method="integrated_gradients",
            prediction_label="positive",
            prediction_score=0.0,
            attributions=[TokenAttribution(token=w, weight=EFFECTS.get(w, 0.0)) for w in words],
            target=target,
            ig_endpoint_gap=gap,
            ig_sum_error=error,
        )


def fake_run(
    root: Path,
    monkeypatch: Any,
    names: tuple[str, ...] = ("roberta", "fine_tuned"),
    ig: bool = False,
) -> dict[str, Any]:
    """Run scripts/faithfulness.py on additive models under real model names, into
    root/reports/explainability, and return its summary: a results file of the real schema.
    The models' effects differ, so a table that showed one model's scores on another's rows
    would be caught. With ig, Integrated Gradients runs too, as SteppedIG.

    The headlines are made up for the test and never leave tmp_path.
    """
    import json
    import sys
    from functools import partial

    import scripts.faithfulness as faithfulness

    import news_sentiment.evaluation.faithfulness as evaluation
    from news_sentiment.evaluation.faithfulness_stats import summarize

    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    rows = {
        "fpb.jsonl": [(1, "up gain firm today"), (2, "gain up now"), (3, "firm and up"), (4, "up")],
        "sf.jsonl": [(10, "up gain"), (11, "firm today up"), (12, "gain firm")],
    }
    for name, items in rows.items():
        (data / name).write_text("".join(json.dumps({"id": i, "text": t}) + "\n" for i, t in items))
    effects = [EFFECTS, OTHER_EFFECTS]
    models = {n: AdditiveModel(effects=effects[i % 2]) for i, n in enumerate(names)}
    monkeypatch.setattr(faithfulness, "get_model", lambda n: models[n])
    monkeypatch.setattr(faithfulness, "list_models", lambda: [*names, "vader"])
    monkeypatch.setattr(
        faithfulness, "summarize", partial(summarize, single_resamples=50, comparison_resamples=50)
    )
    out = root / "reports" / "explainability"
    methods = "occlusion,integrated_gradients,shap" if ig else "occlusion,shap"
    if ig:
        real = evaluation.get_explainer
        monkeypatch.setattr(
            evaluation,
            "get_explainer",
            lambda m: SteppedIG() if m == "integrated_gradients" else real(m),
        )
    argv = ["faithfulness.py", "--models", ",".join(names), "--methods", methods]
    argv += ["--sample-size", "0", "--beam-size", "2", "--output-dir", str(out)]
    argv += ["--phrasebank-path", str(data / "fpb.jsonl"), "--sentfin-path", str(data / "sf.jsonl")]
    monkeypatch.setattr(sys, "argv", [*argv, "--checkpoint-dir", str(root / "ckpt")])
    assert faithfulness.main() == 0
    summary: dict[str, Any] = json.loads((out / "faithfulness_results.json").read_text())
    return summary

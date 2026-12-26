"""The author's approved words stay as approved, in the README, REPORT.md and main.tex.

The finding and the discussion were approved on 2026-12-26. Nothing here may be reworded to
make another test pass: a change needs the author's approval, and then this file changes.
"""

import hashlib
import re
from pathlib import Path

import pytest

FINDING = (
    "On SEntFiN's Indian financial headlines, DistilRoBERTa fine-tuned on the Financial "
    "PhraseBank did not hold up: its Macro-F1 fell from 0.959 [0.929, 0.984] to 0.758 "
    "[0.734, 0.781], a drop that mixes new headlines with different labelling rules, while "
    "DistilRoBERTa fine-tuned on SEntFiN reached 0.897 [0.879, 0.915]. The PhraseBank model's "
    "explanations did hold up on one measure, normalized comprehensiveness by deletion, on "
    "which SHAP was the most faithful method averaged over four models, though that test may "
    "favour methods that, like SHAP, work by deleting words."
)
DISCUSSION = (
    "Main results. The fine-tuned DistilRoBERTa did not hold up on SEntFiN's Indian financial "
    "headlines: its Macro-F1 dropped by +0.201 [+0.163, +0.236] from the PhraseBank test split "
    "to SEntFiN single test. Local training data changed the picture: DistilRoBERTa fine-tuned "
    "on SEntFiN led the fine-tuned DistilRoBERTa there by +0.139 [+0.116, +0.162] in Macro-F1, "
    "though it learned SEntFiN's labelling rules along with its headlines. On one measure, "
    "normalized comprehensiveness by deletion, the fine-tuned DistilRoBERTa's explanations did "
    "hold up: all three methods explained it more faithfully on SEntFiN than on PhraseBank "
    "sentences of 19 words or fewer. Averaged over the four models, SHAP's explanations were "
    "the most faithful on SEntFiN, occlusion's next and Integrated Gradients' least. A faithful "
    "explanation follows what the model does, whether the model is right or wrong.",
    "Exploratory results. TF-IDF + logistic regression did not hold up either: its Macro-F1 "
    "dropped by +0.406 [+0.341, +0.463]. VADER and Twitter-RoBERTa, weak on both test sets, "
    "showed no measurable drop. On mixed headlines, the one-label format, not only the models, "
    "sets the limit. Every explanation method scored above random word orders for every model "
    "and set, but occlusion's lead over Integrated Gradients did not hold for each model on its "
    "own.",
    "What the results do not show. SEntFiN's headlines come from one outlet, The Economic "
    "Times, between 2011 and 2015, so they may not stand for Indian financial headlines in "
    "general or today. SEntFiN changes both the headlines and the labelling rules, so these "
    "drops cannot be put down to Indian headlines alone. The two sets also differ in length, "
    "possibly in the labels the model predicts, and in how many of their bounds are exact, so "
    "the results do not show that Indian headlines themselves make explanations more faithful. "
    "Occlusion and SHAP delete words, as the metric does, so their lead over Integrated "
    "Gradients may come partly from that match, and part of Integrated Gradients' lower score "
    "may come from too few steps (exploratory). Headlines with words deleted are not natural "
    "text, and beam bounds above 12 words are unverified. Every faithfulness result comes from "
    "a fixed sample of 200 headlines per set.",
    'Predictions recorded before the runs. The prediction for SEntFiN (ADR-048), "about '
    '0.65", named no model or metric; read as the main result, the outcome was higher. Of the '
    "four faithfulness predictions (ADR-051), prediction 4 was right and prediction 2 was wrong, "
    "both on main comparisons. On exploratory results, prediction 1 was right and prediction 3 "
    "was neither confirmed nor refuted.",
)


def plain(text: str) -> str:
    """Prose with its Markdown or LaTeX markup removed and its spaces collapsed."""
    text = re.sub(r"(?m)^> ?", "", text)
    text = re.sub(r"\\(?:textbf|textit|emph|texttt)\{([^{}]*)\}", r"\1", text)
    text = text.replace("**", "").replace("``", '"').replace("''", '"')
    text = text.replace("$-$", "-").replace("$\\pm$", "±").replace("~", " ")
    return " ".join(text.replace("\\%", "%").split())


@pytest.mark.parametrize("name", ["README.md", "docs/report/REPORT.md", "docs/report/main.tex"])
def test_the_finding_is_the_approved_text(name: str) -> None:
    assert FINDING in plain(Path(name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["docs/report/REPORT.md", "docs/report/main.tex"])
def test_the_discussion_is_the_approved_text(name: str) -> None:
    assert " ".join(DISCUSSION) in plain(Path(name).read_text(encoding="utf-8"))


# The author's conclusions, approved in earlier phases and moved to Appendix A word for word.
# Only what points to a section or a table may change, so those pointers are blanked first.
CONCLUSIONS = {
    "docs/report/REPORT.md": ("## Appendix A: The author's conclusions\n", "\n---"),
    "docs/report/main.tex": ("\\label{app:conclusions}\n", "\n\\section"),
}
CONCLUSIONS_SHA256 = "69cb943a806c798cc2045195f3e4a5000dfe01a8f06c8083905b71cc7b2a168b"


def without_pointers(text: str) -> str:
    pointer = r"(?:\\ref\{[^}]*\}|\d+)"
    text = re.sub(r"\((?:Result )?Tables? [^)]*\)", "(#)", text.replace("−", "-"))
    return re.sub(rf"(?:(?:Result )?Table|Section) {pointer}", "#", text)


@pytest.mark.parametrize("name", list(CONCLUSIONS))
def test_the_conclusions_are_the_approved_text_but_for_their_pointers(name: str) -> None:
    start, end = CONCLUSIONS[name]
    text = Path(name).read_text(encoding="utf-8").split(start, 1)[1].split(end, 1)[0]

    shown = without_pointers(plain(text))

    assert shown.startswith("This paper presented") and shown.endswith("higher than predicted.")
    assert hashlib.sha256(shown.encode()).hexdigest() == CONCLUSIONS_SHA256

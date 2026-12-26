# Do sentiment models, and the explanations they give, hold up on Indian financial headlines?

On SEntFiN's Indian financial headlines, DistilRoBERTa fine-tuned on the Financial PhraseBank did not hold up: its Macro-F1 fell from 0.959 [0.929, 0.984] to 0.758 [0.734, 0.781], a drop that mixes new headlines with different labelling rules, while DistilRoBERTa fine-tuned on SEntFiN reached 0.897 [0.879, 0.915]. The PhraseBank model's explanations did hold up on one measure, normalized comprehensiveness by deletion, on which SHAP was the most faithful method averaged over four models, though that test may favour methods that, like SHAP, work by deleting words.

**Try it live: https://dhrupal-01.github.io/Sentiment-Analyzer/**

![The live site's Results page: a table of each model's Macro-F1 on both test sets, and the drop](.github/live-site.png)

## Results

Macro-F1 [95% interval]. The two rows that name SEntFiN were trained on it; the first TF-IDF row, Fine-tuned DistilRoBERTa and FinBERT were trained on the PhraseBank.

<!-- BEGIN:generated:results -->
| Model | PhraseBank test | SEntFiN test | Drop |
| :--- | :---: | :---: | :---: |
| Majority baseline | 0.254 [0.239, 0.266] | 0.170 [0.158, 0.180] | +0.084 [+0.068, +0.100] |
| TF-IDF + logistic regression | 0.826 [0.766, 0.875] | 0.420 [0.391, 0.450] | +0.406 [+0.341, +0.463] |
| VADER | 0.507 [0.446, 0.569] | 0.518 [0.489, 0.545] | -0.011 [-0.078, +0.056] |
| Twitter-RoBERTa | 0.587 [0.510, 0.655] | 0.609 [0.581, 0.637] | -0.021 [-0.098, +0.049] |
| Fine-tuned DistilRoBERTa | 0.959 [0.929, 0.984] | 0.758 [0.734, 0.781] | +0.201 [+0.163, +0.236] (main) |
| FinBERT | 0.960 [0.933, 0.983] (contaminated) | 0.746 [0.719, 0.769] | not reported |
| TF-IDF + logistic regression (SEntFiN) | — | 0.805 [0.782, 0.827] | — |
| DistilRoBERTa fine-tuned on SEntFiN | — | 0.897 [0.879, 0.915] | — |
<!-- END:generated:results -->

The main drop was chosen before any SEntFiN run; the others are exploratory. FinBERT may have seen the PhraseBank's test sentences, so its score there is contaminated. The [report](docs/report/REPORT.md) gives the results for the explanations (Table 3).

## Rerun it

With Python 3.11 or newer (no model download):

```bash
git clone https://github.com/Dhrupal-01/Sentiment-Analyzer.git
cd Sentiment-Analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ml]"

python scripts/evaluate.py --models majority,tfidf_logreg,vader,tfidf_logreg_sentfin --output-dir build/eval
python scripts/build_site_data.py
python scripts/check_claims.py
git status --short
```

The scores in `build/eval/evaluation_report.md` should equal the table's, and `git status` should print nothing. Adding `roberta,finbert` to `--models` downloads and scores those two. The fine-tuned weights are not in the repository; the [model card](docs/MODEL_CARD.md) says how to train them again. See also [EXPLAINABILITY.md](docs/EXPLAINABILITY.md) and [DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Limits

- **One outlet, older headlines**: SEntFiN's headlines are The Economic Times', from 2011 to 2015. The results say nothing about newer headlines or other outlets.
- **Two changes in one drop**: SEntFiN labels a company, not the sentence, and regulators are neutral by rule. The drop alone cannot separate new headlines from different labelling rules.
- **No labels of our own**: Every label comes with the two datasets, and explanations were not compared with human ones.
- **One test of explanations**: It deletes words, which may favour occlusion and SHAP and leaves text that is not natural. Above 12 words, its bounds are unverified. For the PhraseBank model, random word orders also scored higher on SEntFiN.
- **Public models**: What they were trained on is known only from their model cards.
- **Non-commercial**: The PhraseBank and the model trained on it may not be used commercially.

The report lists [every limit](docs/report/REPORT.md#6-limits).


## AI assistance

Code and drafting were assisted by Claude (Anthropic). The author reviewed all of it and is responsible for its content.

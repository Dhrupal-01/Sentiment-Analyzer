# Model Card: Fine-Tuned DistilRoBERTa for Financial Sentiment

This project trained two models from the same base, with the same settings. This card describes the one trained on the Financial PhraseBank. [The model trained on SEntFiN](#the-model-trained-on-sentfin) has a section of its own.

## Model Details

- **Base model**: `distilbert/distilroberta-base`
- **Task**: One label per sentence: `negative`, `neutral` or `positive`
- **Language**: English
- **License**: CC BY-NC-SA 3.0, **non-commercial use only**: the weights are a derivative of the Financial PhraseBank, which carries that license. (The code is MIT, see `LICENSE`.)
- **Registry key**: `fine_tuned`
- **Weights**: `models/fine_tuned/best`, which is not in the repository. Its SHA-256 is in `reports/training/run_summary.json`.

---

## Intended Use

- **For**: Research and teaching. In this project it is the model whose scores and explanations are compared between the Financial PhraseBank and SEntFiN.
- **Not for**: Trading or investment decisions, commercial use (see License), or text that is not financial news, on which it was not tested.
- **Its probabilities**: Whether they are calibrated was not measured, so do not read them as the chance of being right.

---

## Training Data

**Financial PhraseBank, `Sentences_AllAgree`** (Malo et al., 2014): the 2,264 sentences on which all annotators agreed. The split is fixed (seed 42):

<!-- BEGIN:generated:model_card_splits -->
- **Train Split**: 1,582 sentences (69.9%)
- **Validation Split**: 338 sentences (14.9%)
- **Held-Out Test Split**: 342 sentences (15.1%)

2 train sentences that also appeared in validation or test were removed from train (ADR-040), so the splits hold 2,262 of the subset's 2,264 sentences.
<!-- END:generated:model_card_splits -->

- **Classes in the subset**: 1,391 neutral (61.4%), 570 positive (25.2%) and 303 negative (13.4%).
- **What each split is for**: Train is for training, validation chooses the checkpoint and the seed, and test gives the final scores only.

---

## Training Settings

`scripts/train.py` trains with the settings in `configs/train.yaml`, which also pins the base model's commit:

| Setting | Value |
| :--- | :--- |
| Learning rate | `2.0e-5`, with a warmup ratio of `0.1` |
| Weight decay | `0.01` |
| Epochs | `4` |
| Batch size | `16` in training, `32` in evaluation |
| Longest input | `128` tokens |
| Checkpoint kept | The best validation Macro-F1 |
| Seeds | `42`, `43` and `44` |

---

## Results

<!-- BEGIN:generated:model_card_results -->
### Multi-Seed Variance & Validation Checkpoint Selection

| Seed | Val Macro-F1 | Val Acc | FPB Test Macro-F1 | FPB Test Acc |
| :---: | :---: | :---: | :---: | :---: |
| 42 | 0.9833 | 98.5% | 0.9586 | 97.4% |
| 43 | 0.9745 | 98.2% | 0.9735 | 98.2% |
| 44 | 0.9745 | 98.2% | 0.9496 | 96.8% |
| **Summary ($\mu \pm \sigma$)** | **0.977 ± 0.005** | **98.3% ± 0.2%** | **0.961 ± 0.012** | **97.5% ± 0.7%** |

### Results

- **Best Seed**: 42, chosen on validation Macro-F1 (the test split played no part in the choice)
- **FPB Test Macro-F1, best seed**: 0.959 [0.929, 0.984]
- **FPB Test Macro-F1, mean ± std over 3 seeds**: 0.961 ± 0.012
- **FPB Test Macro-F1 without the near-duplicates of train sentences (N=339)**: 0.958 [0.925, 0.984]
<!-- END:generated:model_card_results -->

In `reports/training/metrics.csv`, a seed's test row carries the epoch and step where training stopped, but its scores come from that seed's best checkpoint, chosen on validation Macro-F1.

The report ([`docs/report/REPORT.md`](report/REPORT.md)) compares this model with the others:

- **Scores on both datasets and the drop**: Table 1.
- **Headlines whose companies have different labels**: Table 2.
- **How faithful its explanations are**: Table 3.
- **Scores for each class, with confusion matrices**: `reports/eval/evaluation_report.md`.

---

## Training Data of the Public Models

The project compares this model with public ones. What they were trained on is known only from what their model cards say, and it cannot be checked. None of the cards mentions SEntFiN, which does not show that its headlines are absent:

- **FinBERT** ([model card](https://huggingface.co/ProsusAI/finbert)): further pre-trained on a subset of the Reuters TRC2 corpus and trained for sentiment on the Financial PhraseBank; the card does not say which PhraseBank subset. Its labelled data, as the card gives it, is the PhraseBank.
- **Twitter-RoBERTa** ([model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)): trained on tweets from January 2018 to December 2021 and fine-tuned for sentiment on TweetEval. Its labelled data, as the card gives it, is tweets.
- **DistilRoBERTa** ([model card](https://huggingface.co/distilbert/distilroberta-base)): the base of both fine-tuned models, pre-trained on OpenWebTextCorpus, which is unlabelled web text and could hold news headlines. Its only labelled data is what we fine-tune it on.
- **VADER** ([repository](https://github.com/cjhutto/vaderSentiment)): a lexicon whose word scores were rated by people, with no labelled training set of sentences.

---

## Limitations

1. **Fewer negative sentences**: They are the smallest class of the training data.
2. **One label per sentence**: The model cannot give two companies in one headline different labels (Table 2 of the report).
3. **Other headlines**: Its Macro-F1 dropped on SEntFiN. SEntFiN labels a company, not the sentence, and labels regulators neutral by rule, so the drop mixes new headlines with different labelling rules and cannot separate them.
4. **Comparisons without a direction word (a hypothesis)**: Some of its few errors on the PhraseBank test split compare this year's figure with last year's while no word says which way it went. The pattern was found after seeing the errors. SEntFiN has too few such headlines to test it, so we make no claim (ADR-045).

---

## The Model Trained on SEntFiN

- **What it is**: The same base model at the same commit, trained with the same settings on SEntFiN's `single` train split (`configs/train_sentfin.yaml`, ADR-049). SEntFiN validation chose its checkpoint and seed; SEntFiN test gave its final scores only.
- **Results**: Tables 1 to 3 of the report.
- **License**: Apache-2.0, like the base model. The training headlines are The Economic Times' text, which SEntFiN's authors published with their labels under the MIT licence. The model card uploaded with the weights carries that licence notice.
- **Registry key**: `fine_tuned_sentfin`, loaded from `models/fine_tuned_sentfin/best` or from the folder `FINE_TUNED_SENTFIN_MODEL_PATH` names. The API does not offer it.
- **Live demo**: The site runs its int8 ONNX copy in the visitor's browser ([`docs/DEPLOYMENT.md`](DEPLOYMENT.md), Section 2).

---

## Training the Models Again

Both notebooks run on a free Google Colab GPU:

1. Open [colab.research.google.com](https://colab.research.google.com) and upload `notebooks/02_finetune.ipynb` (PhraseBank) or `notebooks/04_finetune_sentfin.ipynb` (SEntFiN).
2. Choose a T4 GPU under **Runtime → Change runtime type**.
3. Optional: to upload the weights to Hugging Face, add these secrets in the left sidebar. Without them the upload is skipped.
   - `HF_TOKEN`: a write token.
   - `HF_REPO_ID`: the repository of the PhraseBank model. Notebook 04 downloads that model from it, to score both; without it, unzip notebook 02's weights into `models/fine_tuned/best`, or that model is recorded as not run.
   - `HF_SENTFIN_REPO_ID` (notebook 04): the repository of the SEntFiN model, which must be another one.
4. Choose **Runtime → Run all**. The notebook trains three seeds, scores the models, rewrites the report's tables and the generated sections of the docs, and checks them.
5. Download the two zip files. The results go into a new branch; the weights are never committed.

On your own GPU:

```bash
python scripts/train.py --config configs/train.yaml          # the PhraseBank model
python scripts/train.py --config configs/train_sentfin.yaml  # the SEntFiN model
```

`--push-to-hub` uploads the best checkpoint after the results are saved. It creates the repository as private, and skips the upload when the token or the repository is missing.

---

## Loading the Model

```python
from news_sentiment.models.registry import get_model

model = get_model("fine_tuned")  # needs the weights in models/fine_tuned/best
prediction = model.predict_one("Your headline here")
print(prediction.label, prediction.score, prediction.probabilities)
```

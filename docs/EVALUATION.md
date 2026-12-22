# Model Evaluation, Benchmark Results, and Error Analysis

> **Empirical Integrity Mandate**: All numerical tables in this document are automatically generated from `reports/eval/benchmark_results.json` by `scripts/evaluate.py` via `make eval`. No metrics are manually typed.

---

## 1. Research Question & Evaluation Objectives

The core research question guiding this evaluation is: **How reliable are off-the-shelf and domain-specialized sentiment models on real-world news headlines, and what specific linguistic failure modes drive their misclassifications?**

Models are benchmarked against:
1. **Public Domain Benchmark**: Financial PhraseBank (`Sentences_AllAgree`), testing financial domain sentiment precision.
2. **Indian financial news headlines**: SEntFiN 1.0, labelled by its authors for each company a headline names (section 2.3). Results in Result Table 1 (section 5.4) and Result Table 2 (section 5.5).
3. **In-domain headlines**: evaluated only when a human-annotated set is passed with `--in-domain-path`. The planned set of fresh headlines was dropped (ADR-047), so none exists.

---

## 2. Dataset Architecture, Splits, and Provenance

### 2.1 Public Benchmark: Financial PhraseBank
- **Source Citation**: Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. Journal of the Association for Information Science and Technology, 65(4), 782–796.
- **License**: Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (`CC BY-NC-SA 3.0`).
- **Subset Choice Justification**: We exclusively evaluate on the **100% Annotator Agreement (`Sentences_AllAgree`)** subset (2,264 sentences). While lower-agreement subsets (50%, 66%, 75%) contain subjective or controversial interpretations that inject inter-annotator noise, the 100% consensus subset establishes an unambiguous gold standard where errors reflect genuine model limitations rather than human disagreement.
- **Split Protocol**: Deterministic stratified split with fixed seed `42` into Train (1,582 sentences), Validation (338 sentences) and Test (342 sentences). Train copies of validation and test sentences are removed from train (ADR-040). Split indices are archived in `data/benchmarks/financial_phrasebank/splits.json`.
- **Class Distribution (AllAgree)**: Neutral: 1,391 (61.4%), Positive: 570 (25.2%), Negative: 303 (13.4%).

### 2.2 Synthetic Development Set
- **Description**: Synthetic, author-written, for pipeline testing only, not a benchmark.
- **Scope & Stratification**: 300 synthetic headlines author-written across 5 topics: `markets` (60), `tech` (60), `climate` (60), `politics` (60), and `world` (60).
- **Status**: Pipeline testing and test-suite fixture only. Not used as a scientific benchmark.

### 2.3 SEntFiN 1.0
- **Source Citation**: Sinha, A., Kedas, S., Kumar, R., & Malo, P. (2022). *SEntFiN 1.0: Entity-aware sentiment analysis for financial news*. JASIST, 73(9), 1314-1335. https://doi.org/10.1002/asi.24634
- **License**: MIT, from SEntFiN's authors. The headlines are The Economic Times' text, from 2011 to 2015. The project relies on the authors' published release and collects nothing from The Economic Times' site (ADR-047).
- **Labels**: A label describes a company, not the headline; a regulator or government body is neutral by rule. A headline that names one company is in `single`, which is split into train, validation and test. One that names several is in `agree` when their labels are the same and in `mixed` when they differ; both are for testing only (ADR-046).
- **Counts**: in `docs/DATA_CARD.md`, generated from `data/benchmarks/sentfin/metadata.json`.

---

## 3. Contamination Policy & Data Leakage Protocol

> [!IMPORTANT]
> **Contamination Notice**: FinBERT (`ProsusAI/finbert`) was pre-trained and fine-tuned directly on the Financial PhraseBank training corpus. Evaluating FinBERT on Financial PhraseBank constitutes an **in-sample evaluation** and does not measure true generalization. In our reports, FinBERT is explicitly flagged as **Contaminated**, shown apart from the other models and left out of every comparison on the Financial PhraseBank. It is contaminated on the Financial PhraseBank only: on SEntFiN it takes part in the comparisons, and its drop from the PhraseBank to SEntFiN is not reported (ADR-049).

---

## 4. Evaluation Metrics & Statistical Methodology

To account for class imbalance, models are evaluated on:
1. **Accuracy**: Overall fraction of correct classifications across all classes.
2. **Macro-F1**: Unweighted arithmetic mean of F1 scores across `positive`, `neutral`, and `negative` classes, preventing majority-class dominance.
3. **Per-Class Precision, Recall, and F1**: Evaluating class-specific trade-offs.
4. **Bootstrap 95% Confidence Intervals for Macro-F1**: Calculated via non-parametric empirical percentile bootstrap ($B = 1,000$ resamples with replacement, fixed seed `42`). The 2.5th and 97.5th percentiles define the interval.

---

## 5. Benchmark Performance Results

### 5.1 Executive Performance Comparison

| Dataset | Model | Accuracy | Macro-F1 | 95% Bootstrap CI | Evaluation Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Financial PhraseBank (test, N=342) | `majority` | 61.4% | 0.254 | [0.239, 0.266] | ✅ Constant baseline (always neutral) |
| Financial PhraseBank (test, N=342) | `tfidf_logreg` | 88.6% | 0.826 | [0.766, 0.875] | ✅ Trained on PhraseBank train |
| Financial PhraseBank (test, N=342) | `vader` | 59.1% | 0.507 | [0.446, 0.569] | ✅ Zero-shot (general-purpose lexicon) |
| Financial PhraseBank (test, N=342) | `roberta` | 72.2% | 0.587 | [0.510, 0.655] | ✅ Zero-shot (trained on tweets) |
| Financial PhraseBank (test, N=342) | `fine_tuned` | 97.4% | 0.959 | [0.929, 0.984] | ✅ Trained on PhraseBank train |

**Contaminated: trained on Financial PhraseBank, so shown apart and left out of every comparison.**

| Dataset | Model | Accuracy | Macro-F1 | 95% Bootstrap CI | Evaluation Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Financial PhraseBank (test, N=342) | `finbert` | 97.4% | 0.960 | [0.933, 0.983] | ⚠️ **Contaminated** (Trained on benchmark) |

#### Comparisons on the Financial PhraseBank Test Split

| Comparison (A vs B) | Kind | Macro-F1 A | Macro-F1 B | A − B [95% CI] |
| :--- | :--- | :---: | :---: | :---: |
| `roberta` vs `tfidf_logreg` | Main | 0.587 | 0.826 | -0.238 [-0.337, -0.141] |
| `fine_tuned` vs `tfidf_logreg` | Main | 0.959 | 0.826 | +0.133 [+0.075, +0.194] |
| `vader` vs `majority` | Main | 0.507 | 0.254 | +0.253 [+0.189, +0.317] |
| `tfidf_logreg` vs `majority` | Exploratory | 0.826 | 0.254 | +0.572 [+0.513, +0.621] |
| `vader` vs `tfidf_logreg` | Exploratory | 0.507 | 0.826 | -0.319 [-0.404, -0.229] |
| `roberta` vs `majority` | Exploratory | 0.587 | 0.254 | +0.334 [+0.260, +0.398] |
| `roberta` vs `vader` | Exploratory | 0.587 | 0.507 | +0.081 [-0.000, +0.157] |
| `fine_tuned` vs `majority` | Exploratory | 0.959 | 0.254 | +0.705 [+0.671, +0.734] |
| `fine_tuned` vs `vader` | Exploratory | 0.959 | 0.507 | +0.452 [+0.387, +0.517] |
| `fine_tuned` vs `roberta` | Exploratory | 0.959 | 0.587 | +0.371 [+0.302, +0.448] |

*Paired bootstrap: 10,000 resamples of the same test sentences for both models, seed 42, 95% percentile interval. An interval that excludes zero means A and B differ on this test set. The main comparisons were fixed in ADR-039 before any run; the others are exploratory. The contaminated model is left out of every comparison.*

**Not run** (no results in this report):

- `in_domain_benchmark`: not requested in this run (no --in-domain-path given)

### 5.2 Detailed Per-Class Metrics and Confusion Matrices

#### Dataset: Financial PhraseBank (test, N=342)

##### Model: `majority`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.000 | 0.000 | 0.000 | 86 |
| Neutral | 0.614 | 1.000 | 0.761 | 210 |
| Negative | 0.000 | 0.000 | 0.000 | 46 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 0 | 86 | 0 |
| **Neutral** | 0 | 210 | 0 |
| **Negative** | 0 | 46 | 0 |

##### Model: `tfidf_logreg`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.826 | 0.826 | 0.826 | 86 |
| Neutral | 0.907 | 0.976 | 0.940 | 210 |
| Negative | 0.900 | 0.587 | 0.711 | 46 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 71 | 13 | 2 |
| **Neutral** | 4 | 205 | 1 |
| **Negative** | 11 | 8 | 27 |

##### Model: `vader`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.395 | 0.698 | 0.504 | 86 |
| Neutral | 0.818 | 0.619 | 0.705 | 210 |
| Negative | 0.387 | 0.261 | 0.312 | 46 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 60 | 20 | 6 |
| **Neutral** | 67 | 130 | 13 |
| **Negative** | 25 | 9 | 12 |

##### Model: `roberta`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.913 | 0.244 | 0.385 | 86 |
| Neutral | 0.691 | 0.991 | 0.814 | 210 |
| Negative | 1.000 | 0.391 | 0.562 | 46 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 21 | 65 | 0 |
| **Neutral** | 2 | 208 | 0 |
| **Negative** | 0 | 28 | 18 |

##### Model: `fine_tuned`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.965 | 0.954 | 0.959 | 86 |
| Neutral | 0.995 | 0.986 | 0.990 | 210 |
| Negative | 0.898 | 0.957 | 0.926 | 46 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 82 | 1 | 3 |
| **Neutral** | 1 | 207 | 2 |
| **Negative** | 2 | 0 | 44 |

##### Model: `finbert`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.966 | 1.000 | 0.983 | 86 |
| Neutral | 0.995 | 0.971 | 0.983 | 210 |
| Negative | 0.896 | 0.935 | 0.915 | 46 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 86 | 0 | 0 |
| **Neutral** | 1 | 204 | 5 |
| **Negative** | 2 | 1 | 43 |

#### Dataset: SEntFiN single (test, N=1190)

##### Model: `majority`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.000 | 0.000 | 0.000 | 427 |
| Neutral | 0.341 | 1.000 | 0.509 | 406 |
| Negative | 0.000 | 0.000 | 0.000 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 0 | 427 | 0 |
| **Neutral** | 0 | 406 | 0 |
| **Negative** | 0 | 357 | 0 |

##### Model: `tfidf_logreg`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.700 | 0.316 | 0.435 | 427 |
| Neutral | 0.404 | 0.921 | 0.562 | 406 |
| Negative | 0.789 | 0.157 | 0.262 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 135 | 287 | 5 |
| **Neutral** | 22 | 374 | 10 |
| **Negative** | 36 | 265 | 56 |

##### Model: `vader`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.515 | 0.506 | 0.511 | 427 |
| Neutral | 0.451 | 0.618 | 0.521 | 406 |
| Negative | 0.696 | 0.417 | 0.522 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 216 | 182 | 29 |
| **Neutral** | 119 | 251 | 36 |
| **Negative** | 84 | 124 | 149 |

##### Model: `roberta`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.878 | 0.508 | 0.644 | 427 |
| Neutral | 0.469 | 0.911 | 0.620 | 406 |
| Negative | 0.929 | 0.403 | 0.562 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 217 | 207 | 3 |
| **Neutral** | 28 | 370 | 8 |
| **Negative** | 2 | 211 | 144 |

##### Model: `fine_tuned`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.776 | 0.810 | 0.793 | 427 |
| Neutral | 0.671 | 0.709 | 0.690 | 406 |
| Negative | 0.844 | 0.745 | 0.792 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 346 | 74 | 7 |
| **Neutral** | 76 | 288 | 42 |
| **Negative** | 24 | 67 | 266 |

##### Model: `finbert`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.849 | 0.735 | 0.788 | 427 |
| Neutral | 0.639 | 0.768 | 0.698 | 406 |
| Negative | 0.780 | 0.726 | 0.752 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 314 | 90 | 23 |
| **Neutral** | 44 | 312 | 50 |
| **Negative** | 12 | 86 | 259 |

##### Model: `tfidf_logreg_sentfin`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.829 | 0.803 | 0.816 | 427 |
| Neutral | 0.769 | 0.813 | 0.790 | 406 |
| Negative | 0.821 | 0.798 | 0.810 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 343 | 53 | 31 |
| **Neutral** | 45 | 330 | 31 |
| **Negative** | 26 | 46 | 285 |

##### Model: `fine_tuned_sentfin`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Positive | 0.878 | 0.942 | 0.908 | 427 |
| Neutral | 0.896 | 0.828 | 0.860 | 406 |
| Negative | 0.922 | 0.922 | 0.922 | 357 |

**Confusion Matrix** (Rows: True Label, Columns: Predicted Label):

| True \ Predicted | Positive | Neutral | Negative |
| :--- | :---: | :---: | :---: |
| **Positive** | 402 | 21 | 4 |
| **Neutral** | 46 | 336 | 24 |
| **Negative** | 10 | 18 | 329 |

### 5.3 Fine-Tuned DistilRoBERTa: Multi-Seed Training Variance

To guard against cherry-picking a single stochastic checkpoint, the fine-tuning pipeline trains across several random seeds using the Hugging Face Trainer with validation checkpoint selection. We report sample mean ± standard deviation ($\mu \pm \sigma$) across all runs.

#### Multi-Seed Reproducibility

| Run / Seed | Val Acc | Val Macro-F1 | FPB Test Acc | FPB Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Seed `42` | 98.5% | 0.983 | 97.4% | 0.959 |
| Seed `43` | 98.2% | 0.975 | 98.2% | 0.974 |
| Seed `44` | 98.2% | 0.975 | 96.8% | 0.950 |
| **Mean ± Std (μ ± σ)** | **98.3% ± 0.2%** | **0.977 ± 0.005** | **97.5% ± 0.7%** | **0.961 ± 0.012** |

### 5.4 Result Table 1: Financial PhraseBank and SEntFiN Single Test

| Model | Training | Financial PhraseBank test (N=342) | SEntFiN single test (N=1190) | Drop, PhraseBank − SEntFiN [95% CI] |
| :--- | :--- | :---: | :---: | :---: |
| `majority` | Constant baseline (always neutral) | 0.254 [0.239, 0.266] | 0.170 [0.158, 0.180] | +0.084 [+0.068, +0.100] |
| `tfidf_logreg` | Trained on PhraseBank train | 0.826 [0.766, 0.875] | 0.420 [0.391, 0.450] | +0.406 [+0.341, +0.463] |
| `vader` | Zero-shot (general-purpose lexicon) | 0.507 [0.446, 0.569] | 0.518 [0.489, 0.545] | -0.011 [-0.078, +0.056] |
| `roberta` | Zero-shot (trained on tweets) | 0.587 [0.510, 0.655] | 0.609 [0.581, 0.637] | -0.021 [-0.098, +0.049] |
| `fine_tuned` | Trained on PhraseBank train | 0.959 [0.929, 0.984] | 0.758 [0.734, 0.781] | +0.201 [+0.163, +0.236] (main) |
| `finbert` | Trained on PhraseBank | 0.960 [0.933, 0.983] (contaminated) | 0.746 [0.719, 0.769] | not reported |
| `tfidf_logreg_sentfin` | Trained on SEntFiN single train | — | 0.805 [0.782, 0.827] | — |
| `fine_tuned_sentfin` | Trained on SEntFiN single train | — | 0.897 [0.879, 0.915] | — |

*Macro-F1 with its 95% CI from 1,000 bootstrap resamples (seed 42). The drop is the PhraseBank score minus the SEntFiN score; its 95% CI comes from 10,000 resamples that draw each test set on its own (seed 42), because the two sets hold different sentences (ADR-049).*

*The drop of Fine-tuned DistilRoBERTa is the main result, fixed in ADR-049 before any SEntFiN run; the other drops are exploratory.*

*FinBERT was trained on the Financial PhraseBank, so its PhraseBank score is contaminated and its drop is not reported. Its model card names no SEntFiN data, so on SEntFiN it is compared like the other models (ADR-049).*

*Models trained on SEntFiN are scored on SEntFiN only, so they have no PhraseBank score and no drop.*

*The majority baseline always predicts neutral; the most common label in SEntFiN single train is positive.*

#### Comparisons on SEntFiN Single Test

| Comparison (A vs B) | Kind | Macro-F1 A | Macro-F1 B | A − B [95% CI] |
| :--- | :--- | :---: | :---: | :---: |
| Fine-tuned DistilRoBERTa vs TF-IDF + logistic regression | Main | 0.758 | 0.420 | +0.339 [+0.304, +0.373] |
| DistilRoBERTa fine-tuned on SEntFiN vs Fine-tuned DistilRoBERTa | Main | 0.897 | 0.758 | +0.139 [+0.116, +0.162] |
| DistilRoBERTa fine-tuned on SEntFiN vs TF-IDF + logistic regression (SEntFiN) | Main | 0.897 | 0.805 | +0.092 [+0.068, +0.115] |
| TF-IDF + logistic regression vs Majority baseline | Exploratory | 0.420 | 0.170 | +0.250 [+0.222, +0.278] |
| VADER vs Majority baseline | Exploratory | 0.518 | 0.170 | +0.348 [+0.318, +0.377] |
| VADER vs TF-IDF + logistic regression | Exploratory | 0.518 | 0.420 | +0.098 [+0.058, +0.137] |
| Twitter-RoBERTa vs Majority baseline | Exploratory | 0.609 | 0.170 | +0.439 [+0.411, +0.467] |
| Twitter-RoBERTa vs TF-IDF + logistic regression | Exploratory | 0.609 | 0.420 | +0.189 [+0.151, +0.226] |
| Twitter-RoBERTa vs VADER | Exploratory | 0.609 | 0.518 | +0.091 [+0.058, +0.124] |
| Fine-tuned DistilRoBERTa vs Majority baseline | Exploratory | 0.758 | 0.170 | +0.589 [+0.562, +0.615] |
| Fine-tuned DistilRoBERTa vs VADER | Exploratory | 0.758 | 0.518 | +0.240 [+0.206, +0.275] |
| Fine-tuned DistilRoBERTa vs Twitter-RoBERTa | Exploratory | 0.758 | 0.609 | +0.149 [+0.117, +0.182] |
| FinBERT vs Majority baseline | Exploratory | 0.746 | 0.170 | +0.576 [+0.550, +0.603] |
| FinBERT vs TF-IDF + logistic regression | Exploratory | 0.746 | 0.420 | +0.326 [+0.292, +0.360] |
| FinBERT vs VADER | Exploratory | 0.746 | 0.518 | +0.228 [+0.194, +0.263] |
| FinBERT vs Twitter-RoBERTa | Exploratory | 0.746 | 0.609 | +0.137 [+0.105, +0.170] |
| FinBERT vs Fine-tuned DistilRoBERTa | Exploratory | 0.746 | 0.758 | -0.012 [-0.034, +0.009] |
| TF-IDF + logistic regression (SEntFiN) vs Majority baseline | Exploratory | 0.805 | 0.170 | +0.636 [+0.611, +0.659] |
| TF-IDF + logistic regression (SEntFiN) vs TF-IDF + logistic regression | Exploratory | 0.805 | 0.420 | +0.386 [+0.352, +0.418] |
| TF-IDF + logistic regression (SEntFiN) vs VADER | Exploratory | 0.805 | 0.518 | +0.287 [+0.252, +0.324] |
| TF-IDF + logistic regression (SEntFiN) vs Twitter-RoBERTa | Exploratory | 0.805 | 0.609 | +0.197 [+0.162, +0.232] |
| TF-IDF + logistic regression (SEntFiN) vs Fine-tuned DistilRoBERTa | Exploratory | 0.805 | 0.758 | +0.047 [+0.019, +0.075] |
| TF-IDF + logistic regression (SEntFiN) vs FinBERT | Exploratory | 0.805 | 0.746 | +0.059 [+0.030, +0.088] |
| DistilRoBERTa fine-tuned on SEntFiN vs Majority baseline | Exploratory | 0.897 | 0.170 | +0.727 [+0.706, +0.748] |
| DistilRoBERTa fine-tuned on SEntFiN vs TF-IDF + logistic regression | Exploratory | 0.897 | 0.420 | +0.477 [+0.443, +0.510] |
| DistilRoBERTa fine-tuned on SEntFiN vs VADER | Exploratory | 0.897 | 0.518 | +0.379 [+0.347, +0.412] |
| DistilRoBERTa fine-tuned on SEntFiN vs Twitter-RoBERTa | Exploratory | 0.897 | 0.609 | +0.288 [+0.258, +0.319] |
| DistilRoBERTa fine-tuned on SEntFiN vs FinBERT | Exploratory | 0.897 | 0.746 | +0.151 [+0.125, +0.177] |

*Paired bootstrap: 10,000 resamples of the same test headlines for both models, seed 42, 95% percentile interval. An interval that excludes zero means A and B differ on this test set. The main comparisons were fixed in ADR-049 before any SEntFiN run; the others are exploratory. FinBERT is contaminated on the Financial PhraseBank only, so on SEntFiN it is compared.*

### 5.5 Result Table 2: Headlines Whose Companies Have Different Labels

| Model | SEntFiN single test (1190 headlines, 1190 decisions) | Agree (1608 headlines, 3659 decisions) | Mixed (1226 headlines, 2806 decisions) | Mixed, positive and negative (156 headlines, 371 decisions) |
| :--- | :---: | :---: | :---: | :---: |
| Ceiling: best one-label model | 1.000 | 1.000 | 0.554 | 0.534 |
| `majority` | 0.341 [0.312, 0.369] | 0.450 [0.425, 0.476] | 0.416 [0.405, 0.427] | 0.032 [0.016, 0.049] |
| `tfidf_logreg` | 0.475 [0.446, 0.504] | 0.472 [0.448, 0.497] | 0.421 [0.410, 0.432] | 0.081 [0.054, 0.109] |
| `vader` | 0.518 [0.489, 0.545] | 0.566 [0.542, 0.590] | 0.424 [0.410, 0.437] | 0.364 [0.328, 0.397] |
| `roberta` | 0.614 [0.587, 0.642] | 0.670 [0.646, 0.695] | 0.449 [0.437, 0.460] | 0.162 [0.125, 0.200] |
| `fine_tuned` | 0.756 [0.732, 0.780] | 0.709 [0.686, 0.731] | 0.473 [0.463, 0.482] | 0.429 [0.394, 0.460] |
| `finbert` | 0.744 [0.717, 0.767] | 0.679 [0.653, 0.704] | 0.464 [0.453, 0.475] | 0.391 [0.351, 0.428] |
| `tfidf_logreg_sentfin` | 0.805 [0.781, 0.827] | 0.780 [0.759, 0.800] | 0.472 [0.461, 0.482] | 0.429 [0.396, 0.459] |
| `fine_tuned_sentfin` | 0.897 [0.879, 0.914] | 0.865 [0.847, 0.882] | 0.505 [0.496, 0.513] | 0.477 [0.452, 0.501] |

*Accuracy per company decision: each company label is one decision, and a headline's label is right for the companies that have it. The ceiling is the share of decisions that the best single label for each headline gets right; no model that gives one label per headline can score higher.*

*95% CI from 1,000 bootstrap resamples of whole headlines (seed 42), because the decisions of one headline share its label.*

*The last column holds the mixed headlines whose companies include both a positive and a negative label. It is part of the mixed column, so its interval rests on fewer headlines.*

*All results in this table are exploratory (ADR-049).*

---

## 6. Error Analysis: Taxonomy & Linguistic Failure Modes

Misclassifications are systematically mapped into 5 linguistic and domain failure modes:
1. **`neutral_reporting_of_negative_events`**: Objective journalistic coverage of accidents, crime, natural disasters, or legal disputes where the tone is neutral but models misclassify as negative due to tragic vocabulary.
2. **`negation`**: Failure to properly invert valence when negating particles (*not*, *fails to*, *denies*, *despite*) govern the clause.
3. **`domain_terms`**: Specialized industry terminology with double valence (*recall*, *cuts*, *yield*, *strike*, *rate hike*).
4. **`sarcasm`**: Scare quotes, ironic juxtaposition, or cynical rhetorical framing.
5. **`mixed_sentiment`**: Multi-clause headlines balancing competing positive and negative news (*'revenue jumps but guidance cut'*).
6. **`other`**: General vocabulary ambiguity or subtle semantic shifts.

### 6.1 Distribution of Error Categories

| Dataset | Model | Total Errors | Negation | Domain Terms | Sarcasm | Mixed Sentiment | Neutral Reporting of Negative Events | Other |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Financial PhraseBank (test, N=342) | `majority` | 132 | 1 | 4 | 2 | 7 | 0 | 118 |
| Financial PhraseBank (test, N=342) | `tfidf_logreg` | 39 | 1 | 2 | 1 | 1 | 0 | 34 |
| Financial PhraseBank (test, N=342) | `vader` | 140 | 3 | 23 | 2 | 4 | 1 | 107 |
| Financial PhraseBank (test, N=342) | `roberta` | 95 | 0 | 1 | 1 | 5 | 0 | 88 |
| Financial PhraseBank (test, N=342) | `fine_tuned` | 9 | 0 | 0 | 0 | 0 | 0 | 9 |
| Financial PhraseBank (test, N=342) | `finbert` | 9 | 1 | 1 | 0 | 0 | 0 | 7 |

### 6.2 Sample Misclassified Headlines by Category

#### Model: `majority` on Financial PhraseBank (test, N=342)

- **Category: Negation**
  - *"Finnish meat company Atria can no longer promise a sufficient amount of domestic beef to its customers ."*
    Ground Truth: `negative` | Predicted: `neutral` (Score: +0.00)

- **Category: Domain Terms**
  - *"Cost cutting measures , which have produced around EUR70m of savings over the past nine months , have dampened the airline 's loss , Finnair said ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"Kone shares dropped 4.1 percent to  x20ac 43 US$ 55.77 in Helsinki ."*
    Ground Truth: `negative` | Predicted: `neutral` (Score: +0.00)
  - *"17 March 2011 - Goldman Sachs estimates that there are negative prospects for the Norwegian mobile operations of Norway 's Telenor ASA OSL : TEL and Sweden 's TeliaSonera AB STO : TLSN in the short term ."*
    Ground Truth: `negative` | Predicted: `neutral` (Score: +0.00)

- **Category: Sarcasm**
  - *"Elisa said mobile subscriptions grew 7 percent during 2007 , mainly because of customers adopting so-called third generation mobile technology ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"LONDON MarketWatch -- Nokia nok said it 's won a five-year services contract to run Hutchison Essar 's network operations in nine locations in India ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)

- **Category: Mixed Sentiment**
  - *"Operating profit for the nine-month period increased from EUR13 .6 m , while net sales increased from EUR394 .7 m , as compared to the corresponding period in 2005 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"Operating profit for the three-month period increased from EUR1 .2 m , while revenue increased from EUR20 .2 m , as compared to the corresponding period in 2005 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"However , Biohit estimates its total net sales will continue to grow in 2009 , and that favourable trends in net sales will lead to a profit in 2009 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)

- **Category: Other**
  - *"Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007 representing 7.7 % of net sales ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"Net income from life insurance rose to EUR 16.5 mn from EUR 14.0 mn , and net income from non-life insurance to EUR 22.6 mn from EUR 15.2 mn in 2009 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"The company said that paper demand increased in all of its main markets , including of publication papers , and that it increased average paper prices by 4 percent compared with last year ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)

#### Model: `tfidf_logreg` on Financial PhraseBank (test, N=342)

- **Category: Negation**
  - *"Finnish meat company Atria can no longer promise a sufficient amount of domestic beef to its customers ."*
    Ground Truth: `negative` | Predicted: `neutral` (Score: +0.09)

- **Category: Domain Terms**
  - *"17 March 2011 - Goldman Sachs estimates that there are negative prospects for the Norwegian mobile operations of Norway 's Telenor ASA OSL : TEL and Sweden 's TeliaSonera AB STO : TLSN in the short term ."*
    Ground Truth: `negative` | Predicted: `neutral` (Score: +0.13)
  - *"HELSINKI Thomson Financial - Shares in Cargotec fell sharply in early afternoon trade after the cargo handling group posted a surprise drop in April-June profits , which overshadowed the large number of new orders received during the three months ."*
    Ground Truth: `negative` | Predicted: `neutral` (Score: -0.05)

- **Category: Sarcasm**
  - *"Elisa said mobile subscriptions grew 7 percent during 2007 , mainly because of customers adopting so-called third generation mobile technology ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.21)

- **Category: Mixed Sentiment**
  - *"However , Biohit estimates its total net sales will continue to grow in 2009 , and that favourable trends in net sales will lead to a profit in 2009 ."*
    Ground Truth: `positive` | Predicted: `negative` (Score: -0.01)

- **Category: Other**
  - *"Finland-based Elcoteq SE , a privately held provider of electronics manufacturing services to communications companies , said Thursday it signed a long-term manufacturing supply deal with communications equipment company Andrew Corp. ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.17)
  - *"The value of the firm 's forestry holdings increased by SEK 3.6 bn ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.29)
  - *"The plan is estimated to generate some EUR 5 million ( USD 6.5 m ) in cost savings on an annual basis ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.25)

#### Model: `vader` on Financial PhraseBank (test, N=342)

- **Category: Negation**
  - *"No other ev3 devices were involved in this action ."*
    Ground Truth: `neutral` | Predicted: `negative` (Score: -0.30)
  - *"The changes will take effect on 1 January 2010 , and they are not estimated to have an impact on the number of employees ."*
    Ground Truth: `neutral` | Predicted: `positive` (Score: +0.08)
  - *"Besides , as there is no depositor preference in Finland , senior debt and deposits rank on a par , which is also taken into consideration , the agency added ."*
    Ground Truth: `neutral` | Predicted: `negative` (Score: -0.57)

- **Category: Domain Terms**
  - *"According to Sweden 's Minister for Local Government and Financial Markets , Mats Odell , the decision to sell the State 's shares in telecom group TeliaSonera can only be carried out in cooperation with the State of Finland ."*
    Ground Truth: `neutral` | Predicted: `positive` (Score: +0.30)
  - *"Following the registration , the number of issued and outstanding shares of Basware is 12,890,829 ."*
    Ground Truth: `neutral` | Predicted: `positive` (Score: +0.76)
  - *"Of these shares 14,747,084 are held by the Company and the number of outstanding shares and voting rights attached to the shares amounts thus to 161,256,847 ."*
    Ground Truth: `neutral` | Predicted: `positive` (Score: +0.87)

- **Category: Sarcasm**
  - *"Elisa said mobile subscriptions grew 7 percent during 2007 , mainly because of customers adopting so-called third generation mobile technology ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"RFID ( Radio Frequency Identification ) is a method of so-called intelligent transport , whereby information can be read and saved remotely ."*
    Ground Truth: `neutral` | Predicted: `positive` (Score: +0.70)

- **Category: Mixed Sentiment**
  - *"Metsaliitto , however , narrowed its net loss for the second quarter of 2007 to 5.0 mln euro $ 6.9 mln from 61 mln euro $ 83.7 mln a year ago ."*
    Ground Truth: `positive` | Predicted: `negative` (Score: -0.32)
  - *"` Nordea 's definitely too big for Sampo to acquire , ' said an analyst ` But Sampo would appear to have an agenda for Nordea ahead of the privatisation ."*
    Ground Truth: `neutral` | Predicted: `positive` (Score: +0.21)
  - *"However , the company saw its net profit for the third quarter down to EUR1 .4 m from EUR1 .5 m for the corresponding period of 2009 ."*
    Ground Truth: `negative` | Predicted: `positive` (Score: +0.44)

- **Category: Neutral Reporting Of Negative Events**
  - *"The latest result included per-share charges of 5 cents for stock compensation , 1 cent for research and development and 1 cent for strategic investments ."*
    Ground Truth: `neutral` | Predicted: `negative` (Score: -0.27)

- **Category: Other**
  - *"Net income from life insurance rose to EUR 16.5 mn from EUR 14.0 mn , and net income from non-life insurance to EUR 22.6 mn from EUR 15.2 mn in 2009 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"Net sales totaled EUR 93.6 mn , up from EUR 93.2 mn in the corresponding period in 2005 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)
  - *"Revenue grew by 2 percent to  x20ac 580 million $ 743 million , from  x20ac 569 million ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.00)

#### Model: `roberta` on Financial PhraseBank (test, N=342)

- **Category: Domain Terms**
  - *"Cost cutting measures , which have produced around EUR70m of savings over the past nine months , have dampened the airline 's loss , Finnair said ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.04)

- **Category: Sarcasm**
  - *"LONDON MarketWatch -- Nokia nok said it 's won a five-year services contract to run Hutchison Essar 's network operations in nine locations in India ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.18)

- **Category: Mixed Sentiment**
  - *"Operating profit for the nine-month period increased from EUR13 .6 m , while net sales increased from EUR394 .7 m , as compared to the corresponding period in 2005 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.43)
  - *"Operating profit for the three-month period increased from EUR1 .2 m , while revenue increased from EUR20 .2 m , as compared to the corresponding period in 2005 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.42)
  - *"Metsaliitto , however , narrowed its net loss for the second quarter of 2007 to 5.0 mln euro $ 6.9 mln from 61 mln euro $ 83.7 mln a year ago ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: -0.09)

- **Category: Other**
  - *"Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007 representing 7.7 % of net sales ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.37)
  - *"Net income from life insurance rose to EUR 16.5 mn from EUR 14.0 mn , and net income from non-life insurance to EUR 22.6 mn from EUR 15.2 mn in 2009 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.34)
  - *"Net sales of Finnish food industry company L+�nnen Tehtaat 's continuing operations increased by 13 % in 2008 to EUR 349.1 mn from EUR 309.6 mn in 2007 ."*
    Ground Truth: `positive` | Predicted: `neutral` (Score: +0.41)

#### Model: `fine_tuned` on Financial PhraseBank (test, N=342)

- **Category: Other**
  - *"ADP News - Apr 22 , 2009 - Finnish business information systems developer Solteq Oyj HEL : STQ1V said today its net loss widened to EUR 189,000 USD 245,000 for the first quarter of 2009 from EUR 10,000 for the same peri"*
    Ground Truth: `negative` | Predicted: `positive` (Score: +0.97)
  - *"Amanda said that it had already made a USD5 .0 m investment commitment in Russia Partners II fund in July 2005 ."*
    Ground Truth: `neutral` | Predicted: `positive` (Score: +0.92)
  - *"The refining margin for the year was $ 13.39 - bbl , compared to $ 10.46 - bbl in the prior year ."*
    Ground Truth: `positive` | Predicted: `negative` (Score: -0.42)

#### Model: `finbert` on Financial PhraseBank (test, N=342)

- **Category: Negation**
  - *"Finnish meat company Atria can no longer promise a sufficient amount of domestic beef to its customers ."*
    Ground Truth: `negative` | Predicted: `neutral` (Score: -0.18)

- **Category: Domain Terms**
  - *"Negotiations with representatives of the personnel regarding the restructuring process have now been ended ."*
    Ground Truth: `neutral` | Predicted: `negative` (Score: -0.76)

- **Category: Other**
  - *"ADP News - Apr 22 , 2009 - Finnish business information systems developer Solteq Oyj HEL : STQ1V said today its net loss widened to EUR 189,000 USD 245,000 for the first quarter of 2009 from EUR 10,000 for the same peri"*
    Ground Truth: `negative` | Predicted: `positive` (Score: +0.89)
  - *"The company reported a profit of 800,000 euro ($ 1.2 mln)on the sale of its Varesvuo Partners sub-group and a loss of 400,000 euro $ 623,000 caused by the sale of its program production subsidiary Oy Filmiteollisuus Fine Ab ."*
    Ground Truth: `neutral` | Predicted: `negative` (Score: -0.95)
  - *"Finnish publishing and printing group Ilkka-Yhtym+� will introduced a staff smoking ban as of the beginning of 2007 at the company 's three newspapers ."*
    Ground Truth: `neutral` | Predicted: `negative` (Score: -0.54)

---

## 7. Qualitative Observations (Annotator & Engineer Notes)

<!-- BEGIN:manual:qualitative_observations -->
<!-- Annotator & engineer qualitative observations will be filled in by hand. -->
<!-- END:manual:qualitative_observations -->

---

## 8. Limitations & Threats to Validity

1. **Headline Brevity**: Headlines condense complex stories into 10–20 words, eliminating necessary body-copy context.
2. **Domain Shift**: Models trained on social media text (tweets) carry priors for conversational emotion, slang, and exclamation that do not transfer cleanly to formal journalistic journalism.
3. **Labels from SEntFiN's Authors**: The project has no headline labels of its own (ADR-047). SEntFiN labels a company, not the sentence, and labels regulators neutral by rule, so the drop from the PhraseBank to SEntFiN mixes two changes, new headlines and different labelling rules. The drop alone cannot separate them.
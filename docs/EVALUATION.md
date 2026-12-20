# Model Evaluation, Benchmark Results, and Error Analysis

> **Empirical Integrity Mandate**: All numerical tables in this document are automatically generated from `reports/eval/benchmark_results.json` by `scripts/evaluate.py` via `make eval`. No metrics are manually typed.

---

## 1. Research Question & Evaluation Objectives

The core research question guiding this evaluation is: **How reliable are off-the-shelf and domain-specialized sentiment models on real-world news headlines, and what specific linguistic failure modes drive their misclassifications?**

Models are benchmarked against:
1. **Public Domain Benchmark**: Financial PhraseBank (`Sentences_AllAgree`), testing financial domain sentiment precision.
2. **In-domain headlines**: evaluated only when a human-annotated set is passed with `--in-domain-path`. None has been run yet.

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

---

## 3. Contamination Policy & Data Leakage Protocol

> [!IMPORTANT]
> **Contamination Notice**: FinBERT (`ProsusAI/finbert`) was pre-trained and fine-tuned directly on the Financial PhraseBank training corpus. Evaluating FinBERT on Financial PhraseBank constitutes an **in-sample evaluation** and does not measure true generalization. In our reports, FinBERT is explicitly flagged as **Contaminated**, shown apart from the other models and left out of every comparison.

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

### 5.3 Fine-Tuned DistilRoBERTa: Multi-Seed Training Variance

To guard against cherry-picking a single stochastic checkpoint, the fine-tuning pipeline trains across several random seeds using the Hugging Face Trainer with validation checkpoint selection. We report sample mean ± standard deviation ($\mu \pm \sigma$) across all runs.

#### Multi-Seed Reproducibility

| Run / Seed | Val Acc | Val Macro-F1 | FPB Test Acc | FPB Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Seed `42` | 98.5% | 0.983 | 97.4% | 0.959 |
| Seed `43` | 98.2% | 0.975 | 98.2% | 0.974 |
| Seed `44` | 98.2% | 0.975 | 96.8% | 0.950 |
| **Mean ± Std (μ ± σ)** | **98.3% ± 0.2%** | **0.977 ± 0.005** | **97.5% ± 0.7%** | **0.961 ± 0.012** |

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
3. **In-Domain Benchmark Scope**: Evaluating model generalization requires real human-annotated multi-topic datasets with multi-annotator agreement protocols.
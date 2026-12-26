# Evaluating Cross-Domain Generalization and Feature Attribution Faithfulness in News Headline Sentiment Analysis

**Author**: Dhrupalsinh Solanki  
**Affiliation**: Department of Computer Engineering, LDRP Institute of Technology and Research, Gandhinagar, Gujarat, India  
**Format**: Technical Report (Conference Submission Format)  
**BibTeX Reference**: [docs/report/references.bib](references.bib)

---

## Abstract

Automated sentiment analysis of news headlines plays a critical role in media monitoring and economic surveillance. However, operational deployment is frequently impeded by distribution shift across reporting styles and the opacity of deep representations. In this paper, we establish an evaluation and explainability framework for news headline sentiment analysis. On the Financial PhraseBank benchmark test split ($N=342$) we evaluate two reference baselines (majority class, TF-IDF with logistic regression), a rule-based lexicon (VADER), two off-the-shelf transformers (Twitter-RoBERTa, and FinBERT, which is contaminated and reported apart) and a DistilRoBERTa model fine-tuned with three seeds, with paired-bootstrap comparisons between them. Furthermore, we implement feature attribution using Leave-One-Out Occlusion, Layer Integrated Gradients, and SHAP, and evaluate their faithfulness by normalized AOPC (Edin et al., 2025), deleting a headline's words in the order each method ranks them until none is left; on a fixed sample of 200 headlines from each of the PhraseBank and SEntFiN test sets, measured by normalized comprehensiveness, a deletion test that may favour methods built from deletions, SHAP's explanations were the most faithful on SEntFiN, ahead of occlusion and then Integrated Gradients, and all three methods explained the fine-tuned DistilRoBERTa more faithfully on SEntFiN than on PhraseBank sentences of 19 words or fewer. We then score every model on SEntFiN 1.0, Indian financial news headlines labelled for each company they name by the dataset's authors (Sinha et al., 2022), and report the drop in Macro-F1 from the PhraseBank test split to SEntFiN single test, and the accuracy per company decision on headlines whose companies have different labels. A DistilRoBERTa model fine-tuned on SEntFiN with three seeds is scored on SEntFiN only and compared with the model fine-tuned on the PhraseBank and with TF-IDF + logistic regression trained on SEntFiN. Plausibility against human rationales was not measured.

On SEntFiN's Indian financial headlines, DistilRoBERTa fine-tuned on the Financial PhraseBank did not hold up: its Macro-F1 fell from 0.959 [0.929, 0.984] to 0.758 [0.734, 0.781], a drop that mixes new headlines with different labelling rules, while DistilRoBERTa fine-tuned on SEntFiN reached 0.897 [0.879, 0.915]. The PhraseBank model's explanations did hold up on one measure, normalized comprehensiveness by deletion, on which SHAP was the most faithful method averaged over four models, though that test may favour methods that, like SHAP, work by deleting words.

---

## 1. Introduction

Automated news sentiment analysis has emerged as a core primitive in high-stakes socio-economic systems, including macroeconomic forecasting, quantitative finance, and public opinion tracking (Malo et al., 2014). News headlines, in particular, serve as the primary distillation of breaking events; their polarity drives rapid market re-pricing and algorithmic information dissemination.

Despite widespread adoption, practitioners face two foundational challenges:
1. **The Generalization Gap across Reporting Domains**: Models pre-trained or fine-tuned on curated financial press releases (e.g., regulatory filings and corporate earnings announcements) frequently encounter distribution shifts when deployed on real-world news feeds. Journalistic reporting encompasses diverse news beats (markets, technology, climate, geopolitics) characterized by rhetorical irony, contrastive clauses, and colloquial phrasing.
2. **Opacity and the Alignment of Explanations**: Black-box predictions from deep bidirectional transformer encoders (Liu et al., 2019) cannot be audited without feature attributions. However, post-hoc explanation techniques can provide an illusion of interpretability without faithfully representing the model's actual decision logic (Samek et al., 2017).

In this paper, we investigate two primary research questions:
- **RQ1 (Domain Transferability)**: What is the quantifiable performance degradation when sentiment models trained on formal financial regulatory text are transferred to diverse journalistic news headlines?
- **RQ2 (Explanation Faithfulness vs. Plausibility)**: Do gradient-based and game-theoretic feature attribution methods faithfully capture model sensitivity under input perturbation, and do they align with human journalistic rationales?

To address these questions, we construct an end-to-end sentiment analysis framework. We evaluate models using non-parametric percentile bootstrap confidence intervals (Efron & Tibshirani, 1993) and multi-seed protocols. We evaluate explanations by deleting words in the order they rank them (AOPC) (Samek et al., 2017; Petsiuk et al., 2018), normalized for each headline and model as Edin et al. (2025) propose.

---

## 2. Related Work

### 2.1 Lexicon and Transformer Sentiment Models
Early sentiment classification relied predominantly on handcrafted lexical resources. VADER (Hutto & Gilbert, 2014) combines rule-based heuristic modifiers (capitalization, punctuation, and negation words) with a general-domain sentiment dictionary. While computationally lightweight, lexicon approaches suffer from out-of-vocabulary terms and syntactic insensitivity.

The advent of transformer representations revolutionized text classification (Liu et al., 2019; Sanh et al., 2019). In financial domains, Araci (2019) introduced FinBERT, fine-tuning BERT on financial domain corpora. In social media domains, Barbieri et al. (2020) introduced TweetEval RoBERTa for tweet sentiment. However, fine-tuning on domain-specific corpora often results in domain brittleness when evaluated on out-of-distribution text [CITATION NEEDED: cross-domain NLP transfer brittleness].

### 2.2 Explainability and Faithfulness in NLP
Feature attribution methods attribute a scalar prediction score to individual input tokens. Sundararajan et al. (2017) introduced Integrated Gradients (IG), an axiomatic path-integral approach satisfying Completeness and Implementation Invariance. Lundberg & Lee (2017) proposed SHAP (SHapley Additive exPlanations), framing feature importance via cooperative game theory Shapley values.

Crucially, recent literature emphasizes the distinction between *faithfulness* (whether attributions mirror internal model mechanisms) and *plausibility* (whether attributions agree with human domain intuitions) (DeYoung et al., 2020). Faithfulness is typically evaluated using perturbation tests, such as Area Over the Perturbation Curve (AOPC) (Samek et al., 2017; Petsiuk et al., 2018), where salient tokens are iteratively ablated.

---

## 3. Data and Annotation

### 3.1 Financial PhraseBank Benchmark
We adopt the Financial PhraseBank dataset (Malo et al., 2014) as our formal domain benchmark. To guarantee an unambiguous ground truth, we utilize the 100% agreement subset (`Sentences_AllAgree`, consisting of 2,264 sentences annotated by 16 financial experts). We partition the dataset deterministically using seed 42 into:
<!-- BEGIN:generated:report_splits -->
- **Train Split**: 1,582 sentences (69.9%)
- **Validation Split**: 338 sentences (14.9%)
- **Held-Out Test Split**: 342 sentences (15.1%)

2 train sentences that also appeared in validation or test were removed from train (ADR-040), so the splits hold 2,262 of the subset's 2,264 sentences.
<!-- END:generated:report_splits -->

The split indices are permanently archived in `splits.json` to ensure reproducible evaluation. The class distribution in the test split exhibits notable imbalance: 86 Positive (25.1%), 210 Neutral (61.4%), and 46 Negative (13.5%).

### 3.2 Synthetic Multi-Beat News Headline Development Set
For pipeline testing and test suite verification, we constructed a synthetic, author-written collection of 300 headlines (`data/benchmarks/synthetic_dev_set.jsonl`). This dataset is explicitly for pipeline testing only, not an authentic human benchmark.

Sampling was balanced across five synthetic topic categories:
1. **Markets**: Equity indices, earnings releases, and monetary policy (60 headlines).
2. **Technology**: Artificial intelligence, antitrust, and semiconductor supply chains (60 headlines).
3. **Climate**: Energy transition, emissions targets, and extreme weather events (60 headlines).
4. **Politics**: Legislative negotiations, elections, and fiscal policy (60 headlines).
5. **World**: International trade, diplomacy, and global macroeconomic developments (60 headlines).

### 3.3 SEntFiN 1.0: Indian Financial News Headlines
We use SEntFiN 1.0 (Sinha et al., 2022) as a second test domain. Its authors sampled the headlines from The Economic Times, an Indian business news provider, from 2011 to 2015, and published them with their labels under the MIT licence. The headlines are The Economic Times' text; we rely on the authors' release and collect nothing from the newspaper's site (ADR-047).

Three annotators labelled each company, index, sector or commodity that a headline names as positive, neutral or negative. A label describes that company, not the headline, and a regulator or government body is neutral by rule. A headline that names one company is in the set `single`, which we split within each label into train, validation and test (seed 42). A headline that names several is in `agree` when their labels are the same and in `mixed` when they differ; both are for testing only, and a `mixed` headline has no headline label (ADR-046). For `single` and `agree`, the label the companies share stands in for the headline's label. The counts are in `docs/DATA_CARD.md`, generated from `data/benchmarks/sentfin/metadata.json`.

### 3.4 Labeling Protocol and Annotation Status
Annotation schemas and Cohen's kappa verification tooling (`newsent label`, `newsent label-agreement`) are implemented in the CLI and storage layer. The planned set of fresh headlines, to be labelled independently by two people, was dropped (ADR-047 in `docs/DECISIONS.md`), so the project has no headline labels of its own: the SEntFiN labels come from its authors. Human rationale span collection remains pending human work.

---

## 4. Models and Continuous Alignment

We establish evaluation interfaces for eight sentiment models:
1. **Majority baseline**: Always predicts neutral, the most common Financial PhraseBank class. It is the floor any model has to clear, and is used in evaluation only.
2. **TF-IDF + logistic regression**: Word and bigram TF-IDF features with a class-balanced logistic regression, trained on our Financial PhraseBank train split only.
3. **VADER (Rule-Based Baseline)**: A lexicon model evaluating valence intensity and rule-based modifications (Hutto & Gilbert, 2014). Predictions use standard thresholds: Positive if compound $\ge 0.05$, Negative if compound $\le -0.05$, else Neutral.
4. **Twitter-RoBERTa**: `cardiffnlp/twitter-roberta-base-sentiment-latest`, a RoBERTa-base encoder of about 125M parameters trained on social media text (Barbieri et al., 2020), at a pinned revision.
5. **FinBERT**: `ProsusAI/finbert`, a BERT model fine-tuned for financial sentiment (Araci, 2019), at a pinned revision. It was fine-tuned on Financial PhraseBank, so its result there is contaminated: it is reported apart and left out of every comparison on the PhraseBank. It is contaminated on the PhraseBank only, so on SEntFiN it is compared like the other models, and its drop from the PhraseBank to SEntFiN is not reported (ADR-049).
6. **Fine-Tuned DistilRoBERTa**: `distilbert/distilroberta-base` fine-tuning on our Financial PhraseBank train split across three seeds with validation Macro-F1 checkpoint selection.
7. **TF-IDF + logistic regression (SEntFiN)**: The same pipeline as model 2, trained on SEntFiN `single` train: the baseline for the models trained on SEntFiN.
8. **DistilRoBERTa fine-tuned on SEntFiN**: The base model, revision and hyperparameters of model 6, fine-tuned on SEntFiN `single` train with three seeds; each checkpoint and the seed are chosen on SEntFiN validation (`configs/train_sentfin.yaml`). It was trained on a GPU with `notebooks/04_finetune_sentfin.ipynb`; each seed's scores are in `reports/training_sentfin/run_summary.json`.

Models 7 and 8 are scored on SEntFiN only.

Models are compared with a paired bootstrap of the Macro-F1 difference on the same test sentences. The main comparisons, fixed before any run (ADR-039), are Twitter-RoBERTa against TF-IDF + logistic regression, the fine-tuned model against TF-IDF + logistic regression, and VADER against the majority baseline; every other pair is exploratory.

On SEntFiN single test, the main comparisons, fixed before any model ran on SEntFiN (ADR-049), are the model fine-tuned on the PhraseBank against TF-IDF + logistic regression, the model fine-tuned on SEntFiN against the one fine-tuned on the PhraseBank, and the model fine-tuned on SEntFiN against TF-IDF + logistic regression (SEntFiN). The drop of the model fine-tuned on the PhraseBank is the main domain-gap result. Every other pair, every other drop and every result on `agree` and `mixed` is exploratory.

### 4.1 Continuous Score Alignment
To enable direct comparison between rule-based compound scores and transformer outputs, we map transformer softmax probabilities to a signed directional continuous score $S(T) \in [-1.0, 1.0]$:
$$S(T) = P(\text{positive}) - P(\text{negative})$$
Here, $P(\text{neutral})$ acts as an implicit dampener: high neutral probability forces both $P(\text{pos})$ and $P(\text{neg})$ to be small, driving $S(T)$ toward 0.0.

---

## 5. Evaluation Setup

### 5.1 Statistical Evaluation Metrics
Because class distributions are imbalanced in Financial PhraseBank (61.4% neutral), standard accuracy masks majority-class collapse. We report unweighted Macro-F1:
$$\text{Macro-F1} = \frac{1}{3} \sum_{c \in \{\text{pos}, \text{neu}, \text{neg}\}} F1_c$$
To evaluate sampling variance without parametric normality assumptions, we compute 95% confidence intervals via non-parametric empirical percentile bootstrap ($B=1,000$ resamples with replacement, seed 42) (Efron & Tibshirani, 1993).

### 5.2 Contamination Protocol
Our evaluation runner includes a contamination inspection check to verify training data separation across evaluated architectures. FinBERT is the only model whose model card names a benchmark we test on, the Financial PhraseBank. What each public model's card says about its training data, and whether SEntFiN could be in it, is a limitation (Section 9), not a result.

### 5.3 Domain Generalization Gap
Cross-domain degradation is defined as:
$$\Delta_{\text{domain}} = \text{Macro-F1}_{\text{FPB}} - \text{Macro-F1}_{\text{SEntFiN}}$$
where the PhraseBank score is on its test split and the SEntFiN score on SEntFiN single test. The two test sets hold different sentences, so the 95% interval of the drop comes from bootstrap resamples that draw each set on its own (ADR-049). The drop mixes new headlines with different labelling rules (Section 9).

---

## 6. Empirical Results

### 6.1 Benchmark Performance Comparison
The following table details benchmark results extracted directly from `reports/eval/benchmark_results.json`:

<!-- BEGIN:generated:report_benchmark -->
| Model | Accuracy | Macro-F1 (95% CI) | Macro-F1, 3 seeds (μ ± σ) | Macro-F1 without near-duplicates (N=339) | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Majority baseline | 61.4% | 0.254 [0.239, 0.266] | — | 0.254 [0.239, 0.267] | Constant baseline (always neutral) |
| TF-IDF + logistic regression | 88.6% | 0.826 [0.766, 0.875] | — | 0.822 [0.767, 0.871] | Trained on PhraseBank train |
| VADER | 59.1% | 0.507 [0.446, 0.569] | — | 0.509 [0.445, 0.568] | Zero-shot (general-purpose lexicon) |
| Twitter-RoBERTa | 72.2% | 0.587 [0.510, 0.655] | — | 0.592 [0.520, 0.655] | Zero-shot (trained on tweets) |
| Fine-tuned DistilRoBERTa | 97.4% | 0.959 [0.929, 0.984] | 0.961 ± 0.012 | 0.958 [0.925, 0.984] | Trained on PhraseBank train |

**Contaminated: trained on Financial PhraseBank, so shown apart and left out of every comparison.**

| Model | Accuracy | Macro-F1 (95% CI) | Macro-F1, 3 seeds (μ ± σ) | Macro-F1 without near-duplicates (N=339) | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| FinBERT | 97.4% | 0.960 [0.933, 0.983] | — | 0.960 [0.930, 0.983] | Contaminated |

*Table 1: Benchmark Performance on Financial PhraseBank (test, $N=342$). Macro-F1 is reported with 95% empirical percentile bootstrap confidence intervals ($B=1,000$). Models not listed were not run.*

*Fine-tuned DistilRoBERTa is seed 42 of seeds 42, 43, 44, chosen on validation Macro-F1; the test split played no part in the choice. Its seeds column is the mean ± standard deviation of the test Macro-F1 of all 3 seeds.*

*The near-duplicates column leaves out the 3 test sentences that `splits.json` lists as near-duplicates of train sentences (ADR-040).*

| Comparison (A vs B) | Kind | Macro-F1 A | Macro-F1 B | A − B [95% CI] |
| :--- | :--- | :---: | :---: | :---: |
| Twitter-RoBERTa vs TF-IDF + logistic regression | Main | 0.587 | 0.826 | -0.238 [-0.337, -0.141] |
| Fine-tuned DistilRoBERTa vs TF-IDF + logistic regression | Main | 0.959 | 0.826 | +0.133 [+0.075, +0.194] |
| VADER vs Majority baseline | Main | 0.507 | 0.254 | +0.253 [+0.189, +0.317] |
| TF-IDF + logistic regression vs Majority baseline | Exploratory | 0.826 | 0.254 | +0.572 [+0.513, +0.621] |
| VADER vs TF-IDF + logistic regression | Exploratory | 0.507 | 0.826 | -0.319 [-0.404, -0.229] |
| Twitter-RoBERTa vs Majority baseline | Exploratory | 0.587 | 0.254 | +0.334 [+0.260, +0.398] |
| Twitter-RoBERTa vs VADER | Exploratory | 0.587 | 0.507 | +0.081 [-0.000, +0.157] |
| Fine-tuned DistilRoBERTa vs Majority baseline | Exploratory | 0.959 | 0.254 | +0.705 [+0.671, +0.734] |
| Fine-tuned DistilRoBERTa vs VADER | Exploratory | 0.959 | 0.507 | +0.452 [+0.387, +0.517] |
| Fine-tuned DistilRoBERTa vs Twitter-RoBERTa | Exploratory | 0.959 | 0.587 | +0.371 [+0.302, +0.448] |

*Paired bootstrap: 10,000 resamples of the same test sentences for both models, seed 42, 95% percentile interval. An interval that excludes zero means A and B differ on this test set. The main comparisons were fixed in ADR-039 before any run; the others are exploratory. The contaminated model is left out of every comparison.*

#### Result Table 1: Domain Gap

| Model | Training | Financial PhraseBank test (N=342) | SEntFiN single test (N=1190) | SEntFiN single test, 3 seeds (μ ± σ) | Drop, PhraseBank − SEntFiN [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Majority baseline | Constant baseline (always neutral) | 0.254 [0.239, 0.266] | 0.170 [0.158, 0.180] | — | +0.084 [+0.068, +0.100] |
| TF-IDF + logistic regression | Trained on PhraseBank train | 0.826 [0.766, 0.875] | 0.420 [0.391, 0.450] | — | +0.406 [+0.341, +0.463] |
| VADER | Zero-shot (general-purpose lexicon) | 0.507 [0.446, 0.569] | 0.518 [0.489, 0.545] | — | -0.011 [-0.078, +0.056] |
| Twitter-RoBERTa | Zero-shot (trained on tweets) | 0.587 [0.510, 0.655] | 0.609 [0.581, 0.637] | — | -0.021 [-0.098, +0.049] |
| Fine-tuned DistilRoBERTa | Trained on PhraseBank train | 0.959 [0.929, 0.984] | 0.758 [0.734, 0.781] | — | +0.201 [+0.163, +0.236] (main) |
| FinBERT | Trained on PhraseBank | 0.960 [0.933, 0.983] (contaminated) | 0.746 [0.719, 0.769] | — | not reported |
| TF-IDF + logistic regression (SEntFiN) | Trained on SEntFiN single train | — | 0.805 [0.782, 0.827] | — | — |
| DistilRoBERTa fine-tuned on SEntFiN | Trained on SEntFiN single train | — | 0.897 [0.879, 0.915] | 0.890 ± 0.011 | — |

*Macro-F1 with its 95% CI from 1,000 bootstrap resamples (seed 42). The drop is the PhraseBank score minus the SEntFiN score; its 95% CI comes from 10,000 resamples that draw each test set on its own (seed 42), because the two sets hold different sentences (ADR-049).*

*The drop of Fine-tuned DistilRoBERTa is the main result, fixed in ADR-049 before any SEntFiN run; the other drops are exploratory.*

*FinBERT was trained on the Financial PhraseBank, so its PhraseBank score is contaminated and its drop is not reported. Its model card names no SEntFiN data, so on SEntFiN it is compared like the other models (ADR-049).*

*Models trained on SEntFiN are scored on SEntFiN only, so they have no PhraseBank score and no drop.*

*DistilRoBERTa fine-tuned on SEntFiN is seed 42 of seeds 42, 43, 44, chosen on SEntFiN validation Macro-F1; SEntFiN test played no part in the choice. Its seeds column is the mean ± standard deviation of the SEntFiN single test Macro-F1 of all 3 seeds.*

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

#### Result Table 2: Conflicting Headlines

| Model | SEntFiN single test (1190 headlines, 1190 decisions) | Agree (1608 headlines, 3659 decisions) | Mixed (1226 headlines, 2806 decisions) | Mixed, positive and negative (156 headlines, 371 decisions) |
| :--- | :---: | :---: | :---: | :---: |
| Ceiling: best one-label model | 1.000 | 1.000 | 0.554 | 0.534 |
| Majority baseline | 0.341 [0.312, 0.369] | 0.450 [0.425, 0.476] | 0.416 [0.405, 0.427] | 0.032 [0.016, 0.049] |
| TF-IDF + logistic regression | 0.475 [0.446, 0.504] | 0.472 [0.448, 0.497] | 0.421 [0.410, 0.432] | 0.081 [0.054, 0.109] |
| VADER | 0.518 [0.489, 0.545] | 0.566 [0.542, 0.590] | 0.424 [0.410, 0.437] | 0.364 [0.328, 0.397] |
| Twitter-RoBERTa | 0.614 [0.587, 0.642] | 0.670 [0.646, 0.695] | 0.449 [0.437, 0.460] | 0.162 [0.125, 0.200] |
| Fine-tuned DistilRoBERTa | 0.756 [0.732, 0.780] | 0.709 [0.686, 0.731] | 0.473 [0.463, 0.482] | 0.429 [0.394, 0.460] |
| FinBERT | 0.744 [0.717, 0.767] | 0.679 [0.653, 0.704] | 0.464 [0.453, 0.475] | 0.391 [0.351, 0.428] |
| TF-IDF + logistic regression (SEntFiN) | 0.805 [0.781, 0.827] | 0.780 [0.759, 0.800] | 0.472 [0.461, 0.482] | 0.429 [0.396, 0.459] |
| DistilRoBERTa fine-tuned on SEntFiN | 0.897 [0.879, 0.914] | 0.865 [0.847, 0.882] | 0.505 [0.496, 0.513] | 0.477 [0.452, 0.501] |

*Accuracy per company decision: each company label is one decision, and a headline's label is right for the companies that have it. The ceiling is the share of decisions that the best single label for each headline gets right; no model that gives one label per headline can score higher.*

*95% CI from 1,000 bootstrap resamples of whole headlines (seed 42), because the decisions of one headline share its label.*

*The last column holds the mixed headlines whose companies include both a positive and a negative label. It is part of the mixed column, so its interval rests on fewer headlines.*

*All results in this table are exploratory (ADR-049).*
<!-- END:generated:report_benchmark -->

### 6.2 Multi-Seed Stability and Domain Generalization Gap
The fine-tuned model was trained with seeds 42, 43 and 44; the seed in Table 1 was chosen on validation Macro-F1. Table 1 also gives the mean and standard deviation over the three seeds, and `docs/report/markdown_tables/table_multiseed.md` gives each seed's validation and test results. Result Table 1 in Section 6.1 gives each model's Macro-F1 on both test sets and the drop between them, and Result Table 2 gives the accuracy per company decision on SEntFiN, next to the best score a model that gives one label per headline could reach.

---

## 7. Explainability and Faithfulness

### 7.1 Explainability Methods
We implement three feature attribution algorithms:
1. **Leave-One-Out Occlusion**: Computes marginal delta $w_i = S(T) - S(T \setminus \{t_i\})$.
2. **Layer Integrated Gradients (IG)**: Approximates the path integral of gradients on the word embeddings along a straight line from a baseline, in which every token except the special tokens is replaced by the padding token, to the input (Sundararajan et al., 2017), by a sum over 50 steps; the error of that sum is measured per headline and model, and reported as exploratory (ADR-066). Tokenizer pieces are mapped onto words by character offsets.
3. **SHAP**: Estimates Shapley values with one player per word from sampled permutations, using shap's Permutation explainer over a binary word mask with a fixed seed. The estimates sum exactly to the score of the text minus the score of the empty text (Lundberg & Lee, 2017), but each is an approximation, made from fewer permutations the longer the headline.

Where deep models cannot be loaded, explainers record an explicit approximation flag (`is_approximation: true`, `approximation_of: "occlusion"`).

### 7.2 Faithfulness by Normalized AOPC
Each method explains the probability of the label the model predicts (ADR-053). For a headline $x$ of $N$ words, an order deletes the words one at a time until none is left, and $S_k$ is the set gone after $k$ steps. Its AOPC (Samek et al., 2017) is the mean fall in that probability:
$$\text{AOPC} = \frac{1}{N} \sum_{k=1}^{N} \big[f(x) - f(x \setminus S_k)\big]$$
The difference is signed, so a deletion that raises the probability counts against the method. Deleting the words with the highest weights first measures **comprehensiveness**, where higher is better; deleting the lowest first measures **sufficiency**, where lower is better.

A raw AOPC cannot be compared from one headline or model to another, so each is set between the worst and the best AOPC of any order for that headline and model (Edin et al., 2025):
$$\text{normalized} = \frac{\text{AOPC} - \text{worst}}{\text{best} - \text{worst}}$$
On headlines of 12 words or fewer an exact search finds both bounds; above that a beam search of width 10 finds them, and its bounds are unverified (ADR-055, ADR-063). On headlines of 10 words or fewer the beam runs as well, to be checked against the exact bounds: the check fails if it misses them by more than a hundredth. The width was chosen on validation headlines by a rule fixed before that check (ADR-063), and the notebook writes that check to `reports/explainability/beam_check_val.json`. An order already scored that lies beyond a bound moves the bound out to it, so every score lies between 0 and 1. A headline whose bounds are equal, such as a one-word headline, has no score and is counted apart. Ten seeded random orders per headline show what a method with no information would score (ADR-056).

The models are Twitter-RoBERTa, FinBERT, the fine-tuned DistilRoBERTa and DistilRoBERTa fine-tuned on SEntFiN. The sets are the PhraseBank test split, its sentences no longer than the longest SEntFiN single test headline, and SEntFiN single test (ADR-057). The six main comparisons and the author's predictions were fixed before any run (ADR-052, ADR-051); every other result is exploratory. Section 4 of `docs/EXPLAINABILITY.md` explains the metric in plain language, with a worked example. Table 3 is followed by each set's share of headlines with exact bounds and, as an exploratory check, comparisons 4 to 6 on those headlines only. The limits of Section 9, items 7 to 9, apply to every number in Table 3.

Table 3 is generated from `reports/explainability/faithfulness_results.json`:

<!-- BEGIN:generated:report_faithfulness -->
| Model | Method | PhraseBank test | PhraseBank, 19 words or fewer | SEntFiN single test |
| :--- | :--- | :---: | :---: | :---: |
| Twitter-RoBERTa | Occlusion | 0.587 [0.556, 0.620] | 0.596 [0.559, 0.632] | 0.697 [0.668, 0.725] |
| Twitter-RoBERTa | Integrated Gradients | 0.417 [0.385, 0.455] | 0.463 [0.426, 0.501] | 0.585 [0.554, 0.617] |
| Twitter-RoBERTa | SHAP | 0.614 [0.581, 0.648] | 0.676 [0.644, 0.708] | 0.773 [0.748, 0.795] |
| Twitter-RoBERTa | Random orders | 0.287 [0.269, 0.306] | 0.338 [0.314, 0.362] | 0.418 [0.398, 0.438] |
| Fine-tuned DistilRoBERTa | Occlusion | 0.487 [0.424, 0.552] | 0.519 [0.461, 0.579] | 0.733 [0.684, 0.780] |
| Fine-tuned DistilRoBERTa | Integrated Gradients | 0.556 [0.489, 0.631] | 0.543 [0.483, 0.609] | 0.697 [0.640, 0.751] |
| Fine-tuned DistilRoBERTa | SHAP | 0.604 [0.535, 0.680] | 0.650 [0.593, 0.706] | 0.856 [0.821, 0.890] |
| Fine-tuned DistilRoBERTa | Random orders | 0.260 [0.223, 0.300] | 0.278 [0.245, 0.313] | 0.390 [0.354, 0.424] |
| FinBERT | Occlusion | 0.451 [0.396, 0.507] | 0.458 [0.407, 0.509] | 0.719 [0.681, 0.753] |
| FinBERT | Integrated Gradients | 0.445 [0.387, 0.510] | 0.428 [0.370, 0.493] | 0.660 [0.616, 0.703] |
| FinBERT | SHAP | 0.572 [0.520, 0.634] | 0.554 [0.499, 0.609] | 0.796 [0.759, 0.826] |
| FinBERT | Random orders | 0.248 [0.221, 0.280] | 0.256 [0.229, 0.284] | 0.411 [0.383, 0.435] |
| DistilRoBERTa fine-tuned on SEntFiN | Occlusion | 0.553 [0.491, 0.618] | 0.492 [0.435, 0.556] | 0.679 [0.631, 0.722] |
| DistilRoBERTa fine-tuned on SEntFiN | Integrated Gradients | 0.592 [0.534, 0.653] | 0.510 [0.447, 0.575] | 0.744 [0.702, 0.781] |
| DistilRoBERTa fine-tuned on SEntFiN | SHAP | 0.717 [0.670, 0.763] | 0.669 [0.617, 0.721] | 0.882 [0.853, 0.908] |
| DistilRoBERTa fine-tuned on SEntFiN | Random orders | 0.221 [0.189, 0.257] | 0.206 [0.177, 0.238] | 0.367 [0.341, 0.393] |
| Averaged over the four models | Occlusion | 0.519 [0.480, 0.564] | 0.516 [0.476, 0.556] | 0.707 [0.678, 0.735] |
| Averaged over the four models | Integrated Gradients | 0.502 [0.459, 0.558] | 0.486 [0.442, 0.535] | 0.672 [0.637, 0.704] |
| Averaged over the four models | SHAP | 0.627 [0.587, 0.673] | 0.637 [0.600, 0.679] | 0.827 [0.802, 0.848] |
| Averaged over the four models | Random orders | 0.254 [0.231, 0.280] | 0.270 [0.247, 0.293] | 0.396 [0.376, 0.415] |

*Table 3: Normalized comprehensiveness by deletion of words (0 is the worst deletion order for that headline and model, 1 the best), the mean over headlines with a 95% CI from 1,000 bootstrap resamples of headlines. Each explainer explains the probability of the label predicted for the whole headline. Headlines: PhraseBank test: 200; PhraseBank, 19 words or fewer: 146; SEntFiN single test: 200, from a fixed sample of 200 headlines per set (seed 42). The PhraseBank test column weights the short and the long sentences by their share of the whole split (ADR-057). Bounds: exact on headlines of 12 words or fewer; above that, those of a beam search of width 10, moved out to every order scored for the headline, and unverified (ADR-063). Integrated Gradients is an approximation: its integral along the path is a sum over a fixed number of steps. SHAP is an approximation: its Shapley values are estimated from sampled permutations.*

| Set | Headlines with exact bounds | Share of the set |
| :--- | :---: | :---: |
| PhraseBank test | 39 of 200 | 11.4% |
| PhraseBank, 19 words or fewer | 39 of 146 | 26.7% |
| SEntFiN single test | 150 of 200 | 75.0% |

*The headlines whose bounds are exact (12 words or fewer); the share weights the PhraseBank strata as Table 3 does (ADR-063).*

| Model | Difference | PhraseBank test | PhraseBank, 19 words or fewer | SEntFiN single test |
| :--- | :--- | :---: | :---: | :---: |
| Twitter-RoBERTa | SHAP − Integrated Gradients | +0.196 [+0.168, +0.225] | +0.213 [+0.186, +0.239] | +0.188 [+0.162, +0.214] |
| Twitter-RoBERTa | Occlusion − Integrated Gradients | +0.170 [+0.138, +0.201] | +0.133 [+0.100, +0.167] | +0.113 [+0.088, +0.137] |
| Twitter-RoBERTa | Occlusion − SHAP | -0.026 [-0.048, -0.005] | -0.080 [-0.108, -0.054] | -0.075 [-0.098, -0.052] |
| Fine-tuned DistilRoBERTa | SHAP − Integrated Gradients | +0.048 [+0.028, +0.070] | +0.107 [+0.078, +0.137] | +0.159 [+0.121, +0.199] |
| Fine-tuned DistilRoBERTa | Occlusion − Integrated Gradients | -0.069 [-0.120, -0.022] | -0.024 [-0.066, +0.017] | +0.036 [-0.015, +0.087] |
| Fine-tuned DistilRoBERTa | Occlusion − SHAP | -0.117 [-0.164, -0.072] | -0.131 [-0.170, -0.095] | -0.123 [-0.160, -0.089] |
| FinBERT | SHAP − Integrated Gradients | +0.128 [+0.098, +0.160] | +0.127 [+0.098, +0.155] | +0.136 [+0.109, +0.163] |
| FinBERT | Occlusion − Integrated Gradients | +0.006 [-0.044, +0.054] | +0.030 [-0.013, +0.071] | +0.059 [+0.029, +0.090] |
| FinBERT | Occlusion − SHAP | -0.122 [-0.167, -0.081] | -0.097 [-0.136, -0.060] | -0.076 [-0.102, -0.050] |
| DistilRoBERTa fine-tuned on SEntFiN | SHAP − Integrated Gradients | +0.126 [+0.096, +0.158] | +0.159 [+0.124, +0.195] | +0.138 [+0.110, +0.167] |
| DistilRoBERTa fine-tuned on SEntFiN | Occlusion − Integrated Gradients | -0.039 [-0.068, -0.010] | -0.017 [-0.052, +0.018] | -0.065 [-0.103, -0.029] |
| DistilRoBERTa fine-tuned on SEntFiN | Occlusion − SHAP | -0.164 [-0.202, -0.128] | -0.177 [-0.216, -0.137] | -0.203 [-0.243, -0.166] |
| Averaged over the four models | SHAP − Integrated Gradients | +0.125 [+0.109, +0.140] | +0.151 [+0.134, +0.169] | **+0.155 [+0.137, +0.174]** |
| Averaged over the four models | Occlusion − Integrated Gradients | +0.017 [-0.008, +0.041] | +0.030 [+0.006, +0.054] | **+0.036 [+0.013, +0.058]** |
| Averaged over the four models | Occlusion − SHAP | -0.107 [-0.130, -0.086] | -0.121 [-0.140, -0.102] | **-0.119 [-0.139, -0.101]** |

*Paired differences between methods in normalized comprehensiveness, by headline, with a 95% CI from 10,000 resamples. Bold: a main comparison of ADR-052; every other result is exploratory.*

| Main comparison (ADR-052) | Model | Difference [95% CI] | CI excludes zero |
| :--- | :--- | :---: | :---: |
| 1. SHAP − Integrated Gradients, SEntFiN single test | Averaged over the four models | +0.155 [+0.137, +0.174] | yes |
| 2. Occlusion − Integrated Gradients, SEntFiN single test | Averaged over the four models | +0.036 [+0.013, +0.058] | yes |
| 3. Occlusion − SHAP, SEntFiN single test | Averaged over the four models | -0.119 [-0.139, -0.101] | yes |
| 4. Occlusion: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.214 [-0.292, -0.140] | yes |
| 5. Integrated Gradients: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.154 [-0.238, -0.071] | yes |
| 6. SHAP: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.206 [-0.272, -0.140] | yes |

*The six main comparisons fixed in ADR-052 before any run. Comparisons 4 to 6 resample the two sets on their own (10,000 resamples).*

| Exploratory: main comparison on exact bounds only | Model | Difference [95% CI] | CI excludes zero |
| :--- | :--- | :---: | :---: |
| 4. Occlusion: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.148 [-0.262, -0.036] | yes |
| 5. Integrated Gradients: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.125 [-0.246, -0.008] | yes |
| 6. SHAP: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.121 [-0.205, -0.036] | yes |

*Comparisons 4 to 6 of ADR-052 again, on the headlines of both sets whose bounds are exact (12 words or fewer). Exploratory (ADR-063); each set is resampled on its own (10,000 resamples).*

| Model | PhraseBank test | PhraseBank, 19 words or fewer | SEntFiN single test |
| :--- | :---: | :---: | :---: |
| Twitter-RoBERTa | 0.753% · 15.7% | 0.758% · 14.4% | 0.732% · 13.5% |
| Fine-tuned DistilRoBERTa | 0.026% · 39.3% | 0.020% · 27.4% | 4.565% · 49.5% |
| FinBERT | 3.589% · 42.7% | 3.385% · 40.4% | 2.134% · 36.5% |
| DistilRoBERTa fine-tuned on SEntFiN | 0.001% · 5.8% | 0.000% · 6.2% | 0.006% · 12.0% |

*The error of Integrated Gradients' sum (exploratory, ADR-066): for each model and set, the median over headlines of |S − (F(headline) − F(start))| / |F(headline) − F(start)|, then the share of headlines above 5%. S is the sum of IG's weights; the path starts at the baseline's word embeddings at the headline's own positions. Both are weighted by stratum like Table 3. A large error points to too few steps rather than to a weak method; main comparisons 1 and 2 involve IG. A headline whose two ends score alike has no relative error and is counted as undefined.*

Headlines left out because all their deletion orders score alike:

| Model | PhraseBank test | PhraseBank, 19 words or fewer | SEntFiN single test |
| :--- | :---: | :---: | :---: |
| Twitter-RoBERTa | 0 | 0 | 0 |
| Fine-tuned DistilRoBERTa | 0 | 0 | 0 |
| FinBERT | 0 | 0 | 0 |
| DistilRoBERTa fine-tuned on SEntFiN | 0 | 0 | 0 |

The beam search (width 10) also ran on the headlines of 10 words or fewer, to be checked against their exact bounds (ADR-055). It missed them by more than 0.01 on 9 of the 388 model-headline pairs of 10 words or fewer: the check failed. Those headlines are scored with their exact bounds; beam bounds are used above 12 words only, where nothing checks them.

| Model | PhraseBank test | SEntFiN single test |
| :--- | :---: | :---: |
| Twitter-RoBERTa | 1 of 18, largest 0.012 | 4 of 79, largest 0.030 |
| Fine-tuned DistilRoBERTa | 0 of 18, largest 0.000 | 1 of 79, largest 0.054 |
| FinBERT | 0 of 18, largest 0.003 | 1 of 79, largest 0.038 |
| DistilRoBERTa fine-tuned on SEntFiN | 0 of 18, largest 0.000 | 2 of 79, largest 0.113 |

*Headlines of 10 words or fewer on which the beam missed an exact bound by more than 0.01, of those checked for the model, and the largest gap, in units of the explained probability.*

Normalized with the beam's bounds, moved out to the orders scored, instead of the exact ones, a score of those headlines would change by up to 0.091 (ADR-063).

On 30 of the 844 model-headline pairs with beam bounds, an order already scored (a method's or a random one) lay beyond the beam's bounds, so the bound was moved to it (ADR-063).

Not run:

- `majority`: not requested in this run
- `tfidf_logreg`: not requested in this run
- `tfidf_logreg_sentfin`: not requested in this run
- `vader`: not requested in this run
<!-- END:generated:report_faithfulness -->

### 7.3 Plausibility against Human Rationales
*Pending real human rationale annotations.*

### 7.4 Inter-Method Agreement
*Not measured: Section 7.2 compares the methods by faithfulness, not by how far their word weights agree.*

---

## 8. Error Analysis

The following table categorizes misclassifications across linguistic failure modes from `reports/eval/benchmark_results.json`:

<!-- BEGIN:generated:report_errors -->
| Evaluation Set | Total Errors | Negation | Domain Terms | Sarcasm | Mixed | Neutral/Neg | Other |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority baseline (FPB) | 132 | 1 | 4 | 2 | 7 | 0 | 118 |
| TF-IDF + logistic regression (FPB) | 39 | 1 | 2 | 1 | 1 | 0 | 34 |
| VADER (FPB) | 140 | 3 | 23 | 2 | 4 | 1 | 107 |
| Twitter-RoBERTa (FPB) | 95 | 0 | 1 | 1 | 5 | 0 | 88 |
| Fine-tuned DistilRoBERTa (FPB) | 9 | 0 | 0 | 0 | 0 | 0 | 9 |
| FinBERT (FPB) | 9 | 1 | 1 | 0 | 0 | 0 | 7 |

*Table 5: Classification Error Distribution on Financial PhraseBank ($N=342$).*

### 8.1 Factual Findings across Failure Modes

**Majority baseline**

1. **Domain Terminology**: On Financial PhraseBank, domain terms accounted for 4 of Majority baseline's 132 misclassifications (3.0%).
2. **Negation and Inversion**: Syntactic negations accounted for 1 error.
3. **Neutral Reporting of Negative Events**: Factual financial disclosures accounted for 0 errors.
4. **Residual Category (Other)**: 118 of the 132 errors matched no category rule.

**TF-IDF + logistic regression**

1. **Domain Terminology**: On Financial PhraseBank, domain terms accounted for 2 of TF-IDF + logistic regression's 39 misclassifications (5.1%).
2. **Negation and Inversion**: Syntactic negations accounted for 1 error.
3. **Neutral Reporting of Negative Events**: Factual financial disclosures accounted for 0 errors.
4. **Residual Category (Other)**: 34 of the 39 errors matched no category rule.

**VADER**

1. **Domain Terminology**: On Financial PhraseBank, domain terms accounted for 23 of VADER's 140 misclassifications (16.4%).
2. **Negation and Inversion**: Syntactic negations accounted for 3 errors.
3. **Neutral Reporting of Negative Events**: Factual financial disclosures accounted for 1 error.
4. **Residual Category (Other)**: 107 of the 140 errors matched no category rule.

**Twitter-RoBERTa**

1. **Domain Terminology**: On Financial PhraseBank, domain terms accounted for 1 of Twitter-RoBERTa's 95 misclassifications (1.1%).
2. **Negation and Inversion**: Syntactic negations accounted for 0 errors.
3. **Neutral Reporting of Negative Events**: Factual financial disclosures accounted for 0 errors.
4. **Residual Category (Other)**: 88 of the 95 errors matched no category rule.

**Fine-tuned DistilRoBERTa**

1. **Domain Terminology**: On Financial PhraseBank, domain terms accounted for 0 of Fine-tuned DistilRoBERTa's 9 misclassifications (0.0%).
2. **Negation and Inversion**: Syntactic negations accounted for 0 errors.
3. **Neutral Reporting of Negative Events**: Factual financial disclosures accounted for 0 errors.
4. **Residual Category (Other)**: 9 of the 9 errors matched no category rule.

**FinBERT**

1. **Domain Terminology**: On Financial PhraseBank, domain terms accounted for 1 of FinBERT's 9 misclassifications (11.1%).
2. **Negation and Inversion**: Syntactic negations accounted for 1 error.
3. **Neutral Reporting of Negative Events**: Factual financial disclosures accounted for 0 errors.
4. **Residual Category (Other)**: 7 of the 9 errors matched no category rule.
<!-- END:generated:report_errors -->

### 8.2 Discussion of Error Patterns
> **[YOUR INTERPRETATION]**: *Insert your qualitative interpretation regarding why the residual 'Other' category dominates error distributions on financial statements.*

---

## Discussion

**Main results.** The fine-tuned DistilRoBERTa did not hold up on SEntFiN's Indian financial headlines: its Macro-F1 dropped by +0.201 [+0.163, +0.236] from the PhraseBank test split to SEntFiN single test. Local training data changed the picture: DistilRoBERTa fine-tuned on SEntFiN led the fine-tuned DistilRoBERTa there by +0.139 [+0.116, +0.162] in Macro-F1, though it learned SEntFiN's labelling rules along with its headlines. On one measure, normalized comprehensiveness by deletion, the fine-tuned DistilRoBERTa's explanations did hold up: all three methods explained it more faithfully on SEntFiN than on PhraseBank sentences of 19 words or fewer. Averaged over the four models, SHAP's explanations were the most faithful on SEntFiN, occlusion's next and Integrated Gradients' least. A faithful explanation follows what the model does, whether the model is right or wrong.

**Exploratory results.** TF-IDF + logistic regression did not hold up either: its Macro-F1 dropped by +0.406 [+0.341, +0.463]. VADER and Twitter-RoBERTa, weak on both test sets, showed no measurable drop. On mixed headlines, the one-label format, not only the models, sets the limit. Every explanation method scored above random word orders for every model and set, but occlusion's lead over Integrated Gradients did not hold for each model on its own.

**What the results do not show.** SEntFiN's headlines come from one outlet, The Economic Times, between 2011 and 2015, so they may not stand for Indian financial headlines in general or today. SEntFiN changes both the headlines and the labelling rules, so these drops cannot be put down to Indian headlines alone. The two sets also differ in length, possibly in the labels the model predicts, and in how many of their bounds are exact, so the results do not show that Indian headlines themselves make explanations more faithful. Occlusion and SHAP delete words, as the metric does, so their lead over Integrated Gradients may come partly from that match, and part of Integrated Gradients' lower score may come from too few steps (exploratory). Headlines with words deleted are not natural text, and beam bounds above 12 words are unverified. Every faithfulness result comes from a fixed sample of 200 headlines per set.

**Predictions recorded before the runs.** The prediction for SEntFiN (ADR-048), "about 0.65", named no model or metric; read as the main result, the outcome was higher. Of the four faithfulness predictions (ADR-051), prediction 4 was right and prediction 2 was wrong, both on main comparisons. On exploratory results, prediction 1 was right and prediction 3 was neither confirmed nor refuted.

---

## 9. Limitations

We explicitly highlight the following methodological constraints:
1. **Synthetic Development Set**: The 300-headline in-domain set is synthetic and author-written for pipeline testing, and appears in no result. The headline labels in our results come from SEntFiN's authors; the project has none of its own.
2. **Single-Sentence Isolation**: Headlines were evaluated in isolation without access to full article text, financial statements, or market context.
3. **Missing Annotations**: The planned double-labeled set of fresh headlines was dropped (ADR-047), so this project has no human headline labels of its own. Human rationale annotations remain pending real human execution.
4. **Two Changes in One Drop**: The drop from the PhraseBank to SEntFiN mixes two changes: the headlines are new, and SEntFiN labels by different rules. Its labels describe a company, not the sentence, and a regulator or government body is labelled neutral by rule (Sinha et al., 2022; Section 3.1.1 of arXiv:2305.12257). The drop alone cannot separate the two.
5. **One Outlet, Older Headlines**: SEntFiN's headlines come from one outlet, The Economic Times, from 2011 to 2015. The results say nothing about newer headlines or other outlets (ADR-047).
6. **Training Data of Public Models**: We know the public models' training data only from what their model cards say, and we cannot check it. None of the cards mentions SEntFiN, which does not show that its headlines are absent:
   - **FinBERT** ([model card](https://huggingface.co/ProsusAI/finbert)): further pre-trained on a subset of the Reuters TRC2 corpus and trained for sentiment on the Financial PhraseBank; the card does not say which PhraseBank subset. Its labelled data, as the card gives it, is the PhraseBank.
   - **Twitter-RoBERTa** ([model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)): trained on tweets from January 2018 to December 2021 and fine-tuned for sentiment on TweetEval. Its labelled data, as the card gives it, is tweets.
   - **DistilRoBERTa** ([model card](https://huggingface.co/distilbert/distilroberta-base)): the base of models 6 and 8, pre-trained on OpenWebTextCorpus, which is unlabelled web text and could hold news headlines. Its only labelled data is what we fine-tune it on.
   - **VADER** ([repository](https://github.com/cjhutto/vaderSentiment)): a lexicon whose word scores were rated by people, with no labelled training set of sentences.
7. **Deletion Favours Methods That Delete**: Occlusion and SHAP find a word's weight by deleting it, alone or with others, and normalized AOPC deletes words too. They are scored on the kind of change they were built from, while Integrated Gradients works from gradients, which deletion never tests. A higher score for occlusion or SHAP may come partly from this match.
8. **Headlines with Words Deleted Are Not Natural Text**: After a few deletions the model reads word strings unlike anything it was trained on. A fall in probability may come from the broken text rather than from the meaning of the words that went.
9. **Beam Bounds above 12 Words Are Unverified**: A beam bound is reached by a real order, so it lies inside the true range and can only make that range too narrow. That stretches the normalized scores of the headline, but keeps the sign of a difference between two methods on it, since both are divided by the same range. A mean over headlines can still move, because a headline whose range is too narrow counts for more in it (ADR-063).

---

## 10. Conclusion

This paper presented an evaluation and explainability framework for news headline sentiment analysis. We reported Financial PhraseBank results for two reference baselines, a lexicon, two pre-trained transformers and a model fine-tuned with three seeds, with paired-bootstrap comparisons between them (Table 1 and the comparison table after it), and measured by normalized AOPC how faithful three feature attribution methods are to four transformers on both test sets (Table 3). We also scored every model, the one fine-tuned on SEntFiN included, on SEntFiN's Indian financial headlines (Result Tables 1 and 2). Plausibility against human rationales was not measured.

Of the two models this project trained on the Financial PhraseBank, neither the fine-tuned DistilRoBERTa nor TF-IDF + logistic regression held up on SEntFiN's Indian financial headlines. VADER and Twitter-RoBERTa, weak on both test sets, showed no measurable drop. Because SEntFiN changes both the headlines and the labelling rules (a label for each company, regulators neutral by rule), these drops cannot be put down to Indian headlines alone. In the main result, the fine-tuned DistilRoBERTa's Macro-F1 fell from 0.959 [0.929, 0.984] on the PhraseBank test split to 0.758 [0.734, 0.781] on SEntFiN single test, a drop of +0.201 [+0.163, +0.236]. The Macro-F1 of TF-IDF + logistic regression dropped by +0.406 [+0.341, +0.463] (exploratory), yet the fine-tuned DistilRoBERTa still led TF-IDF + logistic regression on SEntFiN by +0.339 [+0.304, +0.373] in Macro-F1. The Macro-F1 drops of VADER (-0.011 [-0.078, +0.056]) and Twitter-RoBERTa (-0.021 [-0.098, +0.049]) have intervals that include zero (exploratory).

Local training data changed the picture. DistilRoBERTa fine-tuned on SEntFiN, trained on SEntFiN single train, reached a Macro-F1 of 0.897 [0.879, 0.915] on SEntFiN single test (0.890 ± 0.011 over its three seeds). On that test set, DistilRoBERTa fine-tuned on SEntFiN led the fine-tuned DistilRoBERTa by +0.139 [+0.116, +0.162] in Macro-F1, and led TF-IDF + logistic regression (SEntFiN) by +0.092 [+0.068, +0.115] in Macro-F1, though it learned SEntFiN's labelling rules along with its headlines. TF-IDF + logistic regression (SEntFiN) also led the fine-tuned DistilRoBERTa, by +0.047 [+0.019, +0.075] in Macro-F1 (exploratory).

On mixed headlines, whose companies carry different labels, a single label per headline can reach an accuracy per company decision of at most 0.554, the ceiling in Result Table 2. The best-scoring model, DistilRoBERTa fine-tuned on SEntFiN, reached an accuracy per company decision of 0.505 [0.496, 0.513] (exploratory), so on these headlines the one-label format, not only the models, sets the limit.

The explanation half of the research question now has an answer on one measure, normalized comprehensiveness by deletion: the fine-tuned DistilRoBERTa's explanations held up on Indian headlines, and SHAP's explanations were the most faithful there.

In the main comparisons on SEntFiN single test, averaged over the four models, normalized comprehensiveness differed by +0.155 [+0.137, +0.174] for SHAP − Integrated Gradients, by +0.036 [+0.013, +0.058] for occlusion − Integrated Gradients and by -0.119 [-0.139, -0.101] for occlusion − SHAP. Every interval excludes zero, so by this measure, on Indian headlines, SHAP's explanations were the most faithful, occlusion's next and Integrated Gradients' least. For the fine-tuned DistilRoBERTa, normalized comprehensiveness on PhraseBank sentences of 19 words or fewer minus that on SEntFiN single test was -0.214 [-0.292, -0.140] with occlusion, -0.154 [-0.238, -0.071] with Integrated Gradients and -0.206 [-0.272, -0.140] with SHAP, so all three methods explained it more faithfully on Indian headlines, although its Macro-F1 fell there. A faithful explanation follows what the model does, whether the model is right or wrong. The two sets differ in more than where the headlines come from: in length within 19 words, possibly in the labels the model predicts, and in how many of their bounds are exact, so this result does not show that Indian headlines themselves make explanations more faithful.

The author's four predictions were recorded before the run (ADR-051). Prediction 4 of ADR-051, that SHAP, occlusion and Integrated Gradients would rank in that order on SEntFiN single test averaged over the four models, was right: main comparisons 1 to 3 give that order. Prediction 2 of ADR-051 was wrong: it predicted that the fine-tuned DistilRoBERTa's normalized comprehensiveness with SHAP would be lower on SEntFiN single test than on PhraseBank sentences of 19 words or fewer, by about 0.05, but main comparison 6 was -0.206 [-0.272, -0.140], so it was higher on SEntFiN. Predictions 1 and 3 name exploratory results. Prediction 1 of ADR-051 predicted about 0.6 for the fine-tuned DistilRoBERTa's normalized comprehensiveness with SHAP on the PhraseBank test split, and it was right: the result was 0.604 [0.535, 0.680]. Prediction 3 of ADR-051 predicted that, with SHAP on SEntFiN single test, the normalized comprehensiveness of DistilRoBERTa fine-tuned on SEntFiN would lie within 0.05 of the fine-tuned DistilRoBERTa's; their difference was +0.025 [-0.007, +0.059], inside 0.05 at its mean, but its interval reaches past 0.05, so the result neither confirms nor refutes it.

Among the exploratory results, every method scored above random word orders for every model and set, and not only on average: the interval of each paired difference from random orders excludes zero. The order of main comparison 2 did not hold for each model on its own: for DistilRoBERTa fine-tuned on SEntFiN, occlusion − Integrated Gradients on SEntFiN single test was -0.065 [-0.103, -0.029] in normalized comprehensiveness.

The limits of Section 9 bear on all of these results. Occlusion and SHAP find a word's weight by deleting words, as the metric does, so their lead over Integrated Gradients may come partly from that match (item 7); prediction 4 rested on that same reason, so its success cannot tell a better method from a better-matched one. Headlines with words deleted are not natural text, so a fall in probability may come from the broken text rather than from the meaning of the words that went (item 8). Integrated Gradients' sum error was large for some models (exploratory, ADR-066): the share of SEntFiN single test headlines above its limit was 49.5% for the fine-tuned DistilRoBERTa and 36.5% for FinBERT, so part of Integrated Gradients' lower score may come from too few steps rather than from the method. Beam bounds above 12 words are unverified, and the beam missed the exact bounds by more than 0.01 on some short headlines, so that check failed (item 9). Exact bounds cover 75.0% of the SEntFiN headlines but 26.7% of the short PhraseBank sentences, yet main comparisons 4 to 6 kept their sign, with intervals that exclude zero, on the headlines with exact bounds only (exploratory). Every result comes from a fixed sample of 200 headlines per set, not from the whole test sets (ADR-061).

The prediction recorded before any run (ADR-048), "about 0.65", named no model or metric. Read as the main result, the fine-tuned DistilRoBERTa's Macro-F1 on SEntFiN single test, the outcome was 0.758 [0.734, 0.781]. That interval lies wholly above the 0.65 predicted in ADR-048, so the outcome was higher than predicted.

---

## Acknowledgements

Code and drafting were assisted by Claude (Anthropic). The author reviewed all of it and is responsible for its content.

---

## References

- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. *arXiv preprint arXiv:1908.10063*.
- Barbieri, F., Camacho-Collados, J., Espinosa-Anke, L., & Neves, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. In *Findings of the Association for Computational Linguistics: EMNLP 2020*, pages 1644–1650. DOI: [10.18653/v1/2020.findings-emnlp.148](https://doi.org/10.18653/v1/2020.findings-emnlp.148).
- Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, Boom-boxes and Blenders: Domain Adaptation for Sentiment Classification. In *Proceedings of the 45th Annual Meeting of the Association of Computational Linguistics*, pages 440–447.
- Chrysostomou, G., & Aletras, N. (2022). An Empirical Study on Explanations in Out-of-Domain Settings. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 6920–6938. DOI: [10.18653/v1/2022.acl-long.477](https://doi.org/10.18653/v1/2022.acl-long.477).
- Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement*, 20(1):37–46. DOI: [10.1177/001316446002000104](https://doi.org/10.1177/001316446002000104).
- Cristescu, M. P., Brândaș, C., Mara, D. A., & Ioana, P. (2025). Fine-Tuning and Explaining FinBERT for Sector-Specific Financial News: A Reproducible Workflow. *Electronics*, 14(23):4680. DOI: [10.3390/electronics14234680](https://doi.org/10.3390/electronics14234680).
- DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., & Wallace, B. C. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pages 4443–4458. DOI: [10.18653/v1/2020.acl-main.408](https://doi.org/10.18653/v1/2020.acl-main.408).
- Edin, J., Motzfeldt, A. G., Christensen, C. L., Ruotsalo, T., Maaløe, L., & Maistro, M. (2025). Normalized AOPC: Fixing Misleading Faithfulness Metrics for Feature Attributions Explainability. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1715–1730. DOI: [10.18653/v1/2025.acl-long.86](https://doi.org/10.18653/v1/2025.acl-long.86).
- Efron, B., & Tibshirani, R. J. (1994). *An Introduction to the Bootstrap*. Chapman & Hall/CRC. DOI: [10.1201/9780429246593](https://doi.org/10.1201/9780429246593).
- Hase, P., Xie, H., & Bansal, M. (2021). The Out-of-Distribution Problem in Explainability and Search Methods for Feature Importance Explanations. In *Advances in Neural Information Processing Systems 34*, pages 3650–3666.
- Hutto, C. J., & Gilbert, E. (2014). VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text. In *Proceedings of the International AAAI Conference on Web and Social Media*, 8(1), pages 216–225. DOI: [10.1609/icwsm.v8i1.14550](https://doi.org/10.1609/icwsm.v8i1.14550).
- Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv preprint arXiv:1907.11692*.
- Loureiro, D., Barbieri, F., Neves, L., Espinosa Anke, L., & Camacho-Collados, J. (2022). TimeLMs: Diachronic Language Models from Twitter. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics: System Demonstrations*, pages 251–260. DOI: [10.18653/v1/2022.acl-demo.25](https://doi.org/10.18653/v1/2022.acl-demo.25).
- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. In *Advances in Neural Information Processing Systems 30*.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4):782–796. DOI: [10.1002/asi.23062](https://doi.org/10.1002/asi.23062).
- Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized Input Sampling for Explanation of Black-box Models. In *Proceedings of the British Machine Vision Conference (BMVC)*.
- Samek, W., Binder, A., Montavon, G., Lapuschkin, S., & Müller, K.-R. (2017). Evaluating the Visualization of What a Deep Neural Network Has Learned. *IEEE Transactions on Neural Networks and Learning Systems*, 28(11):2660–2673. DOI: [10.1109/TNNLS.2016.2599820](https://doi.org/10.1109/TNNLS.2016.2599820).
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*.
- Sinha, A., Kedas, S., Kumar, R., & Malo, P. (2022). SEntFiN 1.0: Entity-aware sentiment analysis for financial news. *Journal of the Association for Information Science and Technology*, 73(9):1314–1335. DOI: [10.1002/asi.24634](https://doi.org/10.1002/asi.24634).
- Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. In *Proceedings of the 34th International Conference on Machine Learning*, pages 3319–3328.
- Zhao, Z., Chrysostomou, G., Bontcheva, K., & Aletras, N. (2022). On the Impact of Temporal Concept Drift on Model Explanations. In *Findings of the Association for Computational Linguistics: EMNLP 2022*, pages 4039–4054. DOI: [10.18653/v1/2022.findings-emnlp.298](https://doi.org/10.18653/v1/2022.findings-emnlp.298).

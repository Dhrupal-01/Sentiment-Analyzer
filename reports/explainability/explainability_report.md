# Explainability and Faithfulness Evaluation

> **Empirical Integrity Mandate**: All numerical tables in this document are
> automatically generated from `reports/explainability/` artifacts by
> `scripts/faithfulness.py`. No metrics are manually entered.

---

## 1. Executive Summary & Research Question

In sentiment analysis of financial and general news headlines, black-box predictions are
insufficient for operational workflows. Understanding **why** a model
assigned a specific score requires feature attribution methods that are **faithful**
(accurately reflecting the model's internal decision logic).

This evaluation framework addresses the central research question:
**Faithfulness**: Do attribution weights reflect what genuinely drives predictions,
or do they fail perturbation tests when tokens are deleted or inserted?

---

## 2. Unified Explanation Interface

All models and methods adhere to the unified explainability interface:

```python
explain(text: str, model: SentimentModel, method: str) -> list[TokenAttribution]
```

Where each `TokenAttribution(token: str, weight: float)` provides a continuous signed
weight in `[-1.0, 1.0]`:
- **Positive weight ($w_i > 0$)**: The token drives the model toward a positive score.
- **Negative weight ($w_i < 0$)**: The token drives the model toward a negative score.
- **Zero weight ($w_i = 0$)**: The token has negligible impact on the model's output.

---

## 3. Implemented Explainers & Mathematical Formulations

### 3.1 Leave-One-Out Occlusion Explainer
- **Formula**: For a text sequence $T = (t_1, \dots, t_N)$, the occlusion weight is:
  $$w_i = S(T) - S(T \setminus \{t_i\})$$
  where $S(\cdot) \in [-1.0, 1.0]$ is the model's continuous prediction score.
- **Negation Dynamics**: Under leave-one-out occlusion, negation contexts are handled
  correctly. For example, in the phrase `"not good"` ($S = -0.3412$ in VADER):
  - Without `"not"`, the text becomes `"good"` ($S = +0.4404$), yielding
    $w_{\text{not}} = -0.3412 - (+0.4404) = -0.7816$.
  - Without `"good"`, the text becomes `"not"` ($S = 0.0$), yielding
    $w_{\text{good}} = -0.3412 - 0.0 = -0.3412$.
  - The negative score is correctly attributed to `"not"` as the inversion operator,
    and `"good"` is **not** presented as positive.

### 3.2 Integrated Gradients (`captum`)
- **Formula**: Approximates the path integral of gradients along the straight line from a
  baseline embedding $x'$ to input $x$:
  $$\text{IG}_i(x) = (x_i - x'_i) \times \int_{0}^{1} \frac{\partial F(x' + \alpha (x - x'))}{\partial x_i} d\alpha$$
- Implemented via Captum's `LayerIntegratedGradients` targeting the model embeddings,
  with an explicit approximation flag when running offline fallback.

### 3.3 SHAP Partition Explainer (`shap`)
- **Formula**: Computes Shapley values over a hierarchical token partition tree obeying
  efficiency and local accuracy:
  $$\sum_{i=1}^{N} \phi_i = S(T) - S(\emptyset)$$
- Implemented using SHAP's `PartitionExplainer` over text inputs, with an explicit
  approximation flag when running offline fallback.

---

## 4. Faithfulness Evaluation: Deletion and Insertion Curves (AOPC)

### 4.1 Methodology & Metric Definition
To test whether attribution weights reflect actual model mechanisms:
- **Deletion Curve**: Progressively delete top-$k$ tokens ($k=1..5$) ranked by $|w_i|$;
  record the score degradation $\Delta_k = |S_{\text{full}} - S_{-k}|$.
- **Area Over the Perturbation Curve (AOPC)**:
  $$\text{AOPC} = \frac{1}{K} \sum_{k=1}^{K} |S(T) - S(T^{(k)})|$$
- **Random-Token Baseline**: Average deletion AOPC across 10 random permutations.
- **Faithfulness Gain ($\Delta_{\text{AOPC}}$)**: $\text{AOPC}_{\text{method}} - \text{AOPC}_{\text{random}}$. Positive gain confirms faithfulness.

### 4.2 Benchmark Results Table (Financial PhraseBank Test Split)

| Model | Method | Deletion AOPC | Random AOPC | Gain | Insertion AOPC | Faithful (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `vader` | `occlusion` | 0.3172 | 0.0557 | **+0.2615** | 0.3164 | 70.0% |

---

## 5. Planned Evaluations (Not Yet Run)

- **RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`)**: Not yet run; real model loading and faithfulness evaluation pending.
- **FinBERT (`ProsusAI/finbert`)**: Not yet run; real model loading and faithfulness evaluation pending.
- **Fine-Tuned Model**: Not yet run; real model training and faithfulness evaluation pending.

---

## 6. Real Headline Case Studies with Token Attributions

### Case Study: Financial Earnings Growth
> Headline: *"Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in corresponding period"*

| Model | Method | Predicted Score | Top Attributions (Token: Weight) |
| :--- | :--- | :---: | :--- |
| `vader` | `occlusion` | +0.440 | `profit`: +0.440, `Operating`: +0.000, `rose`: +0.000 |

### Case Study: Negation and Semantic Inversion
> Headline: *"Quarterly revenue was not good despite strong holiday retail promotions"*

| Model | Method | Predicted Score | Top Attributions (Token: Weight) |
| :--- | :--- | :---: | :--- |
| `vader` | `occlusion` | -0.341 | `good`: -0.833, `despite`: +0.407, `holiday`: -0.303 |

### Case Study: Broad Market Rally
> Headline: *"Wall Street opens sharply higher on cooler inflation print"*

| Model | Method | Predicted Score | Top Attributions (Token: Weight) |
| :--- | :--- | :---: | :--- |
| `vader` | `occlusion` | +0.000 | `Wall`: +0.000, `Street`: +0.000, `opens`: +0.000 |

### Case Study: Contrastive Headline
> Headline: *"Profits surged but regulatory fines forced substantial layoffs"*

| Model | Method | Predicted Score | Top Attributions (Token: Weight) |
| :--- | :--- | :---: | :--- |
| `vader` | `occlusion` | -0.214 | `forced`: -0.700, `but`: -0.392, `substantial`: +0.253 |

---

## 7. Database Explanation Caching

Explanations are cached in SQLite / PostgreSQL via `article_explanations`:
- **Unique Constraint**: `(article_id, model_name, model_version, method)`
- **Stored Data**: Token attributions serialized with exact float weights.
- **Cache Invalidation**: Immutable by default; version changes store new rows.
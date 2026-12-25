# Explainability and Faithfulness Evaluation

> Every result in this document is in a generated section, written by
> `scripts/check_claims.py --update` from `reports/explainability/faithfulness_results.json`,
> which `scripts/faithfulness.py` produced. None is typed in; the numbers outside those
> sections are settings of the evaluation.

## 1. The Question

An explanation gives each word of a headline a weight: how much that word pushed the model
towards its answer. An explanation is **faithful** if those weights describe what the model
really does. This evaluation asks which explanation method can be trusted, and whether that
still holds on Indian financial headlines.

## 2. The Explanation Interface

```python
explain_detailed(text: str, model: SentimentModel, method: str = "occlusion", ...,
                 target: str = "score") -> Explanation
explain(text: str, model: SentimentModel, method: str = "occlusion", ...) -> list[TokenAttribution]
```

Both live in `news_sentiment.explain.service`. In `Explanation.attributions`, each word gets one
`TokenAttribution(token, weight)`; `explain` returns that list alone, for `target="score"`.
What the weight explains depends on the target (ADR-053):

- **`target="score"`** (the API): the model's signed score, positive minus negative. A
  positive weight pushes the headline towards positive.
- **`target="predicted"`** (this evaluation, and the static site): the probability of the label the model predicts
  for the whole headline. The label stays fixed while words are deleted, and a positive weight
  means the word supports that label. The weights are not rounded.

## 3. The Explainers

### 3.1 Leave-one-out occlusion

Each word's weight is what the explained value loses when that word alone is deleted:
$$w_i = f(T) - f(T \setminus \{t_i\})$$
where $f$ is the score or the predicted label's probability, and $T \setminus \{t_i\}$ is the
headline without word $i$.

### 3.2 Integrated Gradients (`captum`)

- **Formula**: the path integral of gradients along the straight line from a baseline
  embedding $x'$ to the input $x$:
  $$\text{IG}_i(x) = (x_i - x'_i) \times \int_{0}^{1} \frac{\partial F(x' + \alpha (x - x'))}{\partial x_i} d\alpha$$
- Implemented with Captum's `LayerIntegratedGradients` on the word embeddings
  (`get_input_embeddings()`), with a `<pad>` baseline that keeps special tokens
  unchanged. Tokenizer pieces are mapped onto words by character offsets. Under
  `target="predicted"`, $F$ is the predicted label's probability.
- **An approximation**: Captum computes the integral as a sum over 50 steps, so the
  attributions approximate it. The evaluation records the error of that sum per headline and
  model, against the two ends of the path: F(headline) and F at the baseline's word
  embeddings at the headline's own positions. It does not use Captum's convergence delta,
  which on RoBERTa scores the baseline at other positions (ADR-066).
- Without Captum, a fast tokenizer or a Hugging Face model, the explainer falls back
  to leave-one-out occlusion and labels the result `is_approximation: true`. The
  evaluation never scores such a fallback as Integrated Gradients: the model is recorded as
  not run instead (ADR-058).

### 3.3 SHAP (`shap`)

- **Formula**: Shapley values with one player per word, so that
  $$\sum_{i=1}^{N} \phi_i = f(T) - f(\emptyset)$$
- Implemented with `shap.explainers.Permutation` over a binary word mask (all-zero
  background, fixed seed); the sum above holds exactly. Under `target="predicted"` the empty
  headline is scored by the model, like any other text. Without shap, the explainer falls back
  to leave-one-out occlusion and labels the result `is_approximation: true`.
- **An approximation**: the values are estimated from sampled permutations, each run forwards
  and backwards, within a budget of max(500, 2N + 1) model calls per headline. They are
  estimates, made from fewer permutations the longer the headline, and only their sum is
  exact.

## 4. Faithfulness by Normalized AOPC

### 4.1 In plain language

Take a headline and the weights a method gives its words. Delete the words one at a time,
the one with the highest weight first, until none is left, and after each deletion ask the
model again how likely its predicted label is. If the weights are right, that probability
falls fast, because the words that mattered go first. The mean fall over all the steps is
the **AOPC**, the area over the perturbation curve. Deleting the most important words first
measures **comprehensiveness**, where higher is better. Deleting the least important first
measures **sufficiency**: if the method is right, the words that matter stay longest, so the
probability holds up and lower is better.

A raw AOPC cannot be compared from one headline or model to another. A confident model on a
short headline loses a lot whatever order the words go in, and a hesitant one loses little.
So each AOPC is set against the worst and the best orders possible for that headline and that
model (Edin et al., 2025):
$$\text{normalized} = \frac{\text{AOPC} - \text{worst}}{\text{best} - \text{worst}}$$
A normalized score of 0 means the method's order is as bad as any order of those words, and 1
means no order does better. The same bounds normalize both comprehensiveness and
sufficiency.

In symbols, for a headline $x$ of $N$ words and an order that deletes the set $S_k$ after $k$
steps:
$$\text{AOPC} = \frac{1}{N} \sum_{k=1}^{N} \big[f(x) - f(x \setminus S_k)\big]$$
The difference is signed: a deletion that raises the probability counts against the method.

### 4.2 A worked example

<!-- BEGIN:generated:explainability_worked_example -->
Fine-tuned DistilRoBERTa predicts **positive** for the SEntFiN single test headline (id 72) "Sugar closes steady on sporadic buying", with probability 0.995.

Occlusion gives each word a weight: Sugar -0.000, closes +0.000, steady +0.740, on +0.000, sporadic -0.000, buying +0.002. Comprehensiveness deletes the words from the highest weight down:

| Step | Word deleted | Headline left | Probability | Drop |
| :---: | :--- | :--- | :---: | :---: |
| 1 | steady | Sugar closes on sporadic buying | 0.256 | 0.740 |
| 2 | buying | Sugar closes on sporadic | 0.001 | 0.994 |
| 3 | on | Sugar closes sporadic | 0.001 | 0.994 |
| 4 | closes | Sugar sporadic | 0.001 | 0.995 |
| 5 | sporadic | Sugar | 0.000 | 0.995 |
| 6 | Sugar | (nothing) | 0.001 | 0.994 |

The AOPC is the mean drop: 0.952. The exact search over every order finds the worst, which deletes sporadic, then closes, then on, then buying, then Sugar, then steady and scores 0.422, and the best, which deletes steady, then buying, then closes, then sporadic, then on, then Sugar and scores 0.952. So the normalized comprehensiveness is (0.952 − 0.422) / (0.952 − 0.422) = 1.000.
<!-- END:generated:explainability_worked_example -->

### 4.3 Finding the worst and best orders

A headline of $N$ words has $N!$ deletion orders, too many to try. But an AOPC depends only
on which words are gone after each step, so the bounds can be searched over sets of words.

- **Exact bounds up to 12 words**: On headlines of 12 words or fewer, an exact search over
  all sets of words finds both bounds, and those bounds normalize the scores (ADR-063).
- **A beam above 12 words**: On longer headlines, a beam search of width 10 builds the order
  one deletion at a time and keeps the 10 best partial orders at each step, once for the
  worst order and once for the best (Edin et al., 2025). Its bounds are unverified.
- **The check**: On headlines of 10 words or fewer the beam runs as well. The results report
  how far it fell from the exact bounds there, and call the check failed if it missed by more
  than a hundredth. The width was chosen on validation headlines by a rule fixed before that
  check (ADR-063), and the notebook writes that check to
  `reports/explainability/beam_check_val.json`.
- **Orders already scored**: If a method's order or a random order scores outside the
  bounds, the bound moves out to it, so every score lies between 0 and 1 without clipping.
  The results count how often that moved a beam bound.
- **Equal bounds**: If every order scores the same, as when a headline has one word, no
  score is defined, and the headline is left out for that model. The results count these
  headlines.
- **Choosing the beam**: The beam's width was chosen on validation headlines, never on the
  test sets (ADR-063).

### 4.4 The random baseline

Each headline also gets 10 random word orders, each with its own seed, scored the same way.
They show what a method with no information would score.

### 4.5 Models, methods and sets

- **Models**: `roberta`, `finbert`, `fine_tuned` and `fine_tuned_sentfin`.
- **Methods**: occlusion, Integrated Gradients and SHAP, each explaining the predicted label.
- **Sets**: The Financial PhraseBank test split, its sentences no longer than the longest
  SEntFiN single test headline (words counted by spaces), and SEntFiN single test.
- **Sample**: If a T4 would need more than 3 hours for every headline, a fixed sample of 200
  per set is used, keeping every short PhraseBank sentence (ADR-057, ADR-061).
- **Main comparisons**: The six fixed before any run are in ADR-052; everything else is
  exploratory. The owner's predictions are in ADR-051.

### 4.6 Limits

- **Deletion favours methods that delete**: Occlusion and SHAP find a word's weight by
  deleting it, alone or with others, and this test also deletes words. They are scored on the
  kind of change they were built from, while Integrated Gradients works from gradients, which
  deletion never tests. A higher score for occlusion or SHAP may come partly from this match.
- **Headlines with words deleted are not natural text**: After a few deletions the model reads
  word strings unlike anything it was trained on. A fall in probability may come from the
  broken text rather than from the meaning of the words that went.
- **Beam bounds above 12 words are unverified**: A beam bound is reached by a real order, so
  it lies inside the true range and can only make that range too narrow. That stretches the
  normalized scores of the headline, but keeps the sign of a difference between two methods
  on it, since both are divided by the same range. A mean over headlines can still move,
  because a headline whose range is too narrow counts for more in it.

## 5. Results

<!-- BEGIN:generated:explainability_results -->
### Normalized comprehensiveness (Table 3)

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

### The main comparisons (ADR-052)

| Main comparison (ADR-052) | Model | Difference [95% CI] | CI excludes zero |
| :--- | :--- | :---: | :---: |
| 1. SHAP − Integrated Gradients, SEntFiN single test | Averaged over the four models | +0.155 [+0.137, +0.174] | yes |
| 2. Occlusion − Integrated Gradients, SEntFiN single test | Averaged over the four models | +0.036 [+0.013, +0.058] | yes |
| 3. Occlusion − SHAP, SEntFiN single test | Averaged over the four models | -0.119 [-0.139, -0.101] | yes |
| 4. Occlusion: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.214 [-0.292, -0.140] | yes |
| 5. Integrated Gradients: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.154 [-0.238, -0.071] | yes |
| 6. SHAP: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.206 [-0.272, -0.140] | yes |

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

### Normalized sufficiency (exploratory)

| Model | Method | PhraseBank test | PhraseBank, 19 words or fewer | SEntFiN single test |
| :--- | :--- | :---: | :---: | :---: |
| Twitter-RoBERTa | Occlusion | 0.130 [0.118, 0.143] | 0.156 [0.140, 0.172] | 0.192 [0.176, 0.210] |
| Twitter-RoBERTa | Integrated Gradients | 0.183 [0.168, 0.199] | 0.236 [0.211, 0.261] | 0.261 [0.240, 0.284] |
| Twitter-RoBERTa | SHAP | 0.088 [0.081, 0.097] | 0.101 [0.089, 0.114] | 0.117 [0.106, 0.129] |
| Twitter-RoBERTa | Random orders | 0.289 [0.272, 0.308] | 0.340 [0.316, 0.366] | 0.421 [0.401, 0.440] |
| Fine-tuned DistilRoBERTa | Occlusion | 0.076 [0.053, 0.106] | 0.091 [0.068, 0.117] | 0.119 [0.098, 0.141] |
| Fine-tuned DistilRoBERTa | Integrated Gradients | 0.065 [0.046, 0.090] | 0.092 [0.072, 0.117] | 0.119 [0.097, 0.142] |
| Fine-tuned DistilRoBERTa | SHAP | 0.032 [0.024, 0.041] | 0.047 [0.037, 0.057] | 0.038 [0.029, 0.047] |
| Fine-tuned DistilRoBERTa | Random orders | 0.264 [0.228, 0.305] | 0.289 [0.254, 0.328] | 0.382 [0.349, 0.414] |
| FinBERT | Occlusion | 0.094 [0.076, 0.115] | 0.106 [0.090, 0.122] | 0.121 [0.103, 0.140] |
| FinBERT | Integrated Gradients | 0.095 [0.081, 0.110] | 0.126 [0.105, 0.149] | 0.204 [0.175, 0.231] |
| FinBERT | SHAP | 0.061 [0.054, 0.068] | 0.085 [0.071, 0.100] | 0.093 [0.082, 0.104] |
| FinBERT | Random orders | 0.257 [0.227, 0.288] | 0.262 [0.234, 0.293] | 0.406 [0.380, 0.430] |
| DistilRoBERTa fine-tuned on SEntFiN | Occlusion | 0.025 [0.014, 0.044] | 0.027 [0.020, 0.036] | 0.083 [0.061, 0.108] |
| DistilRoBERTa fine-tuned on SEntFiN | Integrated Gradients | 0.023 [0.016, 0.034] | 0.028 [0.021, 0.035] | 0.064 [0.048, 0.082] |
| DistilRoBERTa fine-tuned on SEntFiN | SHAP | 0.012 [0.010, 0.014] | 0.015 [0.012, 0.019] | 0.026 [0.018, 0.035] |
| DistilRoBERTa fine-tuned on SEntFiN | Random orders | 0.235 [0.200, 0.271] | 0.223 [0.191, 0.257] | 0.363 [0.338, 0.387] |
| Averaged over the four models | Occlusion | 0.081 [0.072, 0.095] | 0.095 [0.087, 0.103] | 0.129 [0.118, 0.139] |
| Averaged over the four models | Integrated Gradients | 0.091 [0.084, 0.100] | 0.120 [0.109, 0.132] | 0.162 [0.150, 0.173] |
| Averaged over the four models | SHAP | 0.048 [0.045, 0.052] | 0.062 [0.056, 0.068] | 0.068 [0.063, 0.073] |
| Averaged over the four models | Random orders | 0.261 [0.237, 0.289] | 0.279 [0.256, 0.304] | 0.393 [0.373, 0.413] |

*Sufficiency: Normalized sufficiency by deletion of words (0 is the best order for keeping the prediction, 1 the worst; lower is better), the mean over headlines with a 95% CI from 1,000 bootstrap resamples of headlines. Each explainer explains the probability of the label predicted for the whole headline. Headlines: PhraseBank test: 200; PhraseBank, 19 words or fewer: 146; SEntFiN single test: 200, from a fixed sample of 200 headlines per set (seed 42). The PhraseBank test column weights the short and the long sentences by their share of the whole split (ADR-057). Bounds: exact on headlines of 12 words or fewer; above that, those of a beam search of width 10, moved out to every order scored for the headline, and unverified (ADR-063). Integrated Gradients is an approximation: its integral along the path is a sum over a fixed number of steps. SHAP is an approximation: its Shapley values are estimated from sampled permutations.*

### Differences between methods (exploratory unless bold)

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

*Paired by headline, 10,000 resamples. Bold: a main comparison of ADR-052.*

### Checks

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
<!-- END:generated:explainability_results -->

## 6. Caching Explanations in the Database

The API caches its explanations in SQLite or PostgreSQL, in `article_explanations`:
- **Unique constraint**: `(article_id, model_name, model_version, method)`
- **Stored data**: Token attributions serialized with exact float weights.
- **Invalidation**: Immutable by default; a new model version stores new rows.

Only `target="score"` explanations are cached; the evaluation's are never stored.

## References

Edin, J., Motzfeldt, A. G., Christensen, C. L., Ruotsalo, T., Maaløe, L., and Maistro, M.
(2025). Normalized AOPC: Fixing Misleading Faithfulness Metrics for Feature Attribution
Explainability. ACL 2025 (main conference). arXiv:2408.08137.

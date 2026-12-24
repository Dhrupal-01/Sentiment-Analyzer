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

- **`target="score"`** (the website): the model's signed score, positive minus negative. A
  positive weight pushes the headline towards positive.
- **`target="predicted"`** (this evaluation): the probability of the label the model predicts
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
*Pending: the faithfulness evaluation fixed in ADR-052 has not been run yet; `reports/explainability/faithfulness_results.json` holds no normalized AOPC results.*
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
*Pending: the faithfulness evaluation fixed in ADR-052 has not been run yet; `reports/explainability/faithfulness_results.json` holds no normalized AOPC results.*
<!-- END:generated:explainability_results -->

## 6. Caching Explanations in the Database

The website caches its explanations in SQLite or PostgreSQL, in `article_explanations`:
- **Unique constraint**: `(article_id, model_name, model_version, method)`
- **Stored data**: Token attributions serialized with exact float weights.
- **Invalidation**: Immutable by default; a new model version stores new rows.

Only `target="score"` explanations are cached; the evaluation's are never stored.

## References

Edin, J., Motzfeldt, A. G., Christensen, C. L., Ruotsalo, T., Maaløe, L., and Maistro, M.
(2025). Normalized AOPC: Fixing Misleading Faithfulness Metrics for Feature Attribution
Explainability. ACL 2025 (main conference). arXiv:2408.08137.

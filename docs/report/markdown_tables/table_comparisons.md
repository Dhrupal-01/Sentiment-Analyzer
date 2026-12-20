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
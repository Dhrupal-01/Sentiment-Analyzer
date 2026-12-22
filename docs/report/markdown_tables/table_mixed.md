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
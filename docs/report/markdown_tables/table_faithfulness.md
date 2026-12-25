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

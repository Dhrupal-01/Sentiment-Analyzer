| Model | Training | Financial PhraseBank test (N=342) | SEntFiN single test (N=1190) | Drop, PhraseBank − SEntFiN [95% CI] |
| :--- | :--- | :---: | :---: | :---: |
| Majority baseline | Constant baseline (always neutral) | 0.254 [0.239, 0.266] | 0.170 [0.158, 0.180] | +0.084 [+0.068, +0.100] |
| TF-IDF + logistic regression | Trained on PhraseBank train | 0.826 [0.766, 0.875] | 0.420 [0.391, 0.450] | +0.406 [+0.341, +0.463] |
| VADER | Zero-shot (general-purpose lexicon) | 0.507 [0.446, 0.569] | 0.518 [0.489, 0.545] | -0.011 [-0.078, +0.056] |
| Twitter-RoBERTa | Zero-shot (trained on tweets) | 0.587 [0.510, 0.655] | 0.609 [0.581, 0.637] | -0.021 [-0.098, +0.049] |
| Fine-tuned DistilRoBERTa | Trained on PhraseBank train | 0.959 [0.929, 0.984] | 0.758 [0.734, 0.781] | +0.201 [+0.163, +0.236] (main) |
| FinBERT | Trained on PhraseBank | 0.960 [0.933, 0.983] (contaminated) | 0.746 [0.719, 0.769] | not reported |
| TF-IDF + logistic regression (SEntFiN) | Trained on SEntFiN single train | — | 0.805 [0.782, 0.827] | — |
| DistilRoBERTa fine-tuned on SEntFiN | Trained on SEntFiN single train | — | not run | — |

*Macro-F1 with its 95% CI from 1,000 bootstrap resamples (seed 42). The drop is the PhraseBank score minus the SEntFiN score; its 95% CI comes from 10,000 resamples that draw each test set on its own (seed 42), because the two sets hold different sentences (ADR-049).*

*The drop of Fine-tuned DistilRoBERTa is the main result, fixed in ADR-049 before any SEntFiN run; the other drops are exploratory.*

*FinBERT was trained on the Financial PhraseBank, so its PhraseBank score is contaminated and its drop is not reported. Its model card names no SEntFiN data, so on SEntFiN it is compared like the other models (ADR-049).*

*Models trained on SEntFiN are scored on SEntFiN only, so they have no PhraseBank score and no drop.*

*The majority baseline always predicts neutral; the most common label in SEntFiN single train is positive.*

*Models marked not run were not evaluated in this run: `fine_tuned_sentfin` (Could not load: Fine-tuned model checkpoint not found or missing weights in 'models/fine_tuned_sentfin/best'. Expected model.safetensors or pytorch_model.bin. Train the model using 'python scripts/train.py --config configs/train_sentfin.yaml' or set FINE_TUNED_SENTFIN_MODEL_PATH.).*
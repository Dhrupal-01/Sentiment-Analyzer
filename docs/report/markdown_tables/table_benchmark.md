| Model | FPB Accuracy | FPB Macro-F1 (95% CI) | News Accuracy | News Macro-F1 (95% CI) | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Majority baseline | 61.4% | 0.254 [0.239, 0.266] | --- | --- | Constant baseline (always neutral) |
| TF-IDF + logistic regression | 88.6% | 0.826 [0.766, 0.875] | --- | --- | Trained on PhraseBank train |
| VADER | 59.1% | 0.507 [0.446, 0.569] | --- | --- | Zero-shot (general-purpose lexicon) |
| Twitter-RoBERTa | 72.2% | 0.587 [0.510, 0.655] | --- | --- | Zero-shot (trained on tweets) |
| Fine-tuned DistilRoBERTa | 97.4% | 0.959 [0.929, 0.984] | --- | --- | Trained on PhraseBank train |

**Contaminated: trained on Financial PhraseBank, so shown apart and left out of every comparison.**

| Model | FPB Accuracy | FPB Macro-F1 (95% CI) | News Accuracy | News Macro-F1 (95% CI) | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| FinBERT | 97.4% | 0.960 [0.933, 0.983] | --- | --- | **Contaminated*** |
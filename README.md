# News Sentiment Analyzer

[![CI Pipeline](https://github.com/Dhrupal-01/Sentiment-Analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhrupal-01/Sentiment-Analyzer/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![React 19](https://img.shields.io/badge/react-19.0-61dafb.svg)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

On SEntFiN's Indian financial headlines, DistilRoBERTa fine-tuned on the Financial PhraseBank did not hold up: its Macro-F1 fell from 0.959 [0.929, 0.984] to 0.758 [0.734, 0.781], a drop that mixes new headlines with different labelling rules, while DistilRoBERTa fine-tuned on SEntFiN reached 0.897 [0.879, 0.915]. The PhraseBank model's explanations did hold up on one measure, normalized comprehensiveness by deletion, on which SHAP was the most faithful method averaged over four models, though that test may favour methods that, like SHAP, work by deleting words.

> **Project Overview**: An end-to-end sentiment intelligence platform evaluating rule-based lexicons (VADER), pretrained encoders (RoBERTa, FinBERT), and fine-tuned models, featuring explainability methods, a FastAPI backend service and ingestion pipelines that run locally, and a static demo site on GitHub Pages.

---

## Research & Technical Report

- 📝 **Technical Report**: [docs/report/REPORT.md](docs/report/REPORT.md) (LaTeX source in [docs/report/main.tex](docs/report/main.tex); the PDF is not committed; `make report` builds it)
- 📚 **BibTeX Citations**: [docs/report/references.bib](docs/report/references.bib)
- ⚡ **Build Command**: `python scripts/report_figures.py` *(generates tables and figures from reports/)*

---

## Live Demo & Preview

- **Public demo**: [dhrupal-01.github.io/Sentiment-Analyzer](https://dhrupal-01.github.io/Sentiment-Analyzer/), a static site on GitHub Pages that needs no server (ADR-068, ADR-074).
  - **Results**: Result tables 1, 2 and 3 with their intervals, and the study's limits.
  - **Explore**: Every SEntFiN single test headline and Financial PhraseBank test sentence, with each model's label, and the explanations of the faithfulness sample as highlighted words.
  - **Try a headline**: Runs DistilRoBERTa fine-tuned on SEntFiN, quantized to int8 ONNX, in the visitor's browser, from the public Hugging Face repository [Dhrupal-02/distilroberta-sentfin-onnx](https://huggingface.co/Dhrupal-02/distilroberta-sentfin-onnx). It downloads only when asked, and sends nothing anywhere.
  - Every number on the site comes from `frontend/public/data/site-data.json`, which `scripts/build_site_data.py` writes from `reports/` and `data/` (ADR-072). [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) explains how it is published.
- **The backend runs locally**: The API, the database, the collectors and the `newsent` command keep their code and tests (Quickstart below). Nothing deploys them, the site does not read them, and nothing collects news on a schedule (ADR-068).
- **Interactive OpenAPI Docs**: [http://localhost:8000/docs](http://localhost:8000/docs) *(via Docker Compose)* or `http://127.0.0.1:8000/docs` *(`make run-api`)*

*(Screenshot and screencast GIF placeholder: `docs/assets/dashboard_demo.gif`)*

---

## System Architecture

```mermaid
flowchart TD
    subgraph INGESTION["1. News Ingestion Pipeline"]
        G[GDELT DOC 2.0 API] --> S[Ingestion Service]
        R[RSS Wire Feeds] --> S
        N[NewsAPI Free Tier] --> S
        S --> DEDUP[Deduplication & Canonicalization]
    end

    subgraph STORAGE["2. Persistence Layer"]
        DEDUP --> DB[(SQLite / PostgreSQL)]
        DB --> ART[Articles Table]
        DB --> TOP[Topics Table]
        DB --> PRED[Predictions Table]
        DB --> EXP[Article Explanations Cache]
    end

    subgraph MODELS["3. Multi-Model Inference & Explainability"]
        V[VADER Lexicon]
        ROB[RoBERTa Twitter Sentiment]
        FIN[FinBERT Financial Model]
        FT[Fine-Tuned DistilRoBERTa]
        OCC[Leave-One-Out Occlusion]
        IG[Integrated Gradients - Captum]
        SHAP_E[SHAP Permutation Explainer]
    end

    subgraph API["4. FastAPI Backend (/api/v1)"]
        ART & PRED & EXP --> SRV[Service Layer]
        MODELS --> SRV
        SRV --> ENDP["/analyze | /explain | /topics | /models | /jobs"]
    end

    subgraph SITE["5. Static Site on GitHub Pages (Vite + React + TypeScript)"]
        REP[reports/ and data/] --> BUILD[scripts/build_site_data.py]
        BUILD --> JSON[site-data.json]
        JSON --> UI1[Results]
        JSON --> UI2[Explore]
        HF[ONNX model on Hugging Face] --> UI3[Try a headline, in the browser]
    end
```

---

## Quickstart

### 1. One-Click Stack via Docker Compose
Run the backend locally (FastAPI with a persistent SQLite volume). The site does not use it:

```bash
# Clone the repository
git clone https://github.com/Dhrupal-01/Sentiment-Analyzer.git
cd Sentiment-Analyzer

# Build and start the backend
docker compose up -d

# Inspect interactive API documentation
open http://localhost:8000/docs
```

### 2. Local Development Setup

#### Backend (Python 3.11+):
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies in editable mode
make install

# Run database migrations and seed baseline topics
# Queries are terms separated by OR; a multi-word term is matched as a phrase
newsent topics add "markets" --query "stocks OR economy OR inflation"
newsent topics add "technology" --query "AI OR semiconductors OR software"

# Run tests and start backend server
make test
make run-api  # Runs at http://127.0.0.1:8000
```

#### Static Site (Node 22):
```bash
cd frontend
npm install
npm test
npm run dev  # Runs at http://localhost:5173/Sentiment-Analyzer/
npm run build && npm run check:site  # Checks the built site at 380 and 1280 px with no API
```

### 3. Command Line Interface (`newsent`)
```bash
# Ingest fresh headlines for all active topics
newsent collect --source gdelt --limit 50

# Score unprocessed headlines using a specific model
newsent analyze --model vader
newsent analyze --model roberta

# Explain a headline prediction in the terminal with token attribution
newsent explain "Tech stocks rally as market confidence improves" --model vader --method occlusion

# Compare model predictions and agreement metrics across a topic
newsent compare --topic markets

# Launch interactive CLI labeling tool for annotating datasets
newsent label

# Compute Cohen's kappa and agreement across annotators
newsent label-agreement --annotator1 annotator_1 --annotator2 annotator_2
```

---

## Empirical Benchmark Findings

Every metric reported in this project is reproducible via `make eval` and `scripts/faithfulness.py` with zero manual entry.

<!-- BEGIN:generated:results -->
### Benchmark Results (Financial PhraseBank Test Split)

| Model | Training | Accuracy | Macro-F1 (95% CI) | Macro-F1, 3 seeds (μ ± σ) | Macro-F1 without near-duplicates (N=339) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Majority baseline** | Constant baseline (always neutral) | 61.4% | 0.254 [0.239, 0.266] | — | 0.254 [0.239, 0.267] |
| **TF-IDF + logistic regression** | Trained on PhraseBank train | 88.6% | 0.826 [0.766, 0.875] | — | 0.822 [0.767, 0.871] |
| **VADER** | Zero-shot (general-purpose lexicon) | 59.1% | 0.507 [0.446, 0.569] | — | 0.509 [0.445, 0.568] |
| **Twitter-RoBERTa** | Zero-shot (trained on tweets) | 72.2% | 0.587 [0.510, 0.655] | — | 0.592 [0.520, 0.655] |
| **Fine-tuned DistilRoBERTa** | Trained on PhraseBank train | 97.4% | 0.959 [0.929, 0.984] | 0.961 ± 0.012 | 0.958 [0.925, 0.984] |

**Contaminated: trained on Financial PhraseBank, so shown apart and left out of every comparison.**

| Model | Training | Accuracy | Macro-F1 (95% CI) | Macro-F1, 3 seeds (μ ± σ) | Macro-F1 without near-duplicates (N=339) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FinBERT** | Contaminated | 97.4% | 0.960 [0.933, 0.983] | — | 0.960 [0.930, 0.983] |

*Fine-tuned DistilRoBERTa is seed 42 of seeds 42, 43, 44, chosen on validation Macro-F1; the test split played no part in the choice. Its seeds column is the mean ± standard deviation of the test Macro-F1 of all 3 seeds.*

*The near-duplicates column leaves out the 3 test sentences that `splits.json` lists as near-duplicates of train sentences (ADR-040).*

### Comparisons (Financial PhraseBank Test Split)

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

### Result Table 1: Financial PhraseBank and SEntFiN Single Test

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

### Comparisons (SEntFiN Single Test)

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

### Result Table 2: Headlines Whose Companies Have Different Labels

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

### Explanation Faithfulness: The Six Main Comparisons (ADR-052)

| Main comparison (ADR-052) | Model | Difference [95% CI] | CI excludes zero |
| :--- | :--- | :---: | :---: |
| 1. SHAP − Integrated Gradients, SEntFiN single test | Averaged over the four models | +0.155 [+0.137, +0.174] | yes |
| 2. Occlusion − Integrated Gradients, SEntFiN single test | Averaged over the four models | +0.036 [+0.013, +0.058] | yes |
| 3. Occlusion − SHAP, SEntFiN single test | Averaged over the four models | -0.119 [-0.139, -0.101] | yes |
| 4. Occlusion: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.214 [-0.292, -0.140] | yes |
| 5. Integrated Gradients: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.154 [-0.238, -0.071] | yes |
| 6. SHAP: PhraseBank, 19 words or fewer − SEntFiN single test | Fine-tuned DistilRoBERTa | -0.206 [-0.272, -0.140] | yes |

Normalized comprehensiveness by deletion of words (Edin et al.); the full Result Table 3 is in [docs/report/REPORT.md](docs/report/REPORT.md#7-explainability-and-faithfulness).

### Not Run

Evaluation (`reports/eval/benchmark_results.json`):
- `in_domain_benchmark`: not requested in this run (no --in-domain-path given)

Faithfulness (`reports/explainability/faithfulness_results.json`):
- `majority`: not requested in this run
- `tfidf_logreg`: not requested in this run
- `tfidf_logreg_sentfin`: not requested in this run
- `vader`: not requested in this run
<!-- END:generated:results -->

---

## Limitations

1. **Headline Brevity & Context Loss**: Headlines average 11.2 words across our synthetic development set and frequently omit surrounding contextual qualifiers. Subtleties, background facts, and author intent present in the full article text cannot always be resolved from the title alone.
2. **Lexicon Domain Blind Spots**: VADER misclassifies industry-specific domain terminology (*"yields climb"*, *"rate hike"*, *"antitrust sanctions"*) because financial idioms are absent from general social media lexicons.
3. **CPU Inference Latency**: Computing game-theoretic Shapley coalitions (SHAP) or 50-step path integrals (Integrated Gradients) on CPU introduces a 50–200 ms latency per headline. Live production serving uses database and LRU in-memory attribution caching to achieve sub-millisecond response times.
4. **Benchmark Contamination**: Models trained directly on Financial PhraseBank (such as FinBERT) exhibit inflated benchmark scores; our test harness explicitly flags contaminated architectures.

---

## References & Citations

1. **VADER**: Hutto, C. J., & Gilbert, E. (2014). *VADER: A parsimonious rule-based model for sentiment analysis of social media text*. Proceedings of the International AAAI Conference on Web and Social Media, 8(1), 216–225.
2. **Financial PhraseBank**: Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. Journal of the Association for Information Science and Technology, 65(4), 782–796.
3. **Twitter RoBERTa**: Loureiro, D., Barbieri, F., Neves, L., Espinosa Anke, L., & Camacho-Collados, J. (2022). *TimeLMs: Diachronic Language Models from Twitter*. ACL 2022. Model: `cardiffnlp/twitter-roberta-base-sentiment-latest`.
4. **FinBERT**: Araci, D. (2019). *FinBERT: Financial sentiment analysis with pre-trained language models*. arXiv:1908.10063. Model: `ProsusAI/finbert`.
5. **Integrated Gradients**: Sundararajan, M., Taly, A., & Yan, Q. (2017). *Axiomatic attribution for deep networks*. International Conference on Machine Learning (ICML), PMLR, 3319–3328.
6. **SHAP**: Lundberg, S. M., & Lee, S. I. (2017). *A unified approach to interpreting model predictions*. Advances in Neural Information Processing Systems (NeurIPS), 30.
7. **Datasheets for Datasets**: Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). *Datasheets for datasets*. Communications of the ACM, 64(12), 86–92.

---

## License

This repository is licensed under the [MIT License](LICENSE).  
The Financial PhraseBank subset is used under the [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) research license.

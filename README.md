# News Sentiment Analyzer

[![CI Pipeline](https://github.com/Dhrupal-01/Sentiment-Analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Dhrupal-01/Sentiment-Analyzer/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![React 19](https://img.shields.io/badge/react-19.0-61dafb.svg)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Project Overview**: An end-to-end sentiment intelligence platform evaluating rule-based lexicons (VADER), pretrained encoders (RoBERTa, FinBERT), and fine-tuned models, featuring explainability methods, a FastAPI backend service, automated ingestion pipelines, and an interactive React dashboard.

---

## Research & Technical Report

- 📝 **Technical Report**: [docs/report/REPORT.md](docs/report/REPORT.md) (LaTeX source in [docs/report/main.tex](docs/report/main.tex); PDF compilation pending real experimental results)
- 📚 **BibTeX Citations**: [docs/report/references.bib](docs/report/references.bib)
- ⚡ **Build Command**: `python scripts/report_figures.py` *(generates tables and figures from reports/)*

---

## Live Demo & Preview

- **Local Interactive Dashboard**: [http://localhost:3000](http://localhost:3000) *(via Docker Compose)* or `http://localhost:5173` *(Vite dev)*
- **Interactive OpenAPI Docs**: [http://localhost:8000/docs](http://localhost:8000/docs) *(via Docker Compose)* or `http://127.0.0.1:8001/docs` *(Local API)*
- *Production cloud hosting configured for Vercel (frontend) and Hugging Face Spaces / Render (containerized backend).*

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

    subgraph FRONTEND["5. React Dashboard (Vite + TypeScript)"]
        ENDP --> CLIENT[Typed OpenAPI Client]
        CLIENT --> UI1[Topic Dashboard]
        CLIENT --> UI2[Headline Detail]
        CLIENT --> UI3[Try It Live]
        CLIENT --> UI4[Model Comparison]
        CLIENT --> UI5[Research Results]
    end
```

---

## Quickstart

### 1. One-Click Stack via Docker Compose
Run the entire production stack (FastAPI backend + Nginx React dashboard + persistent SQLite volume):

```bash
# Clone the repository
git clone https://github.com/Dhrupal-01/Sentiment-Analyzer.git
cd Sentiment-Analyzer

# Build and start all services
docker compose up -d

# Open the dashboard in your browser
open http://localhost:3000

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

#### Frontend Dashboard (Node 20+):
```bash
cd frontend
npm install
npm test
npm run dev  # Runs at http://localhost:5173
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

| Model | Training | Accuracy | Macro-F1 (95% CI) |
| :--- | :--- | :---: | :---: |
| **VADER** | Zero-shot (general-purpose lexicon) | 59.1% | 0.507 [0.446, 0.569] |

### Explainability Faithfulness (Financial PhraseBank Test Split)

| Model | Method | Deletion AOPC | Random Baseline | Faithfulness Gain | % Faithful |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **VADER** | Leave-One-Out Occlusion | 0.3174 | 0.0448 | +0.2725 | 73.3% |

### Not Run

Evaluation (`reports/eval/benchmark_results.json`):
- `finbert`: not requested in this run
- `fine_tuned`: not requested in this run
- `in_domain_benchmark`: not requested in this run (no --in-domain-path given)
- `roberta`: not requested in this run

Faithfulness (`reports/explainability/faithfulness_results.json`):
- `finbert`: not requested in this run
- `fine_tuned`: not requested in this run
- `roberta`: not requested in this run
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

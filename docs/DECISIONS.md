# Architecture Decision Records (ADR)

This document tracks all non-trivial technical and architectural decisions for the **News Sentiment Analyzer** project.

---

## ADR-001: Project Layout and Package Structure
- **Date**: 2026-10-08
- **Decision**: Adopt the canonical `src/` layout with `src/news_sentiment` as the root package, separating code from project metadata, tests, scripts, and documentation.
- **Reasoning**:
  - Eliminates accidental imports of the local working directory during testing (`import news_sentiment` only resolves if installed in the active environment or wheel).
  - Enforces reproducible packaging and packaging isolation.
  - Aligns with modern Python packaging best practices (PEP 517/PEP 621).
- **Alternatives Rejected**:
  - Flat layout (root `news_sentiment/` directory): Rejected due to import leakage and ambiguity between installed vs local source files during pytest execution.

---

## ADR-002: Build Backend — Hatchling (PEP 517 / PEP 621)
- **Date**: 2026-10-08
- **Decision**: Use `hatchling` as the build backend in `pyproject.toml`.
- **Reasoning**:
  - Modern, fast, and fully compliant with PEP 621 declarative metadata and PEP 517 build standards.
  - Native editable install support (`pip install -e .`).
  - Zero heavy binary dependencies or lockfile idiosyncrasies.
- **Alternatives Rejected**:
  - `setuptools` with `setup.py` / `setup.cfg`: Rejected as legacy and unnecessarily verbose.
  - `poetry-core` / Poetry: Rejected to avoid imposing Poetry tooling constraints on developers who prefer standard pip/venv workflows.
  - `flit`: Rejected due to less flexible build target customization compared to Hatchling.

---

## ADR-003: Configuration Management via Pydantic Settings
- **Date**: 2026-10-08
- **Decision**: Use `pydantic-settings` (`BaseSettings`) with environment variable parsing and `.env` fallback.
- **Reasoning**:
  - Strong runtime validation, type coercion, and schema introspection.
  - Native compatibility with FastAPI and Pydantic v2.
  - Clean separation of secrets and environment configuration.
- **Alternatives Rejected**:
  - Raw `os.environ` / `python-dotenv` without validation: Rejected due to lack of type safety, validation, and error reporting.
  - `dynaconf`: Rejected as an unnecessarily heavy dependency for our configuration scope.

---

## ADR-004: Dual-Mode Structured Logging Architecture
- **Date**: 2026-10-08
- **Decision**: Implement structured logging supporting both machine-readable JSON format (`JSONFormatter`) and human-readable formatted console output (`ConsoleFormatter`), controlled by the `LOG_FORMAT` environment variable.
- **Reasoning**:
  - Production deployments (Docker, Kubernetes) and log collectors (e.g., Datadog, ELK, CloudWatch) require structured JSON logs with ISO-8601 timestamps and key-value metadata.
  - Local terminal development benefits significantly from readable, concise console outputs.
  - Standard library `logging` implementation avoids introducing heavy third-party logging engines.
- **Alternatives Rejected**:
  - `loguru`: Rejected to adhere to dependency prudence and preserve native compatibility with standard logging handlers from FastAPI, Uvicorn, and SQLAlchemy.
  - Unstructured `print` statements: Rejected as non-viable for production software.

---

## ADR-005: Command-Line Interface via Typer
- **Date**: 2026-10-08
- **Decision**: Build the CLI (`newsent`) using `typer`.
- **Reasoning**:
  - Leverages Python type annotations for automatic parsing, validation, help generation, and shell autocompletion.
  - Underpinned by `click`, offering robust terminal handling while minimizing boilerplate.
  - Clean entrypoint defined in `[project.scripts]`.
- **Alternatives Rejected**:
  - `argparse`: Rejected due to boilerplate verbosity and lack of modern type-hint driven syntax.
  - Raw `click`: Rejected because Typer offers more readable code with type hints.

---

## ADR-006: Strict Type Checking and Fast Linting Strategy
- **Date**: 2026-10-08
- **Decision**: Mandate strict type checking via `mypy` on `src/news_sentiment` and comprehensive linting/formatting via `ruff`.
- **Reasoning**:
  - `ruff` replaces Black, Flake8, and isort with 10-100x faster execution, accelerating the feedback loop.
  - `mypy --strict` catches subtle type errors, `None` dereferences, and missing return types before runtime.
  - Standing rule requires lint, type-check, and tests to pass on every change.
- **Alternatives Rejected**:
  - Separate `black` + `flake8` + `isort`: Rejected due to execution overhead and configuration fragmentation.
  - Loose / permissive typing: Rejected because production reliability is an explicit project goal.

---

## ADR-007: News Ingestion Sources & Terms of Use Compliance
- **Date**: 2026-10-08
- **Decision**: Implement three complementary news sources (GDELT DOC 2.0 as primary default, Publisher RSS feeds via `feedparser`, and NewsAPI as an optional key-gated provider). Explicitly document and adhere to each source's terms of service:
  1. **GDELT DOC 2.0 API (Default)**:
     - *Terms of Use*: Open access public research project. No API key required. Permits research and non-commercial/commercial indexing and headline analytics. Requires responsible rate pacing (enforced via `rate_limit_gdelt`, default 5.0s spacing, as GDELT asks for at most one request every 5 seconds).
  2. **Publisher RSS Feeds (Feedparser)**:
     - *Terms of Use*: Standard publisher RSS terms permit reading and syndicating headline titles, summaries, and canonical URLs for monitoring and non-commercial personal/research indexing under copyright Fair Use. Scraping or republishing full article body text is strictly prohibited and not implemented.
  3. **NewsAPI.org (Optional)**:
     - *Terms of Use*: The free Developer tier is strictly restricted to development, testing, and non-commercial personal projects. It enforces a 100 requests per 24-hour quota, up to 24-hour article publication delays, and requires attribution. Configured as an optional provider, only activated when an explicit `NEWSAPI_KEY` is provided.
- **Reasoning**:
  - Guarantees immediate zero-configuration out-of-the-box functionality via GDELT and RSS without requiring external API keys.
  - Maintains strict legal and terms-of-service compliance across all sources.
- **Alternatives Rejected**:
  - Web scraping HTML news pages directly: Rejected due to fragile DOM parsing, frequent anti-bot blocks (Cloudflare, Akamai), and copyright/TOS violation risks.
  - Commercial paid APIs (Bloomberg, Factiva, Reuters News API): Rejected to keep the project open-source and reproducible without costly subscriptions.

---

## ADR-008: Multi-Stage Deduplication and Audit Trail Architecture
- **Date**: 2026-10-08
- **Decision**: Deduplicate articles using a two-stage filter (exact URL canonicalization and normalized-title matching), and audit duplicate occurrences in an `article_duplicates` table rather than silently dropping them.
- **Reasoning**:
  - Ingesting headlines across multiple providers inherently produces duplicates when multiple outlets syndicate the same AP/Reuters story or when marketing query parameters vary.
  - Stage 1 canonicalizes URLs by lowercasing scheme/domain and stripping tracking parameters (`utm_*`, `gclid`, `fbclid`, `ref`).
  - Stage 2 normalizes headline titles by lowercasing, stripping punctuation, and removing publisher suffixes (e.g. ` - Reuters`, ` | BBC News`, ` — Wall Street Journal`).
  - Storing duplicates in `article_duplicates` preserves auditability, allows measuring cross-source duplication rates, and keeps the canonical `articles` table pristine for model inference and evaluation.
- **Alternatives Rejected**:
  - Silent drops (`INSERT OR IGNORE` without logging): Rejected because it destroys operational provenance and prevents evaluating cross-outlet syndication overlap.
  - Fuzzy Levenshtein / embedding similarity in database queries: Rejected as overly slow for high-throughput ingestion; deterministic normalized titles provide predictable, indexed O(1) performance.

---

## ADR-009: Relational Persistence with SQLAlchemy 2.0 and Alembic
- **Date**: 2026-10-08
- **Decision**: Use SQLAlchemy 2.0 Declarative Mapping (`Mapped` and `mapped_column`) with Alembic version-controlled migrations for both SQLite (local development/testing) and PostgreSQL (production).
- **Reasoning**:
  - SQLite zero-configuration database enables fully offline tests and local iteration.
  - Generic SQLAlchemy column types (`DateTime(timezone=True)`, `String`, `Text`, `Boolean`) guarantee clean portability to PostgreSQL in production Docker containers.
  - Alembic tracks schema changes with explicit migration revisions (`0001_initial_schema.py`).
- **Alternatives Rejected**:
  - Raw SQLite `sqlite3` driver with raw SQL strings: Rejected due to lack of portability to PostgreSQL and missing schema migration management.
  ---

## ADR-010: Model Layer Interface, Registry, and Traceable Prediction Storage
- **Date**: 2026-10-08
- **Decision**: Define an abstract `SentimentModel` interface with `name`, `version`, and `predict(texts) -> list[Prediction]`. Predictions are registered in an immutable relational table with a composite unique constraint on `(article_id, model_name, model_version)`.
- **Reasoning**:
  - Reproducibility and experiment tracking: Machine learning predictions must always be traceable to the exact model name and version that produced them.
  - Non-destructive updates: Existing prediction rows are never overwritten. When a new model version is released or registered, new rows are appended. This allows longitudinal tracking of model drift and side-by-side performance comparisons.
  - Optional ML dependencies: Heavy frameworks (`torch`, `transformers`) are isolated in the `[ml]` optional extra. The core package can be installed and run anywhere using VADER with minimal resource usage and zero GPU/torch dependencies.
- **Alternatives Rejected**:
  - Storing only a single `sentiment` column on the `articles` table: Rejected because it prevents comparing multiple models on the same article and destroys historical lineage when models are retrained.
  - Overwriting predictions on rerun: Rejected because it breaks auditability and prevents retrospective evaluation.

---

## ADR-011: VADER Lexicon Baseline and Uncalibrated Proportions Caveat
- **Date**: 2026-10-08
- **Decision**: Implement `VaderModel` as a lightweight rule-based baseline using `vaderSentiment`, applying standard compound score thresholds of $\pm 0.05$ (positive if compound $\ge 0.05$, negative if compound $\le -0.05$, else neutral).
- **Caveat & Calibration Notice**:
  - VADER outputs `pos`, `neu`, and `neg` proportions that sum to 1.0. It is critical to note that **these proportions are not calibrated Bayesian or frequentist probabilities**.
  - They represent the ratio of lexicon-matched token valence intensities relative to total sentence length. Users and downstream modules must not treat them as calibrated posterior class probabilities $P(\text{class} \mid \text{text})$.
  - For continuous evaluation, VADER's normalized compound score in $[-1.0, 1.0]$ is used directly as the model `score`.
- **Alternatives Rejected**:
  - TextBlob: Rejected because VADER provides superior handling of punctuation, casing emphasis, and negations in short headline strings.

---

## ADR-012: Pretrained Transformer Models, Continuous Score Alignment, and Training Domain Discrepancies
- **Date**: 2026-10-08
- **Decision**: Implement `HFTransformerModel` wrapping Hugging Face sequence classification pipelines with pinned model revisions and explicit label mappings. Calculate continuous score as $\text{score} = P(\text{positive}) - P(\text{negative}) \in [-1.0, 1.0]$. Register two initial pretrained models representing distinct linguistic domains:
  1. `cardiffnlp/twitter-roberta-base-sentiment-latest` (`roberta`):
     - *Training Domain*: Social media posts / Twitter tweets (~124M tweets, fine-tuned on TweetEval sentiment).
     - *Linguistic Characteristics*: Optimized for informal text, colloquial phrasing, idioms, and punctuation intensity. Tends to interpret strong rhetoric or sensationalist news headlines with heightened valence.
  2. `ProsusAI/finbert` (`finbert`):
     - *Training Domain*: Financial news and analyst reports (Financial PhraseBank, corporate earnings transcripts).
     - *Linguistic Characteristics*: Specialized for market terminology (e.g. "growth", "losses", "cut", "downgrade"). Tends to classify general political or social news as neutral, while responding sharply to macroeconomic signals.
- **Continuous Score Formula**:
  - By computing $\text{score} = P(\text{positive}) - P(\text{negative})$, transformer outputs align directly with VADER's compound score scale in $[-1.0, 1.0]$, enabling direct quantitative correlation, scatter analysis, and drift metrics.
- **Comparative Metrics**:
  - Implement pairwise agreement rate and Cohen's kappa ($\kappa = \frac{p_o - p_e}{1 - p_e}$) directly in pure Python without introducing heavy scikit-learn dependencies to evaluate inter-model concordance.
- **Alternatives Rejected**:
  - Using argmax class confidence as `score`: Rejected because confidence in $[0, 1]$ does not capture directionality or polar intensity across classes.

---

## ADR-013: Human Annotation Schema and Unbiased Stratified Sampling
- **Date**: 2026-10-09
- **Decision**: Store human ground-truth labels in a dedicated `article_annotations` table with a composite unique constraint on `(article_id, annotator_id)`. Implement stratified candidate sampling across topics and news providers in `AnnotationRepository`, and strictly forbid pre-filling or suggesting labels in the interactive `newsent label` CLI.
- **Reasoning**:
  - Eliminates confirmation bias: Displaying model predictions or pre-filled defaults unconsciously biases human annotators toward model predictions, invalidating the ground truth.
  - Stratification ensures balanced representation across topics (`markets`, `tech`, `climate`, `politics`, `world`) and news wire providers rather than clustering on whatever wire feed was ingested most recently.
  - Multi-annotator support: Enables measuring inter-annotator agreement and calculating Cohen's kappa ($\kappa$) between multiple independent annotators.
- **Alternatives Rejected**:
  - Pre-filling labels with VADER predictions: Rejected due to severe anchoring effect and cognitive confirmation bias.
  - Simple random sampling: Rejected because high-frequency sources and topics would dominate the sample, starving minority categories.

---

## ADR-014: Financial PhraseBank Benchmark Selection, Split Permanence, and Licensing
- **Date**: 2026-10-09
- **Decision**: Adopt the Financial PhraseBank dataset (Malo et al., 2014) as our public domain benchmark. Select the 100% agreement subset (`Sentences_AllAgree`, 2,264 sentences) and partition into deterministic 70% train (1,584), 15% validation (338), and 15% test (342) splits using fixed random seed `42`, permanently archiving split IDs in `splits.json`.
- **Reasoning**:
  - Zero-noise gold standard: The 100% consensus subset eliminates inter-annotator ambiguity and subjective disagreement from the evaluation benchmark. Model errors on this subset represent true model classification failure rather than annotator noise.
  - Permanent split archiving: Storing explicit sentence indices in `splits.json` ensures train/validation/test sets remain completely immutable across environments, preventing data leakage during future fine-tuning.
  - Licensing: Fully compliant with the dataset's `CC BY-NC-SA 3.0` non-commercial research license.
- **Alternatives Rejected**:
  - Using the 50% or 66% agreement subsets: Rejected because lower consensus introduces substantial label ambiguity and subjective variance into model performance metrics.
  - Dynamic splitting at runtime without saving split IDs: Rejected because any seed or dependency variation would alter the test set, destroying longitudinal reproducibility.

---

## ADR-015: Benchmark Contamination Registry and In-Sample Exclusion Protocol
- **Date**: 2026-10-09
- **Decision**: Establish an automated benchmark contamination registry (`news_sentiment.evaluation.contamination`). Explicitly flag any model evaluated on a benchmark on which it was pre-trained or fine-tuned (notably FinBERT on Financial PhraseBank), and exclude contaminated models from fair zero-shot out-of-domain comparisons.
- **Reasoning**:
  - Data leakage prevention: FinBERT was fine-tuned directly on Financial PhraseBank. Presenting FinBERT alongside out-of-domain models on this benchmark creates a misleading illusion of general architectural superiority when it is merely in-sample memorization.
  - Scientific integrity: Automated flags ensure reports and published tables prominently isolate contaminated in-sample models from uncontaminated zero-shot models.
- **Alternatives Rejected**:
  - Silently reporting FinBERT metrics on Financial PhraseBank without disclosure: Rejected as a violation of scientific rigor and academic integrity.
  - Omitting FinBERT entirely from the benchmark: Rejected because evaluating it as a contaminated reference upper bound provides useful context for domain-specific fine-tuning limits.

---

## ADR-016: Non-Parametric Bootstrap Confidence Intervals and Zero-Manual-Entry Policy
- **Date**: 2026-10-09
- **Decision**: Compute 95% confidence intervals for Macro-F1 via non-parametric empirical percentile bootstrap ($B = 1,000$ resamples with replacement, fixed seed `42`). Strictly enforce a zero-manual-entry policy: all benchmark tables, confusion matrices, and metrics in `docs/EVALUATION.md` are dynamically generated by `scripts/evaluate.py` directly from machine-readable JSON artifacts.
- **Reasoning**:
  - Point estimates (e.g. "Macro-F1 = 0.581") fail to reflect sample size uncertainty or statistical significance. Percentile bootstrap intervals quantify variance without assuming parametric normality.
  - Zero-manual-entry eliminates transcription errors, outdated documentation, and metric fabrication. Running `make eval` completely regenerates the documentation from ground truth.
- **Alternatives Rejected**:
  - Hand-typing metrics into markdown documentation: Rejected to uphold strict empirical integrity and eliminate human transcription errors.
  - Normal approximation confidence intervals ($z \cdot SE$): Rejected because F1 distributions on skewed data are asymmetric and violate asymptotic normality assumptions.

---

## ADR-017: Multi-Seed Fine-Tuning Protocol with Validation Checkpoint Selection
- **Date**: 2026-10-09
- **Decision**: Train sequence classification encoder models (`distilbert/distilroberta-base`) across 3 independent random seeds (`[42, 43, 44]`) using the Hugging Face Trainer. Checkpoints are selected strictly by Macro-F1 on the validation split (`load_best_model_at_end=True`, `metric_for_best_model="macro_f1"`). Report aggregate performance as sample mean ± standard deviation ($\mu \pm \sigma$), saving the best seed checkpoint to `models/fine_tuned/best`.
- **Reasoning**:
  - Small dataset stochasticity: Fine-tuning small transformers on moderate datasets (~1.5k examples) exhibits seed-dependent weight initialization and mini-batch ordering variance. Reporting a single best run cherry-picks outliers and inflates performance estimates.
  - Metric alignment: Optimizing for Macro-F1 instead of overall accuracy prevents majority-class (61% neutral) dominance and incentivizes balanced precision/recall across all three sentiment classes.
- **Alternatives Rejected**:
  - Training on a single seed and publishing peak metrics: Rejected as scientifically misleading and non-reproducible.
  - Checkpoint selection on training loss: Rejected because training loss decreases monotonically even as models overfit, failing to select generalizable representations.

---

## ADR-018: Strict Isolation of Held-Out Test Splits During Model Development
- **Date**: 2026-10-09
- **Decision**: Quarantine both the benchmark test split (`data/benchmarks/financial_phrasebank/test.jsonl`) and the in-domain news headline test set (`data/benchmarks/in_domain_test.jsonl`) from all model training, hyperparameter tuning, and early stopping decisions. Test splits are evaluated strictly post-hoc after all training across seeds has concluded.
- **Reasoning**:
  - Data snooping prevention: Using test set metrics to inform checkpoint selection or hyperparameter tuning leaks information from the evaluation split into the model pipeline, producing overly optimistic generalization estimates.
  - Scientific validity: The test split must represent an authentic untouched simulation of production deployment.
- **Alternatives Rejected**:
  - Evaluating test set at each epoch and saving the model with highest test score: Rejected as explicit data leakage and methodological malpractice.

---

## ADR-019: Measuring and Quantifying the Cross-Domain Generalization Gap
- **Date**: 2026-10-09
- **Decision**: Evaluate fine-tuned models on both the in-domain financial benchmark test split (N=342) and our stratified journalistic news headline set (N=300). Explicitly define and calculate the Domain Gap:
  $$\Delta_{\text{domain}} = \text{Macro-F1}_{\text{FPB}} - \text{Macro-F1}_{\text{InDomain}}$$
  and report relative degradation percentage in evaluation reports and model cards.
- **Reasoning**:
  - Answers core research question: Demonstrates with empirical evidence how much performance drops when transferring models trained on structured financial sentences to punchy, editorial news headlines across varied news beats (markets, tech, climate, politics, world).
  - Production guidance: Informs production architecture whether a single financial model suffices or if cross-domain headline adaptation is mandatory for general news monitoring.
- **Alternatives Rejected**:
  - Evaluating only on Financial PhraseBank: Rejected because it fails to answer how models perform on real general news headlines.
  - Subjective assessment of domain shift: Rejected in favor of quantifiable mathematical delta ($\Delta_{\text{domain}}$).

---

## ADR-020: Dual Training Pipeline: Cloud GPU Trainer with Zero-Cost Local Dry-Run
- **Date**: 2026-10-09
- **Decision**: Implement `scripts/train.py` with dual operating modes: (1) full multi-seed Hugging Face `Trainer` execution for GPU environments (Google Colab, Kaggle, or local GPU workstation), and (2) `--dry-run` simulation mode for zero-cost CPU test suite validation and CI execution without PyTorch GPU dependencies.
- **Reasoning**:
  - Cost and accessibility: Heavy GPU dependencies (PyTorch, CUDA, cuDNN, 4GB+ wheel downloads) should not be mandatory to run unit tests, verify schema formatting, or execute CI test pipelines.
  - User empowerment: The user can run actual training on free Colab/Kaggle GPUs using `notebooks/finetune_sentiment.ipynb`, while CI and local dev test pipelines remain instant and deterministic.
- **Alternatives Rejected**:
  - Requiring a dedicated paid GPU instance for training: Rejected because free Colab T4 and Kaggle GPUs provide sufficient compute (<15 min).
  - Mocking the training script with unformatted stubs: Rejected because `--dry-run` produces the exact output schema, CSV telemetry, and JSON summaries required by the evaluation pipeline.

---

## ADR-021: Unified Token Attribution Interface and Prediction Score Explanation
- **Date**: 2026-10-10
- **Decision**: Define a single unified interface `explain(text, model, method) -> list[TokenAttribution]` where each `TokenAttribution(token, weight)` attributes the model's own continuous prediction score $S(T) \in [-1.0, 1.0]$. Positive weights indicate tokens pushing the score toward $+1.0$; negative weights indicate tokens pulling the score toward $-1.0$. Cache explanations persistently in the database via the `article_explanations` table keyed by `(article_id, model_name, model_version, method)`.
- **Reasoning**:
  - Consistent developer and API contract: Downstream consumers (FastAPI routes, React dashboard token highlight spans) consume identical data structures regardless of whether the underlying model is rule-based (VADER) or transformer-based (FinBERT, RoBERTa), and regardless of attribution method (Occlusion, IG, SHAP).
  - Score fidelity: Attributing the continuous score $P(\text{pos}) - P(\text{neg})$ rather than arbitrary uncalibrated logits ensures weights are directly interpretable and mathematically comparable across models.
  - Production latency: Generating gradient or coalition attributions during live HTTP requests adds prohibitive latency; database caching guarantees sub-millisecond retrieval.
- **Alternatives Rejected**:
  - Method-specific output schemas: Rejected because it forces UI clients to maintain disparate rendering logic for every explainer.
  - In-memory only caching: Rejected because explanations would be lost across server restarts or process recycling.

---

## ADR-022: Leave-One-Out Occlusion for Lexicons with Rigorous Negation Handling
- **Date**: 2026-10-10
- **Decision**: Implement leave-one-out occlusion for lexicon models (VADER) where attribution weight is defined as $w_i = S(\text{full text}) - S(\text{text without token } i)$. Ensure negation structures are correctly attributed: for inverted phrases such as `"not good"` ($S = -0.3412$), the negative delta is assigned to `"not"` ($w_{\text{not}} = -0.7816$) as the active inverter, and `"good"` is never falsely presented as positive ($w_{\text{good}} = -0.3412$).
- **Reasoning**:
  - Lexicon transparency: VADER does not possess differentiable weight matrices; perturbation via token ablation directly isolates each word's marginal valence contribution.
  - Linguistic correctness: Naive dictionary lookups flag `"good"` as positive out of context. Occlusion properly captures contextual modification by evaluating the delta when the modifier is ablated.
- **Alternatives Rejected**:
  - Simple dictionary word-lookup attribution: Rejected because it fails to capture VADER's compound modifiers, contrastive conjunctions (`"but"`), and negation flips.

---

## ADR-023: Dual Transformer Explainers: Captum Integrated Gradients and SHAP Partitioning
- **Date**: 2026-10-10
- **Status**: Partly superseded: SHAP by ADR-034, subword merging for Integrated Gradients by ADR-035. The fallback described below does not exist: without Captum or shap, both explainers fall back to leave-one-out occlusion and label the result `is_approximation=True`, `approximation_of="occlusion"`.
- **Decision**: Implement both Integrated Gradients (via `captum.attr.LayerIntegratedGradients` on input word embeddings) and SHAP (via `shap.explainers.PartitionExplainer` over text coalitions) for transformer models. Provide deterministic fallback algorithms (path-integral Riemann approximation and hierarchical partition Shapley calculation) when GPU or heavyweight dependencies are absent.
- **Reasoning**:
  - Axiomatic comparison: Integrated Gradients guarantees Completeness and Implementation Invariance; SHAP satisfies Efficiency, Symmetry, and Additivity. Comparing both allows empirical assessment of whether gradient-based and game-theoretic methods converge on identical salient tokens in news headlines.
  - Offline testability: Allowing deterministic path-integral and coalition approximations enables 100% CI test coverage without requiring massive PyTorch/CUDA wheels in lightweight environments.
- **Alternatives Rejected**:
  - Implementing only one explainer: Rejected because evaluating agreement across fundamentally different axiomatic frameworks is a primary research requirement.
  - Vanilla input gradients ($x \cdot \nabla_x$): Rejected due to gradient saturation issues in deep networks.

---

## ADR-024: AOPC Faithfulness Perturbation Curves and Plausibility Human Rationale Evaluation
- **Date**: 2026-10-10
- **Decision**: Evaluate explanation faithfulness using progressive token deletion and insertion curves with Area Over the Perturbation Curve (AOPC) over 5 steps, benchmarked against a 10-permutation random-token baseline. Evaluate plausibility by calculating token-level Precision, Recall, and F1 against a gold-standard dataset of 100 human-annotated headline rationales (`data/benchmarks/human_rationales.jsonl`). Measure inter-method and inter-model agreement via top-3 token Jaccard similarity.
- **Reasoning**:
  - Faithfulness rigor: A feature attribution method is only faithful if removing the most important tokens degrades model confidence significantly faster than removing tokens at random ($\Delta_{\text{AOPC}} > 0$).
  - Plausibility grounding: High faithfulness does not guarantee human intelligibility. Comparing top-$k$ tokens against professional human annotators quantifies alignment with human journalistic reasoning.
  - Agreement quantification: Measuring top-3 Jaccard overlap tests whether different explainers identify the same rationale tokens or produce conflicting explanations.
- **Alternatives Rejected**:
  - Evaluating only insertion or only deletion: Rejected because deletion can introduce out-of-distribution sentence fragments; evaluating both insertion and deletion provides balanced verification.
  - Qualitative visual inspection without metrics: Rejected because anecdotal cherry-picking masks systematic attribution degradation.

---

## ADR-025: Versioned REST API with Standard Error Envelopes and Input Boundary Enforcement
- **Date**: 2026-10-10
- **Decision**: Version all core production endpoints under `/api/v1` (`/analyze`, `/explain`, `/topics`, `/topics/{id}/headlines`, `/topics/{id}/summary`, `/topics/{id}/trend`, `/models`, `/health`). Enforce a uniform JSON error envelope across all 4xx/5xx responses: `{"error": {"code": str, "message": str, "details": Any}}`. Enforce strict input limits via Pydantic validators and query constraints (max 1000 characters per headline, max 50 headlines per analysis batch, paginated headlines with max 100 items per page).
- **Reasoning**:
  - Predictable client contract: A standardized error envelope allows the React frontend and downstream API consumers to parse errors with a single unified handler rather than accommodating disparate Starlette and FastAPI exception structures.
  - Future-proof versioning: Prefixing routes with `/api/v1` permits introducing breaking contract evolutions in future iterations without breaking active dashboard deployments.
  - DoS and resource protection: Restricting text length to 1000 characters and batch size to 50 items prevents CPU thread exhaustion and out-of-memory errors during transformer tokenization and attribution calculation.
- **Alternatives Rejected**:
  - Default FastAPI error payloads (`{"detail": [...]}`): Rejected because error structure fluctuates between validation errors (nested lists of loc/msg/type) and custom HTTP exceptions (strings or dictionaries).
  - Unversioned root endpoints (`/analyze`, `/explain`): Rejected due to lack of backwards compatibility guarantees.

---

## ADR-026: Lifespan Model Warmup and Multi-Tier Explanation Caching for Low-Latency CPU Serving
- **Date**: 2026-10-10
- **Decision**: Preload and warm up all registered sentiment models once at application startup using FastAPI's `lifespan` context manager, storing warm model instances in `app.state.models` for CPU inference. Implement multi-tier explanation caching: (1) SQLite database persistence via the `article_explanations` table for stored articles by `article_id`, and (2) an in-memory LRU cache (capacity 500) for ad-hoc user query strings. Configure in-memory sliding-window IP rate limiting (120 req/min default, configurable) with `Retry-After` response headers.
- **Reasoning**:
  - Eliminating cold-start latency: Loading tokenizers, vocabulary matrices, and transformer checkpoints on live incoming requests introduces multi-second latency spikes. Startup lifespan preloading warms all models before traffic is admitted.
  - Attribution throughput: Explainability algorithms (especially SHAP and Integrated Gradients) require multiple forward passes per token. Dual-tier caching ensures recurring headline explanations resolve with sub-millisecond latency.
  - Abuse prevention: In-memory sliding-window rate limiting prevents runaway loops or unauthenticated scripts from overloading CPU inference threads while allowing health checks to remain unaffected.
- **Alternatives Rejected**:
  - Lazy loading models on first request: Rejected because end users would experience sporadic multi-second request timeouts.
  - Caching explanations only in memory: Rejected because stored article explanations would vanish upon server reboot or worker restart.

---

## ADR-027: Vite + React 19 + TypeScript Dashboard with OpenAPI Codegen and Vanilla CSS Design System
- **Date**: 2026-10-10
- **Decision**: Implement the dashboard frontend in `frontend/` using Vite, React 19, and TypeScript. Generate TypeScript types directly from the FastAPI backend's OpenAPI specification via `openapi-typescript`. Build an ergonomically typed API client (`NewsSentimentApiClient`) with unified error handling for the backend's standard error envelopes. Implement a modern Vanilla CSS design system featuring curated dark-mode glassmorphism tokens, glowing accents, and shimmer skeletons. Visualize sentiment distribution, volume/score time-series trends, and token attributions using Recharts. Ensure test coverage with Vitest and React Testing Library, formatted with Prettier and ESLint.
- **Reasoning**:
  - **Type Safety & Contract Guarantee**: Generating `src/api/schema.d.ts` from `openapi.json` guarantees end-to-end type safety between FastAPI Pydantic schemas and React component state, completely eliminating manual schema duplication and silent drift.
  - **Aesthetics & Performance**: A bespoke Vanilla CSS design system delivers responsive dark-mode layouts, glowing micro-animations, and instant compilation (<300ms) with zero runtime CSS overhead or utility-class clutter.
  - **Resilient UX Contract**: Enforcing loading skeletons, empty state prompts, and retryable error alerts across all 5 pages ensures an intuitive experience regardless of backend network latency or empty database states.
  - **Explainability & Model Transparency**: The interactive token highlighter with scaled opacity and method toggles (Occlusion, Integrated Gradients, SHAP) alongside the model agreement matrix brings ML interpretability directly to non-technical users.
- **Alternatives Rejected**:
  - **TailwindCSS or Heavy Component Libraries (MUI/AntD)**: Rejected to preserve full styling control, minimize bundle footprint, and honor project constraints favoring Vanilla CSS.
  - **Hand-Written API Type Definitions**: Rejected because manual API schemas drift over time, causing runtime bugs when backend response schemas evolve.
  - **Client-Side Mocking Only**: Rejected in favor of an active reverse-proxy configuration (`vite.config.ts`) connecting seamlessly to the local FastAPI backend (`http://localhost:8000`).

---

## ADR-028: Multi-Stage Containerization with CPU-Only PyTorch and Protected Scheduling Protocol
- **Date**: 2026-10-10
- **Decision**: Containerize backend and frontend services using multi-stage Docker builds. The backend image installs CPU-only PyTorch wheels from the official PyTorch CPU wheel repository (`https://download.pytorch.org/whl/cpu`), drastically trimming image size by over 2.5 GB compared to default CUDA wheels. The frontend compiles via Node 20 to static artifacts served by an Nginx reverse-proxy container. Provide a hybrid scheduled collection mechanism: a standalone shell runner (`scripts/scheduled_collection.sh`) for host crons and a protected API endpoint (`POST /api/v1/jobs/collect-and-analyze`) authorized by `X-API-Key` or `Authorization: Bearer` for remote CI/CD schedulers. Add runtime memory configuration (`ACTIVE_MODELS`) to allow deployments on 512 MB RAM free tiers without OOM crashes while recommending Hugging Face Spaces (16 GB free RAM) for full multi-model inference.
- **Reasoning**:
  - **Container Footprint & Network Efficiency**: Shipping 2.5+ GB of unused CUDA driver binaries in CPU production environments wastes bandwidth, disk space, and deployment time. CPU-only wheels yield a lightweight runtime (~350 MB image).
  - **Scheduling Versatility**: Supporting both local CLI execution and remote protected HTTP endpoints allows ingestion to run on either GitHub Actions cron schedules, self-hosted Linux crontab, or cloud serverless schedulers.
  - **Cloud Hosting Resilience**: Preloading RoBERTa, FinBERT, and DistilRoBERTa simultaneously consumes ~1.6 GB RAM. Exposing `ACTIVE_MODELS` enables zero-cost deployments on 512 MB free-tier clouds (e.g. Render) without out-of-memory crashes.
- **Alternatives Rejected**:
  - **Shipping GPU PyTorch in Production Containers**: Rejected due to prohibitive 3+ GB image bloat for CPU-based inference nodes.
  - **Unauthenticated Cron Endpoints**: Rejected because exposing database ingestion and batch inference publicly allows arbitrary Denial-of-Service attacks.
  - **Requiring Cloud Schedulers Exclusively**: Rejected because users operating local development environments or isolated servers need simple crontab and CLI capabilities.

---

## ADR-029: Pinning Hugging Face Transformer Model Checkpoints to Immutable Commit Hashes
- **Date**: 2026-10-15
- **Decision**: Pin `cardiffnlp/twitter-roberta-base-sentiment-latest` to commit hash `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` and `ProsusAI/finbert` to commit hash `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031` in `news_sentiment.models.registry`.
- **Reasoning**:
  - Referencing mutable branch heads like `revision="main"` causes silent model drift, unpredictable downstream predictions, and non-reproducible research evaluations when upstream publishers push new commits or tokenizer adjustments.
  - Full 40-character commit hashes guarantee immutability, auditability, and complete reproducibility across all training, inference, and evaluation runs.
- **Alternatives Rejected**:
  - `revision="main"`: Rejected due to mutable branch heads and risk of silent upstream weight/tokenizer updates.
  - SemVer tags: Rejected because Git tags on Hugging Face Hub can be force-updated or deleted by repository owners.



---

## ADR-030: Supporting transformers 4.57 and 5.x in the Training Path
- **Date**: 2026-12-19
- **Decision**: Declare `transformers>=4.57,<6` in the `ml` extra and write `scripts/train.py` against the API both lines share: `Trainer(processing_class=...)` instead of `tokenizer=`, no `save_safetensors` argument, and `warmup_steps` computed by `compute_warmup_steps()` as `ceil(warmup_ratio * ceil(n_train / batch_size) * epochs)` instead of passing `warmup_ratio`. `configs/train.yaml` keeps `warmup_ratio` as the setting people edit. CI runs the pipeline smoke test (ADR-036) on `transformers==4.57.*` and `transformers==5.*`.
- **Reasoning**:
  - transformers 5.x removed `warmup_ratio` and `save_safetensors` from `TrainingArguments`, so `train.py` crashed before training started.
  - Converting the ratio to steps once, in a tested pure function, keeps the warmup schedule identical on both versions.
- **Alternatives Rejected**:
  - Pinning `transformers<5`: Rejected because fresh notebook environments install 5.x and the pin would silently diverge from what users actually run.
  - Branching on `transformers.__version__`: Rejected because two code paths double what must be tested; the shared subset is enough.

---

## ADR-031: Explicit In-Domain Source, Synthetic-Data Guards, and Null for Splits Not Evaluated
- **Date**: 2026-12-19
- **Decision**: Evaluate in-domain news only from an explicit `--in-domain-path` (or `data.in_domain_path` in the training config). When it is unset, write `null` for in-domain metrics and the domain gap and leave those rows out of every table, figure and model card, instead of writing `0.000`. `reject_synthetic_dataset()` refuses `data/benchmarks/synthetic_dev_set.jsonl` wherever a dataset is evaluated; `export_daily.py` and the evaluation runner drop articles whose provider is `synthetic_dev_set`; `scripts/seed_in_domain_data.py` refuses to run unless `ENVIRONMENT=testing`. Pre-written findings were removed from `scripts/evaluate.py`.
- **Reasoning**:
  - The synthetic dev set is author-written test fixture text. Reporting it as Indian financial news would answer the research question with invented data.
  - `0.000` reads as a measured result. `null` says "not evaluated", and omitting the row prevents a domain gap computed against nothing.
  - Findings written before the numbers exist cannot be honest; reports state only what scripts computed.
- **Alternatives Rejected**:
  - Falling back to the synthetic set when no real in-domain data exists: Rejected as substituting fabricated data for a missing measurement.
  - Writing `0.0` with a footnote: Rejected because downstream scripts and readers consume the number, not the footnote.

---

## ADR-032: API Scores Keyed by Their Own Dataset, with Nullable Plausibility
- **Date**: 2026-12-19
- **Decision**: Key evaluation results in the API by the dataset they were computed on (`ds_key`) rather than a fixed label, and make `plausibility_top3_f1` nullable in the response schema. The dashboard shows a readable dataset name (for example "Financial PhraseBank (test)") and does not show `pct_faithful` on the results page.
- **Reasoning**:
  - A fixed key attached PhraseBank scores to whatever dataset the page claimed to show.
  - Plausibility needs human rationales; where none exist the honest value is "none", not zero.
  - Not showing `pct_faithful` on the results page is the owner's decision; the reason was not recorded.
- **Alternatives Rejected**:
  - Keeping the old key and relabelling in the frontend: Rejected because the API contract itself would still be wrong for other clients.

---

## ADR-033: One Text-Rebuild Rule for Every Perturbation
- **Date**: 2026-12-19
- **Decision**: Every perturbation (occlusion, SHAP coalitions, and the deletion and insertion faithfulness curves) builds its text with `rebuild_text(text, spans, keep)`, which keeps the original gap between adjacent kept words and joins across removed words with one space. Repeated whitespace is collapsed once, by `normalize_whitespace`, at the start of `explain()` and `compute_faithfulness_curves()`.
- **Reasoning**:
  - Each explainer used its own string surgery, so "remove word i" produced different texts in different places and the faithfulness curves scored texts the explainers never saw.
  - Keeping original gaps preserves tokenization of things like `13.1`, `S&P` and `non-life`, which naive split-and-join breaks.
  - Normalising once at the entry points means spans, perturbations and the displayed tokens all refer to the same string.
- **Alternatives Rejected**:
  - Joining kept words with single spaces everywhere: Rejected because it changes punctuation attachment and therefore the model input.
  - Normalising inside each helper: Rejected because repeated normalisation can shift offsets between steps.

---

## ADR-034: SHAP over a Binary Word Mask with Exact Additivity
- **Date**: 2026-12-19
- **Decision**: Compute SHAP with `shap.explainers.Permutation` over one player per word: the explained point is the all-ones mask, the background is the all-zero mask, coalitions are scored on `rebuild_text` output (the empty text scores 0.0), the seed is fixed, and `max_evals = max(500, 2 * n_words + 1)`. Values must sum to `score(text) - score(empty)`. The coalition-free fallback is labelled `is_approximation=True`. Supersedes the PartitionExplainer part of ADR-023.
- **Reasoning**:
  - SHAP's text masker splits on its own tokenizer, so its players did not match the words shown to users and could not be aligned without guessing.
  - Permutation over an explicit mask has exact additivity, which can be asserted in tests, and its output is word-aligned by construction.
- **Alternatives Rejected**:
  - `PartitionExplainer` with the text masker: Rejected because the hierarchy depends on tokenizer pieces and the values cannot be mapped to words without loss.
  - KernelSHAP: Rejected because it is a regression estimate without exact additivity.

---

## ADR-035: Integrated Gradients Mapped to Words by Character Offsets, with a Special-Token-Preserving Baseline
- **Date**: 2026-12-19
- **Status**: Partly superseded by ADR-066. Completeness is no longer tested "within Captum's convergence delta": on RoBERTa that delta scores another baseline than the start of the path. The completeness tests use a fixed tolerance, and the error of the sum is measured against the two ends of the path.
- **Decision**: Integrated Gradients tokenizes with `return_offsets_mapping=True` and `return_special_tokens_mask=True` (a fast tokenizer is required), drops special and zero-width pieces, and maps the remaining pieces onto words with `align_to_words(spans, pieces)`. A piece overlapping one word gives that word its whole weight; a piece spanning k words is split equally among them; total weight is preserved; a zero-width, reversed or word-less piece raises `ValueError`. The baseline replaces only non-special tokens with the pad token and keeps `<s>`/`</s>` (or `[CLS]`/`[SEP]`) unchanged, and attribution is taken at `hf_model.get_input_embeddings()`. Supersedes the subword-merging part of ADR-023; `_merge_subwords` is deleted.
- **Reasoning**:
  - Merging by `Ġ`/`##` markers raised `IndexError` on RoBERTa when the first piece had no marker, and mis-joined words such as `company's`. Character offsets are tokenizer-independent.
  - Special tokens are not words. If the baseline changed them, part of the attribution landed on them and was discarded, so word weights no longer summed to `score(text) - score(baseline)`. Keeping them fixed gives them exactly zero, and completeness holds within Captum's convergence delta; both are tested.
  - RoBERTa computes position ids from the input ids and skips pad tokens, so in the `<pad>` baseline the special tokens change position (`</s>` moves forward). At the output of the full embeddings module they would then differ from the input and receive attribution; at the word-embedding layer they are identical, so their attribution is exactly zero.
  - Raising on unmappable pieces makes alignment bugs loud instead of silently dropping weight.
- **Alternatives Rejected**:
  - Splitting a multi-word piece by character count: Rejected because character length is not evidence of contribution; an equal split is the neutral assumption and is documented.
  - Detecting special tokens by zero-width offsets: Rejected because byte-level BPE also produces zero-width non-special pieces (e.g. a lone `Ġ` from a double space).
  - An all-pad baseline including special tokens: Rejected for the completeness leak above.

---

## ADR-036: An Offline End-to-End Smoke Test That Cannot Pass by Skipping
- **Date**: 2026-12-19
- **Decision**: `tests/test_pipeline_smoke.py` builds a tiny random RoBERTa (byte-level BPE trained on the PhraseBank train split, hidden size 64, 2 layers, 4 heads), trains it for one epoch through `scripts/train.py` on train-split sentences only, loads it with `get_model("fine_tuned")`, and runs occlusion, Integrated Gradients and SHAP on sentences containing `13.1`, `company's`, `S&P` and `non-life`. It asserts the word-alignment rule, `is_approximation == False`, and that `compute_faithfulness_curves` runs. Missing ML extras skip the test locally but fail it when `CI` is set, and the CI job also fails if the JUnit report shows any skip or no tests.
- **Reasoning**:
  - The unit tests mock Captum and SHAP, so they could not catch the transformers 5.x and RoBERTa offset failures that broke real runs.
  - A random tiny model keeps the test offline and fast, and it reports no number, so it cannot leak into results.
  - A skipped test shows green while testing nothing; CI must prove the pipeline ran.
- **Alternatives Rejected**:
  - Downloading a real checkpoint in CI: Rejected for network dependence, runtime, and the risk of results being confused with reported ones.
  - Using the synthetic dev set or test split as training data: Rejected; the synthetic set is for unit tests only and test splits stay quarantined (ADR-018).

---

## ADR-037: Fixes That Make the Postgres and Frontend CI Jobs Pass
- **Date**: 2026-12-19
- **Decision**: (1) Constrain `sqlalchemy>=2.0.0,<2.1`. (2) Run the frontend CI job and the frontend Docker image on Node 22. (3) `lifespan` uses the settings passed to `create_app()` (stored on `app.state`), and seeds topics through that settings' database URL. (4) `alembic/env.py` calls `fileConfig(..., disable_existing_loggers=False)`. (5) `test_default_settings` clears settings variables and ignores `.env`.
- **Reasoning**:
  - Both jobs had failed on every run, main included. SQLAlchemy 2.1 maps a plain `postgresql://` URL to psycopg 3, which is not a dependency; the project installs `psycopg2-binary`. This broke any deployment using a plain `postgresql://` URL (the form `.env.example` documents, `postgresql+psycopg2://`, was unaffected), not only CI.
  - vitest 5 and jsdom 30 require Node 22 or newer, and Node 20 is past end of life.
  - Fixing the driver exposed two more bugs. `lifespan` read `get_settings()`, so test apps migrated and seeded the database named by the environment (the developer's SQLite file locally, the shared database in the Postgres job). Alembic's default `fileConfig` disabled every existing logger whenever the API ran migrations at startup, silencing the API's own warnings.
- **Alternatives Rejected**:
  - Adding `psycopg[binary]` (psycopg 3) and dropping psycopg2: Rejected for now as a dependency change larger than the fix needs.
  - Rewriting `postgresql://` to `postgresql+psycopg2://` in code: Rejected because every place that builds an engine (application, Alembic, test fixtures) would need the same rewrite.
  - Downgrading vitest and jsdom to versions that run on Node 20: Rejected because Node 20 no longer receives security fixes.
  - Setting `ENVIRONMENT=testing` in the Postgres job: Rejected because it hides the `lifespan` bug instead of fixing it.

## ADR-038: Migration 0007 Widens alembic_version on Postgres
- **Date**: 2026-12-19
- **Decision**: Migration 0007 widens `alembic_version.version_num` to `VARCHAR(255)`, on Postgres only, before its own change; its downgrade leaves the column wide. New revision ids must be 32 characters or fewer, which an offline test enforces. A test in the Postgres CI job runs every migration on an empty schema, and that job sets `REQUIRE_POSTGRES=1`, so the test fails there instead of skipping.
- **Reasoning**:
  - Alembic creates `version_num` as `VARCHAR(32)`. The id `0007_add_already_seen_to_ingestion_runs` has 39 characters, so on a fresh Postgres database the upgrade failed when Alembic recorded it, and the whole upgrade rolled back. SQLite ignores the length, and the Postgres tests built the schema with `create_all`, so no test ran the migrations on Postgres.
  - Narrowing the column on downgrade could fail on a row that holds a long id, and gains nothing.
- **Alternatives Rejected**:
  - Renaming revision 0007: Rejected because a database already stamped with the old id would no longer find its revision.
  - Widening the column in a separate migration before 0007: Rejected because it would change 0007's `down_revision` and the order existing databases already went through.

## ADR-039: Main Comparisons on the Financial PhraseBank Test Split, Fixed Before Any Run
- **Date**: 2026-12-20
- **Decision**: Three comparisons are the main ones, written down before any of these models was run on the test split:
  1. `roberta` vs `tfidf_logreg`: does an off-the-shelf sentiment transformer beat a supervised bag-of-words baseline trained on PhraseBank?
  2. `fine_tuned` vs `tfidf_logreg`: does fine-tuning a transformer on the same training data beat that baseline? (Run after the GPU training.)
  3. `vader` vs `majority`: does the lexicon beat always predicting the most common class?
  Each is the difference in macro-F1 (first model minus second) on the same 342 test sentences, with a 95% paired bootstrap interval (10,000 resamples, seed 42). Every other pair of uncontaminated models is reported as exploratory.
- **Contaminated model**: FinBERT was trained on Financial PhraseBank, so it appears in a separate block and in no comparison.
- **Reasoning**:
  - Choosing the comparisons after seeing the results would let the most favourable ones be presented as the findings. Fixing three in advance keeps the headline claims few and honest; no correction for multiple comparisons is applied to them, and the exploratory ones are labelled as such.
  - A paired bootstrap resamples the same sentences for both models, so it measures the difference between them rather than two separate intervals that overlap.
- **Alternatives Rejected**:
  - Comparing every pair as a main result: Rejected because six or more uncorrected intervals invite reading chance differences as findings.
  - Including FinBERT in comparisons: Rejected because its score on PhraseBank partly measures memorised training data.

## ADR-040: Train Loses Its Copies of Validation and Test Sentences; Near-Duplicates Are Reported
- **Date**: 2026-12-20
- **Decision**: After the seeded stratified split, `ensure_financial_phrasebank` removes from train every sentence whose exact text is also in validation or test, and records each removal in `splits.json` (`removed_from_train`). Validation and test are not changed, so the test split stays at 342 sentences. Near-duplicates (the same letters once case, numbers, spaces and punctuation are ignored) between test and train, validation and train, and validation and test are listed in `splits.json` (`near_duplicates`) but kept. The cleaning is in the split code, and the tracked files are regenerated from it with `force=True`, so rebuilding the split never brings the duplicates back.
- **Reasoning**:
  - One test sentence and one validation sentence also appeared, word for word, in train. A model trained on train would be scored on a sentence it had seen, and checkpoint selection on validation would be affected the same way.
  - Removing the copy from train keeps the test set identical, so results already reported for models that are not trained on PhraseBank (VADER) do not change.
  - Near-duplicates such as "Operating profit rose to EUR 3.2 mn from EUR 1.0 mn ..." differ from their train neighbours only in numbers. They are typical of PhraseBank's templated sentences rather than leaks, so they are reported for transparency, not removed.
  - Train is now 1,582 sentences. Earlier ADRs that give 1,584 describe the split as it was then and are left as history.
- **Alternatives Rejected**:
  - Removing the sentence from test: Rejected because it would change the test set and every score already reported on it.
  - Removing near-duplicates too: Rejected because the rule is a heuristic, and removing them would shrink the splits by judgement calls.

## ADR-041: Two Reference Baselines, `majority` and `tfidf_logreg`
- **Date**: 2026-12-20
- **Decision**: The registry gains two baselines behind the `SentimentModel` interface. `majority` always predicts neutral; evaluation scripts can use it, but it is listed in `EVALUATION_ONLY_MODELS`, so the API, the health probes, the website and the startup preload never offer it. `tfidf_logreg` is `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` followed by `LogisticRegression(max_iter=2000, class_weight="balanced")`, fitted on the PhraseBank train split only, at its first prediction. Its revision is the scikit-learn version and the SHA-256 of `train.jsonl`. scikit-learn joins the `ml` extra; without it, `tfidf_logreg` fails with the same "Install the ML extra" error as the transformer models.
- **Reasoning**:
  - A score on its own says little. The majority baseline is the floor any model has to clear, and the TF-IDF model shows what a cheap supervised model reaches with the same training data as the fine-tuned transformer.
  - Fitting at the first prediction takes about a second on a CPU and needs no weights file, so there is nothing to download, pin or ship.
  - The revision has to change whenever the model can change: a new scikit-learn release or a different train file.
  - A model that always says neutral is no use to a reader of the live demo, so it stays out of every page.
- **Alternatives Rejected**:
  - Saving a fitted model file: Rejected because the fit is fast and deterministic, and a pickled file ties the result to one scikit-learn version.
  - Serving `majority` in the API: Rejected for the reason above.

## ADR-042: The Fine-Tuned Model's Version Is the SHA-256 of Its Weights
- **Date**: 2026-12-20
- **Decision**: The registry hashes the weights file it loads (`model.safetensors`, else `pytorch_model.bin`) and versions the fine-tuned model as exactly `fine_tuned@sha256:<hash>`, through an optional `version` override on `HFTransformerModel`. `scripts/train.py` writes the same hash to `run_summary.json` (`best_checkpoint_sha256`, and `provenance.model_revision` as `sha256:<hash>`). `evaluate.py` and `faithfulness.py` record the model's version, so their results carry it too.
- **Reasoning**:
  - The version used to be `<path>@local`: it named where the weights were, not what they were, so a result could not be tied to the weights that produced it, and an absolute path could leak into reports.
  - Hashing the file that is actually loaded, rather than copying the value from `run_summary.json`, means swapped weights cannot carry the old version.
  - The hash is not passed to `transformers.pipeline` as `revision`: that argument names a Hugging Face Hub revision.
- **Alternatives Rejected**:
  - Reading the version from `run_summary.json`: Rejected for the reason above.

## ADR-043: The Fine-Tune Run's `metrics.csv` Is Not Committed
- **Date**: 2026-12-20
- **Decision**: The GPU run of `notebooks/02_finetune.ipynb` at commit `c368ac8` is committed without `reports/training/metrics.csv`. `run_summary.json` and the rest of the notebook's output are committed unchanged. A correct `metrics.csv` comes only from a new GPU run with the fixed logger; it is never edited by hand.
- **Reasoning**:
  - The logging callback in `scripts/train.py` wrote a row for every `trainer.evaluate()` call. After training, each seed's test evaluation was written as a `validation` row (holding the test scores), and the post-training validation evaluation repeated the last epoch's row. A reader who takes validation rows from the file would read test scores as validation scores.
  - `run_summary.json` is unaffected. Its validation and test scores come from the values `trainer.evaluate()` returns, not from the CSV, and no script in the repository reads `metrics.csv`.
  - Rules forbid hand edits to `reports/`, so dropping or relabelling the bad rows is not an option.
- **Alternatives Rejected**:
  - Committing the file with the defect described: Rejected because the file would still mislead anyone who reads it without the note.
  - Rerunning the notebook before committing: Deferred; the summary, the evaluation and every number in the docs do not depend on the CSV.

## ADR-044: The Base Model Is Pinned to a Hugging Face Commit
- **Date**: 2026-12-20
- **Decision**: `configs/train.yaml` pins `model.base_revision` to `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`, the latest commit of `distilbert/distilroberta-base` on the Hugging Face Hub. `scripts/train.py` refuses a config without it, passes it as `revision` to both `from_pretrained` calls for the base model and tokenizer, and writes it to `run_summary.json` as `provenance.base_model_revision`.
- **The run at `c368ac8`**: Its `run_summary.json` does not record the base model's revision; its `model_revision` is the SHA-256 of the fine-tuned weights (ADR-042). The Hub API (`/api/models/distilbert/distilroberta-base`, read on 2026-12-20) gives `fb53ab8…` as the latest commit, last modified on 2024-02-19, before the run on 2026-12-20, so that run loaded this commit. That revision is **inferred, not logged**, and the committed `run_summary.json` is left as the run wrote it.
- **Reasoning**:
  - Without a pin, a later change to the base model on the Hub would silently change what `train.py` trains, and the result could not be traced back to its starting weights.
  - The evaluated models (RoBERTa, FinBERT) are already pinned to full commit hashes; the base model was the gap.
- **Alternatives Rejected**:
  - Adding the inferred revision to the committed `run_summary.json`: Rejected because files in `reports/` are written by scripts only, and the run did not log it.
  - Pinning a tag such as `main`: Rejected because a branch name moves.

## ADR-045: Phase 2 Test: Number-Only Comparisons Against Comparisons With a Direction Word
- **Date**: 2026-12-21
- **Status**: Recorded before any SEntFiN data is in the repository and before any model has run on it.
- **Hypothesis**: On SEntFiN, headlines that compare two figures with no direction word have a higher error rate for the fine-tuned model than headlines that compare two figures with a direction word ("rose", "fell", "jumps", "slumps").
- **Rule**: `classify` in `src/news_sentiment/evaluation/comparison_patterns.py`, first committed in `e52d413`. A headline is a comparison when it holds two figures (a number with a currency or a unit, including Rs, crore and lakh) and a comparison marker (including vs, YoY and QoQ), or "from" followed by a figure. A comparison is `direction_word` if a direction word appears, else `sign_contrast` if a loss word and a profit word both appear, else `number_only`. The rule names no sentence id. `sign_contrast` headlines are counted but are not part of the test.
- **Test**: `scripts/comparison_patterns.py` on the fine-tuned model's SEntFiN predictions gives the `number_only` error rate minus the `direction_word` error rate, with a 95% percentile bootstrap CI (10,000 resamples, seed 42, each group resampled on its own). The report records the model version it read. The hypothesis is supported if the whole interval is above 0, contradicted if it is below 0, and otherwise not settled.
- **Minimum**: If SEntFiN has fewer than 30 `number_only` headlines, the report gives the counts and no claim is made. The script applies this itself.
- **Word lists**: In Phase 2 the lists may be extended by reading SEntFiN headline text only, with labels and predictions hidden. They freeze before any model runs on SEntFiN, and the commit that freezes them is recorded with the result. A change to the lists after that makes the result exploratory, and it must be reported as such.
- **Known limits**: The rule was written after seeing the fine-tuned model's nine errors on the Financial PhraseBank test split, so on that split it describes them rather than tests them. There it finds 4 `number_only` sentences (3 errors), 62 `direction_word` sentences (1 error) and 4 `sign_contrast` sentences (no errors), from `reports/error_analysis/comparison_patterns.json`. Fewer than 30 are `number_only`, so that split supports no claim. SEntFiN counts come in Phase 2.
- **Reasoning**:
  - Fixing the rule, the comparison, the interval and the minimum before seeing SEntFiN results stops the test from being shaped to fit them.
  - A rule made of word lists can run on headlines nobody has read; a list of sentence ids could not, and would match the Financial PhraseBank errors by construction.
- **Alternatives Rejected**:
  - Testing on the Financial PhraseBank split: Rejected because the rule was written after seeing its errors and it has too few `number_only` sentences.
  - Adjusting the rule until its Financial PhraseBank counts matched the hand count: Not needed and not done; the rule was committed before it was run on the split, and its counts were then taken as they came.
- **Amendment (2026-12-21)**: Made after counting the SEntFiN groups from headline text and before any model has run on SEntFiN.
  - **Word lists**: Frozen unchanged at `e52d413`. This replaces the permission above to extend them in Phase 2. They are frozen so that the rule is not tuned to reach 30: adding a comparison marker, a currency or a unit can move headlines into `number_only`.
  - **Headlines**: The test uses all "single" headlines (train, validation and test), because the fine-tuned model it tests was trained on the Financial PhraseBank and saw none of them. A model trained on SEntFiN is not the model of this test.
  - **Known count**: `reports/error_analysis/sentfin_comparison_counts.json`, written by `scripts/comparison_patterns.py --counts-only` from headline text alone, finds 2 `number_only` headlines among the 7,906 "single" headlines (5 are `direction_word` and none is `sign_contrast`).
  - **What the 2 are**: Neither is a number-only comparison. Id 1363 is a fare offer ("fly from Kolkata to Bangkok for Rs 3,300"). Id 8620 gives the direction with "ups" ("ups sales forecast from 13% to 25%"), which is not in the frozen list. So SEntFiN has no clear example of the pattern this test is about. The rule and the counts file stay as they are.
  - **Consequence**: If `number_only` is below 30, the test reports counts and makes no claim. With 2, it will make no claim.

## ADR-046: SEntFiN Sets, and a Split That Keeps Near-Duplicates Together
- **Date**: 2026-12-21
- **Decision**: `news_sentiment.evaluation.sentfin` builds three sets from SEntFiN 1.0. The counts and the ids named below are in `data/benchmarks/sentfin/metadata.json` and `splits.json`, and `docs/DATA_CARD.md` is generated from them.
  - **Sets**: "single" holds headlines that name one company, "agree" those that name several with the same label, and "mixed" those whose labels differ. "single" is split 70/15/15 within each label with seed 42. "agree" and "mixed" are for testing only.
  - **Near-duplicates**: Headlines that match under the PhraseBank near-duplicate rule (ADR-040) move as one group, so they never fall on two sides of the split.
  - **Overlap between sets**: A "single" headline that matches one in "agree" or "mixed" goes to test.
  - **Conflicting labels**: Titles that appear twice in "single" with different labels are kept, both copies on the same side, and listed in the data card.
  - **No label for "mixed"**: The records hold each company's label and no headline label.
  - **PhraseBank**: The build stops if any headline matches a Financial PhraseBank sentence under the same rule.
- **Reasoning**:
  - Some headlines repeat with only the figures changed. Grouping exact copies alone would let such pairs fall in train and test.
  - "agree" and "mixed" test a model trained on "single", so it must not have trained on their headlines.
  - Choosing between two published labels, or giving a "mixed" headline one label, would mean labelling the data ourselves.
- **Alternatives Rejected**:
  - Removing train copies and only reporting near-duplicates, as for the PhraseBank (ADR-040): Rejected because that kept a split that already had results. This one has none, so the leak can be avoided from the start.
  - Dropping the titles with conflicting labels: Rejected because it would hide a limit of the labels.
  - Repairing the rows that do not parse: They fail because a company name holds an unescaped apostrophe (such as Moody's or Dr Reddy's), which ends the quoted name early; the text itself is readable. Rejected because it would need a parsing rule of our own for a few rows, all of which name several companies, so "single" loses none. They are left out and their ids recorded.

## ADR-047: No Fresh Headline Set
- **Date**: 2026-12-22
- **Decision**: The project collects no fresh Indian headlines. The planned sample of 200 headlines and its two labelling files are dropped. The feeds were opened only to count their headlines, and none was stored. Result table 1 will compare the Financial PhraseBank with SEntFiN only. No model has run on SEntFiN yet, so until then it holds Financial PhraseBank results alone.
- **Reasoning**:
  - The set needed headlines that a script may collect, that may be used to test AI models, and that may be shared in a public repository, from several outlets. The table below gives what each outlet's own pages said on 2026-12-21. None clearly allows all three.
  - BusinessLine came closest. It offers its feeds for non-commercial use, but bars copying and distributing for public purposes, and its `robots.txt` blocks AI crawlers by name (ClaudeBot, Claude-Web, Anthropic-ai, GPTBot, CCBot and Google-Extended). It is also a single outlet.
  - Forbes India and The New Indian Express say nothing about feeds or reuse. Silence is not permission.
- **Consequence**: The results say nothing about headlines newer than SEntFiN's, which are from 2011 to 2015. SEntFiN stays in use because its authors published it under the MIT licence (see `docs/DATA_CARD.md`).
- **SEntFiN's text**: The SEntFiN headlines are The Economic Times' text. The project relies on the authors' published release and collects nothing from The Economic Times' site itself, which is why it uses SEntFiN but collects no fresh set.
- **Later**: A fresh set may be added only with an outlet's written permission.
- **Alternatives Rejected**:
  - Using BusinessLine alone: Rejected for the reasons above.
  - Collecting anyway and keeping the text out of the repository: Rejected because most of these terms restrict the collecting and the use, not only the publishing.
  - Asking outlets for permission now: Not done. It stays open as the only way to add a set later.

Checked on 2026-12-21. Each sentence is quoted from the linked page.

| Outlet | Page | Exact sentence or clause |
| :--- | :--- | :--- |
| BusinessLine | [RSS page](https://www.thehindubusinessline.com/rssfeeds/) | "The Hindu BusinessLine offers RSS feeds for personal and non-commercial use by the user." |
| BusinessLine | [Terms](https://www.thehindubusinessline.com/termsofuse/) | "Users are prohibited from modifying, copying, distributing, transmitting, displaying, publishing, selling, licensing, creating derivative works or using any Content available on or through the Site for commercial or public purposes." |
| BusinessLine | [Terms](https://www.thehindubusinessline.com/termsofuse/) | "The use shall also be subject to non-commercial use and limited to personal or academic dissemination." |
| The Economic Times | [RSS page](https://economictimes.indiatimes.com/rss.cms) | "Users should not download, modify, publish, distribute, resell, aggregate, host, or put these feeds to commercial use without the express consent of Times Internet Ltd." |
| The Economic Times | [Terms](https://economictimes.indiatimes.com/terms-conditions) | "no person or entity may access, copy, extract, scrape, crawl, index, cache, mine or otherwise use the content of this Site, in whole or in part, for the purpose of (a) training, developing, testing or improving any artificial intelligence, machine learning, large language model or similar technology" |
| Mint | [RSS page](https://www.livemint.com/rss) | "These RSS feeds from www.livemint.com are provided solely for the purpose of allowing individuals to view headlines from www.livemint.com within newsreaders for their personal, noncommercial use." |
| Mint | [Terms](https://www.livemint.com/terms-of-use) | "You must not use our content or metadata to train, fine tune, evaluate, benchmark, or improve AI/ML systems without a written licence." |
| Business Standard | [Terms](https://www.business-standard.com/terms-conditions) | Without written consent, users shall not "use the Content for the development of any software program, model, algorithm, or generative AI tool", "or otherwise use, access, or collect the Content, data or information from the Services using automated means". |
| The Hindu | [Terms](https://www.thehindu.com/termsofuse/) | "You will not create registration or use the Content for the development of any software program, including, but not limited to, training a machine learning or artificial intelligence (AI) system." |
| Moneycontrol | [Terms](https://www.moneycontrol.com/cdata/termsofuse.php) | Users shall not "use the information, data, content of the Site in a searchable and/or machine-readable format, including as a database, for any purpose, including creating large language models and/or training of A.I. tools, unless separately and specifically authorized in writing by Moneycontrol.com". |
| Business Today | [Terms](https://specials.indiatoday.com/common/termsandconditions.phtml) | "Not to use any automated systems or means, except for those provided by us, for the selection or downloading of the Content" |
| Financial Express | [Terms](https://www.financialexpress.com/terms-and-conditions/) | Listed among prohibited uses: "Use the Content for training or developing artificial intelligence, machine learning models, or other automated systems." |
| Forbes India | [Disclaimer](https://www.forbesindia.com/disclaimer) | Nothing on feeds or reuse. "Copyright Network18 Media & Investments Limited. All rights reserved." |
| The New Indian Express | [Terms](https://www.newindianexpress.com/terms-of-use) | Nothing on feeds or reuse. "Copyright - newindianexpress.com 2026. All rights reserved." |

## ADR-048: The Owner's Prediction for SEntFiN, Recorded Before Any Run
- **Date**: 2026-12-22
- **Status**: Recorded before any model has run on SEntFiN.
- **Prediction**: Asked for "your prediction for SEntFiN", the owner answered, verbatim: "about 0.65".
- **Reasoning**: A prediction written down after the results could be fitted to them. This one is committed on its own, before any model runs on SEntFiN, and is quoted as given, with nothing added.
- **Alternatives Rejected**:
  - Recording the prediction with the results: Rejected because nothing would then show that it came first.

## ADR-049: Main Comparisons on SEntFiN, Fixed Before Any Run
- **Date**: 2026-12-22
- **Status**: Recorded after ADR-048 and before any model has run on SEntFiN.
- **Decision**: Four results are the main ones. The test set is `sentfin_single_test`, the test split of SEntFiN "single" (ADR-046).
  1. **Drop of `fine_tuned`**: its macro-F1 on the Financial PhraseBank test split minus its macro-F1 on `sentfin_single_test`. Does the model fine-tuned on the PhraseBank hold up on Indian headlines?
  2. **`fine_tuned` vs `tfidf_logreg`**: does the transformer still beat the bag-of-words baseline when both were trained on the PhraseBank (ADR-039, comparison 2) and are tested on SEntFiN?
  3. **`fine_tuned_sentfin` vs `fine_tuned`**: how much of the gap closes when the same base model is fine-tuned on SEntFiN "single" train? (Run after the GPU training.)
  4. **`fine_tuned_sentfin` vs `tfidf_logreg_sentfin`**: ADR-039's comparison 2, with both models trained on SEntFiN "single" train. (Run after the GPU training.)
- **Intervals**: Comparisons 2 to 4 are the macro-F1 difference (first model minus second) on the same headlines, with a 95% paired bootstrap interval (10,000 resamples, seed 42), as in ADR-039. The drop compares two different test sets, so no headline pairs exist: each resample draws the PhraseBank test sentences and the SEntFiN test headlines on their own, with replacement (10,000 resamples, seed 42, 95% percentile interval). A single model's score keeps the interval of ADR-016 (1,000 resamples, seed 42).
- **Exploratory**: Every other pair of models on `sentfin_single_test`, the drop of every other model trained on neither set, and every result on `sentfin_agree` and `sentfin_mixed`.
- **FinBERT**: Contaminated on the Financial PhraseBank only (ADR-015). Its [model card](https://huggingface.co/ProsusAI/finbert) names the Financial PhraseBank as its fine-tuning data and a subset of the Reuters TRC2 corpus as its further pre-training data, and does not mention SEntFiN. So it takes part in the SEntFiN comparisons, as an exploratory model. Its drop is not reported, because its PhraseBank score was measured on its own training data.
- **Models trained on SEntFiN**: `tfidf_logreg_sentfin` (ADR-041's pipeline, fitted on SEntFiN "single" train) and `fine_tuned_sentfin` are scored on the SEntFiN sets only, so they have no drop. The seed of `fine_tuned_sentfin` is chosen on SEntFiN validation macro-F1, never on test.
- **`majority`**: Still always predicts neutral, and the tables say so. In SEntFiN train the most common label is positive (`data/benchmarks/sentfin/metadata.json`), so on SEntFiN it is not the most common class.
- **Reasoning**:
  - As in ADR-039, choosing the comparisons after seeing the results would let the most favourable ones be presented as the findings. Four are fixed; no correction for multiple comparisons is applied to them, and the others are labelled exploratory.
  - The drop answers the project's question for the model the project trained. Comparisons 3 and 4 say whether local data, rather than a different model, closes the gap.
- **Alternatives Rejected**:
  - Repeating all three ADR-039 comparisons as main results on SEntFiN: Rejected because more uncorrected intervals invite reading chance differences as findings. They are reported as exploratory.
  - A paired bootstrap for the drop: Rejected because the two test sets hold different sentences, so there is nothing to pair.
  - Reading the drop from whether the two single-set intervals overlap: Rejected because overlap is not a test of a difference.

## ADR-050: The Ceiling and the Owner's Prediction Are Checked in Prose
- **Date**: 2026-12-23
- **Decision**:
  - A sentence that calls a number the ceiling may hold only the Result Table 2 ceilings, read from `sentfin_decision_accuracy` in `reports/eval/benchmark_results.json`, besides the results of any model it names.
  - A sentence that cites ADR-048 as the prediction may hold only the value ADR-048 records as "about <value>", besides the results of any model it names. The value is accepted in no other sentence. The rule works sentence by sentence.
  - A test replaces each number in the conclusion of `docs/report/REPORT.md` and `docs/report/main.tex`, one at a time, with an impossible value and expects the check to fail for every one.
- **Reasoning**: The prose check in `scripts/check_claims.py` reads a sentence's numbers only when the sentence names a metric and a model with results. The conclusion also cites two numbers that are not model results, the ceiling of Result Table 2 and the owner's prediction (ADR-048), and neither was checked.
- **Left for Phase 5**: The general rule is not widened. Checking every sentence that names a model with results, metric or not, would catch 12 lines today: four VADER compound scores for single example phrases (three in `docs/ERROR_ANALYSIS.md`, one in `docs/EXPLAINABILITY.md`) and eight shares of a model's errors in one category, in "Factual Findings across Failure Modes" (four in `docs/report/REPORT.md`, four in `docs/report/main.tex`).
- **Alternatives Rejected**:
  - Widening the general rule now: Rejected at the owner's request; it would fail on the 12 lines above, which are left for Phase 5.
  - Accepting the prediction anywhere in a paragraph that cites ADR-048: Rejected because a sentence that does not cite ADR-048 could then pass the prediction off as a result.

## ADR-051: The Owner's Faithfulness Predictions, Recorded Before Any Run
- **Date**: 2026-12-23
- **Status**: Recorded before any explainer or faithfulness metric has run on the Financial PhraseBank test split or on SEntFiN single test for this evaluation, and before its main comparisons are fixed.
- **Predictions**: Asked for predictions that each name a model, a method, a set, a metric, and a number or a direction, with a one-line reason, the owner answered, verbatim:

```text
1. fine_tuned, SHAP, PhraseBank test, normalized comprehensiveness: about
   0.6. Reason: SHAP finds important words by deleting them, just as the
   score does, and a PhraseBank sentence usually turns on one or two words
   like "rose" or "loss".
2. fine_tuned, SHAP, SEntFiN single test, normalized comprehensiveness:
   lower than on PhraseBank sentences of 19 words or fewer, by about 0.05.
   Reason: words like "Sensex", "crore", "Rs" and Indian company names are
   unfamiliar to a model trained on Finnish news, so it spreads its decision
   over more words.
3. SEntFiN single test, SHAP, normalized comprehensiveness:
   fine_tuned_sentfin within 0.05 of fine_tuned. Reason: once confidence is
   normalized out, faithfulness depends on how the method fits the model,
   not on which data the model was trained on.
4. SEntFiN single test, averaged over the four models, normalized
   comprehensiveness, best to worst: SHAP > occlusion > IG. Reason: SHAP and
   occlusion both work by deleting words, as the score does, while IG works
   from gradients, which deletion never tests.
```

- **Reasoning**: A prediction written down after the results could be fitted to them. These are committed on their own, before anything runs, and quoted as given, with nothing added.
- **Alternatives Rejected**:
  - Recording the predictions with the results: Rejected because nothing would then show that they came first.

## ADR-052: Main Faithfulness Comparisons, Fixed Before Any Run
- **Date**: 2026-12-23
- **Status**: Recorded after ADR-051 and before any explainer or faithfulness metric has run on either test set for this evaluation.
- **Metric**: Normalized comprehensiveness: each explainer explains the probability of the label the model predicts for the whole headline, every word is deleted in the order the explanation ranks them (most important first), and the area over that curve is normalized by the worst and best possible deletion orders for that headline and model (Edin et al., arXiv:2408.08137). 0 is the worst order and 1 the best. The models are `roberta`, `finbert`, `fine_tuned` and `fine_tuned_sentfin`; the methods are occlusion, Integrated Gradients (IG) and SHAP.
- **Decision**: Six results are the main ones.
  1. On SEntFiN single test, averaged over the four models: SHAP − IG.
  2. On SEntFiN single test, averaged over the four models: occlusion − IG.
  3. On SEntFiN single test, averaged over the four models: occlusion − SHAP.
  4. For `fine_tuned`, occlusion: its score on the Financial PhraseBank test sentences of 19 words or fewer minus its score on SEntFiN single test.
  5. The same for IG.
  6. The same for SHAP.
- **Averaging over the four models**: The mean over every (headline, model) pair the metric is defined for. A headline whose two bounds are equal for a model is left out for that model only, and the count of such headlines is reported.
- **Intervals**: Comparisons 1 to 3 are paired: each resample draws SEntFiN single test headlines with replacement, and each drawn headline brings its values for all four models and all three methods (10,000 resamples, seed 42, 95% percentile interval, as in ADR-039). Comparisons 4 to 6 compare two different sets of sentences, so nothing can be paired: each resample draws the short PhraseBank sentences and the SEntFiN headlines on their own, with replacement (10,000 resamples, seed 42, 95% percentile interval), as ADR-049 did for the drop. A single mean in result table 3 keeps the interval of ADR-016 (1,000 resamples, seed 42).
- **Short sentences**: "19 words or fewer" counts words separated by spaces, which gives 146 sentences of the PhraseBank test split; 19 is the longest SEntFiN single test headline counted the same way. Comparing on these sentences keeps length out of comparisons 4 to 6.
- **Reading the results**: A main difference is reported as a difference only when its interval excludes zero. That a ranking of methods holds from one set to the other is never concluded from two sets of intervals that look alike; ADR-049 rejected reading a difference from overlapping intervals.
- **Exploratory**: Everything else, including the method differences on the Financial PhraseBank test split, every result for a single model other than comparisons 4 to 6, normalized sufficiency, each method against random word orders, and the difference between `fine_tuned_sentfin` and `fine_tuned`.
- **The predictions (ADR-051)**: Prediction 2 is read against comparison 6 and prediction 4 against comparisons 1 to 3. Predictions 1 and 3 name exploratory results.
- **Reasoning**:
  - As in ADR-039 and ADR-049, choosing the comparisons after seeing the results would let the most favourable ones be presented as the findings. Six are fixed; no correction for multiple comparisons is applied to them, and the others are labelled exploratory.
  - Comparisons 1 to 3 ask which method can be trusted on Indian headlines. Normalization puts every headline and model on the same scale, so the four models can be averaged.
  - Comparisons 4 to 6 ask whether each method holds up when the model trained on the PhraseBank meets Indian headlines, with length held out.
- **Alternatives Rejected**:
  - The three method differences on both sets as main results (six in all), as first proposed: Rejected by the owner. The differences on the PhraseBank test split are exploratory.
  - Using every PhraseBank test sentence in comparisons 4 to 6: Rejected because the PhraseBank sentences are about twice as long, so a difference could come from length alone.

## ADR-053: Explanations of the Predicted Label
- **Date**: 2026-12-23
- **Decision**: Every explainer takes `target`, `"score"` (the default) or `"predicted"`, from `news_sentiment.explain.target`.
  - `"score"` is unchanged: P(positive) − P(negative), the empty text 0.0, weights rounded to 4 decimals. The API, the cache and the website use only this target.
  - `"predicted"` explains the probability of the label the model predicts for the whole text. The label stays fixed while words are deleted, even where the shorter text would be given another label.
  - Under `"predicted"`, the empty text left by deleting every word is scored by the model itself, which reads only its special tokens. Its weights are signed and not rounded.
  - Integrated Gradients integrates the sum of the probabilities of every output class that `HFTransformerModel.predict` counts as that label (`class_indices`), so the explained number is the one the model reports.
  - `explain_detailed` refuses `"predicted"` with the cache on.
- **Reasoning**:
  - Most Financial PhraseBank test sentences are neutral, and for a neutral prediction P(positive) − P(negative) is close to 0, so its weights say little about why the model chose neutral.
  - Scoring the empty text with the model, rather than a constant, keeps every deletion curve on one function: the last step of a curve, and the empty coalition of SHAP, is what the model really outputs.
  - The weights become probabilities, often below 1e-4. Rounding them would tie words that a faithfulness metric has to put in order.
  - The cache is keyed by article, model, version and method, not target. A predicted-label explanation stored there would be served to the website as a score explanation.
- **Alternatives Rejected**:
  - Replacing the score target: Rejected because the website shows score explanations, and the owner asked to keep them.
  - Re-predicting the label for each shortened text: Rejected because each step would then explain a different number.
  - A fixed value for the empty text, such as 1/3: Rejected for the reason above; the deletion metric compares against what the model outputs.

## ADR-054: Normalized AOPC at Word Level, by Deletion
- **Date**: 2026-12-23
- **Decision**: `news_sentiment.explain.naopc` implements normalized AOPC (Edin et al., ACL 2025, arXiv:2408.08137), written for this project rather than taken from the authors' `aopc` package.
  - **Words**: The players are the words of `tokenize_with_spans`, which counts each punctuation mark as a word, as every explainer does. Every word is deleted, not only the top five.
  - **Deletion**: A deleted word is removed with `rebuild_text` (ADR-033), and deleting every word leaves the empty text, which the model scores (ADR-053). Edin et al. replace words with the mask token instead.
  - **AOPC**: Edin et al.'s eq. 1, the mean over the N deletion steps of the signed drop f(headline) − f(headline without the first k words), with no absolute value.
  - **Orders**: Comprehensiveness deletes the highest signed weight first, and sufficiency the lowest first (rank(−e), eq. 3). Ties go by word position.
  - **Normalization**: (AOPC − lower) / (upper − lower), with the lowest and highest AOPC of any order for that headline and model. The same bounds serve both metrics, as in the paper.
  - **Equal bounds**: Bounds closer than 1e-9 are equal up to float rounding. The headline is then left out for that model, and counted.
  - **Out of bounds**: An AOPC outside its bounds raises an error instead of being clipped, because it can only mean the bounds are wrong.
  - **Caching**: `DeletionGame` scores each distinct text once per headline and model, so the orders of the three methods, the random orders and the bound search share their model calls.
- **Reasoning**:
  - The owner asked for deletion. Every explainer here already deletes words with one rule, so the metric tests the explanations on the same kind of input they were built from. Limit 1 of the write-up says what that means for occlusion and SHAP.
  - The signed drop is the paper's definition. With an absolute value, an order that pushed the model towards its predicted label would score as if it pulled it away.
  - The authors' package needs older versions of `torch` and `transformers` than this project uses, so it is not added (owner's instruction).
- **Alternatives Rejected**:
  - The mask token: Rejected because the owner asked for deletion, and a mask token is itself a word the model has to read.
  - Clipping normalized values to [0, 1]: Rejected because it would hide a wrong bound.

## ADR-055: The Bounds of Normalized AOPC: Beam Search, Checked Against an Exact Search
- **Date**: 2026-12-23
- **Status**: Partly superseded by ADR-063. The exact bounds now normalize every headline of 12 words or fewer, and the beam is used above that, so "One search everywhere" no longer holds and ADR-063 takes the first alternative rejected below. The beam size is 10, the fallback of the rule ADR-063 records. The searches, the check on 10 words or fewer and the widening stay; the score difference is taken the other way (ADR-063).
- **Decision**: `news_sentiment.explain.naopc_bounds` finds the lowest and highest AOPC of any deletion order for one headline and model.
  - **Beam search**: Edin et al.'s Algorithm 1, run once per bound, with one batch of model calls per deletion step. Two orders that reach the same set of deleted words have the same future, so the beam keeps only the better of them and holds that many distinct sets. Ties go to the earliest order.
  - **Exact search**: Dynamic programming over all 2^N sets of words. It is exact because AOPC depends only on the chain of deleted sets. It is limited to 12 words.
  - **The check**: On every evaluated headline of 10 words or fewer, the beam's bounds are compared with the exact ones for each model. The check passes if every bound is within 0.01, in AOPC units. The largest difference this makes to a normalized score is reported next to it.
  - **Beam size**: Chosen on validation headlines against the exact search, never on test, and recorded with the runtime estimate.
  - **Widening**: The bounds that normalize a headline are the beam's bounds widened to cover the AOPC of every order evaluated for that headline and model: the three methods' orders and the random orders. Each of these is a real order, so the true bounds cover it. How often a bound widened, and the largest change, are reported.
  - **One search everywhere**: Every headline is normalized with these widened beam bounds, short ones included. The exact search is only the check.
- **Reasoning**:
  - The exact search needs about 2^N model calls, and a PhraseBank test sentence can be several times longer than the 12-word limit. The beam needs about B·N² calls per bound.
  - Keeping one entry per set cannot lose the best chain, since a set's future does not depend on how it was reached. It frees beam room that Edin et al.'s version can spend on duplicate sets.
  - Widening the bounds keeps every normalized score between 0 and 1 without clipping. It also only moves the beam's bounds towards the true ones.
  - Checking the bounds in AOPC units is what "the beam matches the exact search" means. A normalized score divides by the width of the bounds, so on a headline where every order scores almost alike, a tiny error in a bound becomes a large one in the score. That is why the score difference is reported but not used as the test.
- **Alternatives Rejected**:
  - The exact bounds on short headlines and the beam on long ones: Rejected because two searches would then be compared across sets of different lengths.
  - Choosing the beam size on the test split: Rejected because nothing is tuned on test.

## ADR-056: The Random Baseline of Normalized AOPC
- **Date**: 2026-12-23
- **Decision**: Each headline gets 10 random word orders, order j seeded with the string `42:<set>:<headline id>:j`. Comprehensiveness deletes each order front first, and sufficiency back first, as rank(−e) would for a random ranking e. The baseline's score for a headline is the mean normalized score of its 10 orders.
- **Reasoning**:
  - The orders depend on the headline alone, so every model and method is compared with the same random orders.
  - A seed per order, rather than one generator shared by every headline, means that adding, removing or reordering headlines leaves every other headline's orders unchanged. `random.Random` hashes a string seed with SHA-512, so the orders are the same on every machine.
- **Alternatives Rejected**:
  - One seed for the whole run: Rejected for the reason above, since the 200-headline sample and a full run would then give the same headline different orders.

## ADR-057: The Faithfulness Sets, the Sample and Its Weights
- **Date**: 2026-12-23
- **Decision**: `news_sentiment.evaluation.faithfulness` evaluates the four models on two sets and reports three.
  - **The sets**: The Financial PhraseBank test split and SEntFiN single test, plus the PhraseBank sentences no longer than the longest SEntFiN single test headline. Words are counted by spaces, and the limit is computed from the SEntFiN file, not typed in. The third set is part of the first and costs no extra model calls.
  - **The sample**: If ADR-052's sample is used, it keeps every short PhraseBank sentence and draws the rest of its PhraseBank headlines from the longer sentences with `random.Random(42).sample`. SEntFiN's headlines are drawn the same way from SEntFiN single test.
  - **Weights**: In the sample, a PhraseBank mean is the mean over the short sentences and the mean over the long ones, weighted by each group's share of the whole test split. Bootstrap resamples are drawn within each group. The short set and SEntFiN are unweighted. A full run has one group per set.
  - **One cache per headline**: `CachedModel` keeps one prediction per text while a headline is evaluated, so the explainers, the orders and the beam never score the same text twice. It holds nothing between headlines.
  - **No approximation**: An explainer that falls back to occlusion stops the run, as before (ADR-023).
- **Reasoning**:
  - The sample has every short sentence and only some of the long ones, so an unweighted mean over it would describe a split made mostly of short sentences. Weighting each group by its real share makes the PhraseBank column an estimate for the whole split. The owner approved this.
  - Computing the length limit from the data means a changed SEntFiN file cannot leave a stale 19 behind.
- **Alternatives Rejected**:
  - An unweighted PhraseBank mean over the sample: Rejected for the reason above.
  - Counting length in the metric's own words, which also count punctuation: Rejected because ADR-052 fixed the rule in words separated by spaces before any run.

## ADR-058: The Faithfulness Run Saves Each Headline and Resumes
- **Date**: 2026-12-23
- **Decision**: `scripts/faithfulness.py` is rewritten for the normalized AOPC evaluation.
  - **Checkpoints**: One file per model and set, written again after every headline. A temporary file is written in full and then renamed over the old one, so a crash mid-write leaves the old file whole. The checkpoints live outside `reports/` (by default in `.checkpoints/faithfulness/`, which git ignores); the notebook can put them on Google Drive.
  - **Resume**: A rerun keeps every saved headline and evaluates only the rest. A checkpoint is resumed only if its fingerprint matches: the git commit, the model and its version, the set, its file's SHA-256, the headline ids, the settings and the library versions. Any other checkpoint stops the run with the fields that differ, unless `--restart` is given.
  - **Resume in the notebook**: Each Colab session clones `main` and installs the libraries again, which could change the commit or a library version and so refuse every checkpoint. `notebooks/03_faithfulness.ipynb` therefore keeps the commit and the library versions of its first session in Drive, next to the checkpoints.
    - A later session checks out that commit and installs those versions.
    - If Colab's torch has changed, the notebook stops and says so, rather than start the run again.
    - It stops at the first command that fails, and it passes the reason a fine-tuned model was ruled out (`--not-run`) to every step, so the results record that reason.
  - **Reports**: Only a finished model and set is copied to `reports/explainability/headlines/`. `faithfulness_results.json` lists those files with the run's provenance, its settings, the sets and every model that did not run, with its reason. A run that evaluates no model writes nothing, so an empty summary never replaces a real one. Files of an earlier run that are not part of this one are removed from `reports/explainability/headlines/`.
  - **Not run**: Before a model starts, each method explains one of its headlines. If any falls back to an approximation, the model is recorded as not run with that reason (ADR-023). A model that fails during the run stops the run, and its checkpoints keep what was done.
  - **Three checks**: They run instead of the evaluation and write only to the path they are given, never to `reports/`.
    - `--estimate-runtime` times a seeded draw of validation headlines and scales the time by squared word counts to the test sets. Its output says it is an estimate.
    - `--beam-check` compares beam sizes with the exact search on validation headlines short enough for it.
    - `--compare-to` reruns the first headlines of a saved run with the saved settings and lists every value that differs by more than `--tolerance`.
  - **Removed**: The old VADER evaluation, its case study and its database caching exercise are removed. The script no longer writes `docs/EXPLAINABILITY.md`; that file is given generated sections instead (a later ADR).
- **Reasoning**:
  - The owner asked that a Colab disconnect lose nothing. Saving after every headline loses at most the one being evaluated, and the fingerprint means resumed results always come from the same code, weights and data.
  - Timing and choosing the beam on validation headlines keeps the test sets for the results only.
  - The caching exercise wrote to the database as a side effect of an evaluation script. Caching has its own tests.
- **Alternatives Rejected**:
  - Saving only when a model and set is finished: Rejected because a disconnect late in a long set would lose all of that set's headlines.
  - Resuming any checkpoint with the same name: Rejected because results from two commits or two models could be mixed without anyone knowing.

## ADR-059: How the Faithfulness Results Are Computed
- **Date**: 2026-12-24
- **Decision**: `news_sentiment.evaluation.faithfulness_stats.summarize` computes every faithfulness result from the headline files alone. `scripts/faithfulness.py` stores the results in `faithfulness_results.json`; with `--summarize-only` it recomputes them from `reports/` without loading a model.
  - **Unit**: The unit of resampling is a headline. For a mean over the four models, each drawn headline brings its values for every model it is defined for, as ADR-052 fixed for comparisons 1 to 3. The same rule applies to every pooled mean.
  - **Scores**: Each model, and the four averaged, gets a mean of normalized comprehensiveness and sufficiency per method, random orders included, on each of the three sets. Intervals use 1,000 resamples (ADR-016).
  - **Comparisons**: All use 10,000 resamples, seed 42 and 95% percentile intervals.
    - Methods are compared paired by headline: the three pairs of ADR-052, and each method against random orders.
    - The short PhraseBank sentences are compared with SEntFiN, each set resampled on its own.
    - `fine_tuned_sentfin` is compared with `fine_tuned`, paired by headline.
    - Each comparison is computed for every model, the four averaged, every set and both metrics. The six of ADR-052 are labelled `main_1` to `main_6`; every other is labelled exploratory. A main comparison whose model or method did not run is listed without a value, so its absence shows.
  - **Strata**: In a stratified sample every mean is weighted by stratum share and every resample draws within each stratum (ADR-057).
  - **Interval flag**: Whether an interval excludes zero is stored with each comparison, so the documents need not judge it by eye. Per ADR-052, only a main comparison whose interval excludes zero is reported as a difference.
  - **Checks**: The results also count the headlines left out because their bounds are equal, per model and set. They count the bounds widened by an order scored outside the beam, with the largest widening. And they compare the beam with the exact search on every headline of 10 words or fewer, against the 0.01 tolerance; `passed` is true only if no headline exceeds it.
  - **Convention**: The intervals follow `metrics.py`: `random.Random(42)`, `rng.choices`, and the order statistics at `int(alpha * B)` and `int((1 - alpha) * B) - 1`.
- **Reasoning**:
  - Recomputing from `reports/` alone lets anyone check the results without a GPU.
  - Fixing the exploratory comparisons in code, before the run, means none is added after seeing which looks best. They are reported in full and labelled.
- **Alternatives Rejected**:
  - Drawing (headline, model) pairs on their own for the four-model means: Rejected because the four values of one headline are not independent, so the intervals would be too narrow.

## ADR-060: The Worked Example of Normalized AOPC
- **Date**: 2026-12-24
- **Decision**: The run records one worked example for `docs/EXPLAINABILITY.md`.
  - **What**: It explains `fine_tuned` with occlusion on the shortest SEntFiN single test headline of the run whose bounds differ, ties broken by the lowest id. "Shortest" counts the metric's words.
  - **What it holds**: Each word and its weight, the deletion order, the text and the probability of the predicted label after each deletion, the AOPC, the bounds, the best and worst orders the beam found, and the normalized score.
  - **Consistency**: Its bounds are those of the headline's record, so its normalized score equals the one the results use.
  - **Where**: It is stored under `worked_example` in `faithfulness_results.json`, so every number of the example reaches the documents from `reports/`.
- **Reasoning**:
  - A short headline can be followed step by step.
  - Choosing it by length alone, fixed before the run, means it is not picked for a flattering score.
  - Occlusion's weights are the easiest to check by hand: each is the change in probability when that word alone is deleted.
- **Alternatives Rejected**:
  - A headline chosen by hand after the run: Rejected, for the reason above.
  - An invented headline: Rejected because the project never invents headlines.

## ADR-061: Where the Run Goes, and When It Uses the Sample of 200
- **Date**: 2026-12-24
- **Decision**: The evaluation runs in `notebooks/03_faithfulness.ipynb` on a GPU. Whether it uses every headline or the sample of 200 per set is decided on the GPU, by a rule fixed here.
  - **The Mac timing**: `scripts/faithfulness.py --estimate-runtime` timed `ESTIMATE_HEADLINES` validation headlines per set for each of the four models, on this Mac's CPU (Apple M2, 8 GB), at commit 5bd32b4, before ADR-063 changed the bounds.
  - **The Mac estimate**: Scaled to the test sets by squared word counts, both the whole run and the sample of 200 per set came out far over the hour the owner allowed for a run on this Mac, so the run goes to the notebook.
  - **No numbers here**: That estimate file is not in `reports/`, so none of its numbers is given here. The command above writes it again. The notebook's estimate on the T4 is copied to `reports/explainability/runtime_estimate.json`.
  - **Why the GPU decides**: The owner's rule is to use the sample "if the full run is over 3h on a T4". A Mac timing cannot say that without assuming how much faster a T4 is, and the assumed factor would decide the outcome.
  - **The rule, applied by the script**: The notebook first runs `--estimate-runtime` on the GPU, again on validation headlines, and keeps the file with the checkpoints. The run then passes `--sample-size auto --from-estimate` that file.
    - The script uses every headline if the estimated full run is at most 3 hours, and the fixed sample of 200 per set (seed 42, ADR-057) otherwise.
    - It refuses an estimate measured on anything but a T4, made with other settings, or missing a model of the run. The rule is never applied to a guess.
    - It records the rule, the estimated hours and the device in the run's settings, and copies the estimate to `reports/explainability/runtime_estimate.json` with its provenance.
  - **Resume**: A rerun after a disconnect reads the same estimate file, so it makes the same choice and its checkpoints still match.
  - **The default**: `--sample-size auto` is the script's default and `make explain`'s, so no run uses the sample of 200, or every headline, without the rule unless it is told to. Without an estimate, the run stops and says so.
  - **A partial run**: A run of only the first headlines of each set (`--limit-per-set`) tests the code. Its captions say so, and `scripts/check_claims.py` refuses it in `reports/`.
- **Reasoning**:
  - The rule is the owner's, unchanged. Measuring it on the T4 it names, with validation headlines and before any test headline runs, keeps it free of guesses and of the test sets.
  - The estimate scales by squared word counts because, above the limit of the exact search (ADR-063), the beam search scores about beam size × words² texts per headline. The exact search on short headlines does not grow that way, and long headlines also cost more per text, so the estimate is an approximation, and labelled as one.
- **Alternatives Rejected**:
  - Deciding now from the Mac timing and an assumed T4 speed-up: Rejected because the assumed factor would decide the outcome.
  - Always running the sample: Rejected because the owner's rule asks for every headline when a T4 can do it in 3 hours.

## ADR-062: The Website and the Old Faithfulness Figures
- **Date**: 2026-12-24
- **Decision**: The "% Faithful" figure is removed: from the API's `ModelExplainabilityMetrics` (`pct_faithful`), from the frontend's types and test data, and from every document.
  - **The old run stays until it is replaced**: `reports/` is not edited by hand, so the old VADER run stays in `reports/explainability/faithfulness_results.json` until the new run replaces it. Until then the documents say that the evaluation of ADR-052 has not been run, and none of that file's numbers is shown in them.
  - **The old report goes with it**: The old script also wrote `reports/explainability/explainability_report.md`, with the "Faithful (%)" column. Nothing writes that file now, so `scripts/faithfulness.py` removes it at the end of a run, rather than leave the old figures in `reports/`.
  - **The website's gain line**: The results page shows "Faithfulness gain" from `deletion_aopc_gain` while that file holds the old run. The new file has no such entry, so the line will then be empty for every model.
  - **The website's wording**: A model with no entry now reads "The score explanations shown on this site have not been evaluated." instead of "No explanation evaluation stored.".
- **Reasoning**:
  - The owner asked for the figure to go everywhere. It was the share of the 60 PhraseBank test sentences on which VADER's deletion gain was positive, a figure the new metric replaces.
  - The new results explain the probability of the predicted label (ADR-053), while the website explains the signed score. Showing a normalized AOPC next to a score explanation would describe something the page does not show.
  - The old wording would become false once the new run is stored, because an evaluation would then exist, just not of the website's explanations. The new wording is true before and after.
- **Alternatives Rejected**:
  - Showing normalized comprehensiveness on the website: Rejected for now, for the reason above. It would need the website to show predicted-label explanations, a change the owner has not asked for.

## ADR-063: Exact Bounds up to 12 Words, a Beam of Width 10 Above
- **Date**: 2026-12-24
- **The check on validation**: The rule fixed before the check: take the smallest width of 1, 2, 5 and 10 that, for every model, comes within 0.01 of the exact bounds on validation headlines of 10 words or fewer (50 drawn per set) and within 0.01 of the width-10 beam on 5 longer validation headlines per set; if none does, take 10. `scripts/faithfulness.py --beam-check` ran it on the Mac at commit 9892dad, on the validation splits only.
  - **No width passed**: On that run no width passed for every model, so the rule gives width 10.
  - **Where the numbers will be**: The output of that run is not in `reports/`, which PR A leaves unchanged, so none of its numbers is given here. The notebook reruns the same check on the GPU into `reports/explainability/beam_check_val.json`, and its numbers can be cited from there.
  - **The T4 rerun is only reported**: The width stays 10 whatever the notebook's rerun of this check shows. ADR-063 fixed it before the run, and the owner decided on 2026-12-24 that a different outcome on the T4 does not reopen it.
  - **What the T4 rerun showed**: The notebook reran the check on the T4 at commit b26cc69, into `reports/explainability/beam_check_val.json`. There too no width passed for every model, so the rule gives width 10 as well.
  - **Why a beam misses**: The probability can barely move for most sets of deleted words and fall only once a particular group of words is gone. A narrow beam then has nothing to follow in its first steps. `GroupModel` in `tests/faithfulness_fakes.py` is built that way, and a beam of width 2 misses its exact bound (`tests/test_faithfulness_eval.py`). A wider beam scores more texts per headline (ADR-055), and on the longest PhraseBank sentences one wide enough to try most sets of words would not fit the T4 budget of ADR-061.
- **Decision**: The owner chose this after seeing the check.
  - **Bounds**: Exact bounds normalize every headline of 12 words or fewer (`EXACT_BOUNDS_WORDS`, the limit of the exact search in ADR-055). Above that, the beam of width 10 (`BEAM_SIZE`) finds them, and the outputs and documents call those bounds unverified. Each record says which it used (`bounds.source`).
  - **The check stays and is reported**: The beam still runs on headlines of 10 words or fewer, only to be checked against the exact bounds. The results give its gaps per model and set, and call the check failed whenever a gap exceeds 0.01.
  - **Orders already scored move the bounds**: Every bound moves out to the lowest and highest AOPC of the orders scored for that headline and model: both orders of each method, and the 10 random orders in both directions. ADR-055 already did this. Each record now keeps those two values (`seen_lower`, `seen_upper`).
    - The results count how often this moved a beam bound, per model and set. An exact bound cannot move, so one that did is counted apart.
    - Every normalized score stays between 0 and 1.
  - **What the beam would have done**: The score difference of ADR-055 is now taken the other way. On the headlines where both searches ran, it is how far a score would have moved had the beam's bounds, moved out to the orders scored, normalized it instead of the exact ones.
  - **An exploratory check**: Main comparisons 4 to 6 are run again on the headlines with exact bounds only, in both sets. Each set's share of headlines with exact bounds is shown next to Table 3, weighted by stratum as the scores are.
  - **The runtime estimate**: The estimate of ADR-061 scales the time with words squared, which does not model the exact search on headlines of 11 and 12 words. It stays an approximation and is labelled as one. `--sample-size auto` refuses an estimate made without this setting.
- **Limit**: Beam bounds above 12 words are unverified.
  - **The range can only be too narrow**: A beam bound is reached by a real order, so it lies inside the true range.
  - **What that does to a score**: Too narrow a range stretches the normalized scores of that headline, but keeps the sign of a difference between two methods on it, since both are divided by the same range.
  - **What it does to a mean**: A mean over headlines can still move, because a headline whose range is too narrow counts for more in it.
- **Alternatives Rejected**:
  - **Width 10 for every headline**: Rejected. Scores on the headlines where the beam misses could be far off, and the check would fail with nothing done about it.
  - **A much wider beam**: Rejected. It would cost many times the runtime and would still be unverified on long headlines.

## ADR-064: Faithfulness Numbers in Prose Are Checked against the Normalized AOPC Results
- **Date**: 2026-12-24
- **Decision**:
  - **What the check reads**: The number check in `scripts/check_claims.py` reads the normalized AOPC results of `reports/explainability/faithfulness_results.json`, per model:
    - its scores;
    - the comparisons it is part of (both models, for a comparison between two);
    - its excluded headlines, its beam check and its bounds moved out to the orders already scored;
    - the worked example, for the example's model;
    - the error of Integrated Gradients' sum, where IG ran (ADR-066).
  - **The averages over the models**: They count as one more name, `pooled`, which a text gives as "averaged over the four models" or "pooled", as Table 3 labels them.
  - **Random orders**: They count as a method, so a table row may name them only for a model with random-order scores.
  - **Metric words**: Comprehensiveness and sufficiency are metric words, so a sentence that names one of them and a model with results is checked.
  - **The bounds**: A sentence about the exact bounds or the beam may hold the tolerance fixed in ADR-059 and the numbers of the checks of the bounds: the beam check, the share of exact bounds, the bounds moved out and the worked example. It is checked even when it names no model.
  - **The beam check on validation**: Such a sentence may also hold the summary of `reports/explainability/beam_check_val.json` (ADR-063) once the notebook's run is there: its settings, and per model the headlines checked and, per width, the largest gap and the count over the tolerance. It may not hold one headline's own gap, which only the file's records give.
  - **The predictions**: A sentence that cites ADR-051 as the prediction, and every line of ADR-051 itself, may hold the values quoted in ADR-051's text block, besides the results of any model it names. As in ADR-050, no other sentence may hold them.
  - **The old run**: The old VADER run of the deletion gain is no longer read, nor its list of models not run (ADR-062).
  - **Section numbers**: The number of a section, as in "Section 7.2", is not read as a result.
  - **The impossible-value test**: The test of ADR-050, which replaces each number with an impossible value, now also covers three texts, outside their generated sections:
    - Section 7 of `docs/report/REPORT.md`;
    - Section 7 of `docs/report/main.tex`;
    - `docs/EXPLAINABILITY.md`.
    The marker check regenerates the generated sections from reports/.
- **Reasoning**:
  - The check read only the old schema of the results file. Once the normalized AOPC results exist, every number in the generated faithfulness sections would have failed the check, and a faithfulness number typed into prose would have gone unchecked.
  - The predictions and the tolerance are not results, the same case ADR-050 settled for the ceiling and ADR-048.
- **Alternatives Rejected**:
  - **Accepting the numbers of the checks of the bounds in any sentence**: Rejected for the reason ADR-050 gave for the prediction: a sentence could pass them off as a model's score.
  - **Accepting the predictions in all of DECISIONS.md**: Rejected because a later ADR could then state a prediction as a result.

## ADR-065: SHAP and Integrated Gradients Are Labelled as Approximations
- **Date**: 2026-12-24
- **Decision**:
  - **What is approximated**:
    - SHAP's values are estimated from sampled permutations (shap's Permutation explainer, fixed seed, within max(500, 2N + 1) model calls for N words). Only their sum is exact.
    - Integrated Gradients' integral is a sum over 50 steps. The error of that sum is measured per headline and model (ADR-066).
  - **Where the label is**:
    - the explainers' docstrings;
    - `docs/EXPLAINABILITY.md` Section 3, `docs/report/REPORT.md` Section 7.1 and `docs/report/main.tex`;
    - the results file, under `approximations`, for each method of the run;
    - every caption of Table 3, which reads that field.
  - **Not `is_approximation`**: That flag marks a fallback to occlusion (ADR-023), and a model whose explainer falls back is not run (ADR-058). Setting it for SHAP and Integrated Gradients would rule out every model.
  - **The website**: Its explanations come from the same explainers, and its API responses do not carry this label. This evaluation leaves the API unchanged.
- **Reasoning**:
  - AGENT.md rule 3 asks that an approximation be labelled in code, outputs and docs. The earlier text called SHAP's values Shapley values, as if exact.
  - A label stored in the results file goes with the numbers wherever they are shown, so no caption can omit it.
- **Alternatives Rejected**:
  - **More SHAP permutations or IG steps instead of a label**: Rejected. Both would still be estimates, and either would change the runtime that ADR-061 measures.

## ADR-066: The Error of Integrated Gradients' Sum, per Headline and Model
- **Date**: 2026-12-24
- **Status**: Recorded before any model has run on the test sets for this evaluation.
- **Decision**:
  - **What is measured**: For each headline and model, the sum S of IG's weights against the two ends of the path it integrates along.
    - `endpoint_gap` is F(headline) − F(start). The path starts at the baseline's word embeddings (special tokens kept, `<pad>` for every other piece) at the headline's own positions, as each step of the path runs. The explainer scores that start with one more forward pass.
    - `sum_error` is S − `endpoint_gap`: the error of the sum over 50 steps.
    - `relative_error` is |`sum_error`| / |`endpoint_gap`|. It is undefined when the two ends score alike (a gap below `IG_GAP_TOLERANCE`), and such headlines are counted.
    - Each record keeps all three under `ig_sum`.
  - **The same measurement for all four models**: It feeds the model the baseline's word embeddings, so it works alike for FinBERT, a BERT, and for the three RoBERTa models. Captum's convergence delta is used for none of them.
  - **Why not Captum's convergence delta**: Captum scores the baseline from its token ids. RoBERTa computes position ids from the token ids and gives `<pad>` the padding position, so that is not the start of the path. The delta then holds the difference between the two baselines as well as the error of the sum, and as a relative error it could put RoBERTa headlines above the limit for a reason unrelated to the steps.
  - **IG's weights are not affected; only the check was wrong**: The weights integrate along the intended path. `test_ig_weights_follow_their_path_and_only_captums_check_scored_another_baseline` (`tests/test_explain_target.py`) checks this on a tiny RoBERTa and a tiny BERT:
    - on both, the weights sum to F(headline) − F(start of the path);
    - scoring the `<pad>` ids moves RoBERTa's baseline by more than 0.01, and BERT's by less than 1e-6.
    So Captum's check was wrong on RoBERTa and right on BERT, and the weights are those intended on both. The completeness test that used Captum's delta as its tolerance now uses a fixed one (ADR-035).
  - **Reported, as exploratory**: Per model and set:
    - the median relative error;
    - the share of headlines above 5% (`IG_ERROR_LIMIT`);
    - the count of headlines where it is undefined.
    The median and the share are weighted by stratum like Table 3 (ADR-057). They are shown after the main comparisons in REPORT.md, `docs/EXPLAINABILITY.md` and main.tex.
  - **The claims check**: The numbers count as the model's results, and "sum error" is a metric word, so a sentence that gives one with a model is checked (ADR-064).
- **Reasoning**:
  - Main comparisons 1 and 2 involve IG. If IG scores low, a reader must be able to tell a weak method from too few steps, and a large error of the sum points to the steps.
  - The limit and the summary are the owner's. The weighting follows every other number about a set.
- **Alternatives Rejected**:
  - **Captum's convergence delta**: Rejected for the reason above.
  - **Pinning RoBERTa's position ids so that Captum's delta measures the path**: Rejected because it needs the position rule of each architecture. Scoring the start of the path from its embeddings works for all four models.
  - **More steps where the error is large**: Rejected because the steps are fixed before the run and set its runtime (ADR-061). The error is reported instead.

## ADR-067: The Set Named in the Records of the Two Validation Checks
- **Date**: 2026-12-25
- **Status**: Applies to `reports/explainability/beam_check_val.json` and `reports/explainability/runtime_estimate.json` as the T4 run at commit b26cc69 wrote them.
- **Problem**: The beam check (ADR-063) and the runtime estimate (ADR-061) load the validation splits under the test sets' keys. So in those two files, each record of a validation headline names `financial_phrasebank_test` or `sentfin_single_test` as its set.
  - **Only the name is wrong**: The provenance of both files names the validation files, with their SHA-256. Every id in their records is in a validation file and in no test file, since the splits share no id. No test headline was timed or checked.
- **Decision**:
  - **The script**: From commit d6ffb58, those records name the validation split, `financial_phrasebank_val` or `sentfin_single_val`, the names their provenance uses (`test_records_of_validation_headlines_name_their_validation_split`).
  - **The two files**: They stay as the run wrote them, because `reports/` is not edited by hand. In them, a record's set is the test set whose validation split the headline came from.
- **Reasoning**:
  - The runtime estimate cannot be rerun: the run chose its sample size from that estimate, and the results file records it (ADR-061). The beam check could be rerun on a T4, but that would change only the names.
- **Alternatives Rejected**:
  - **Relabelling the records with a script**: Rejected because it would change a run's output after the fact.

## ADR-068: A Static Demo on GitHub Pages Replaces the Nightly Collection
- **Date**: 2026-12-25
- **Status**: Replaces the old Phase 4 plan, which collected news every night and served it through the API.
- **Decision**:
  - **The site**: The public demo is a static site on GitHub Pages. It shows the study's headlines and results from JSON that a script generates from `reports/` and `data/`. It reads no API.
  - **Try a headline**: The page runs DistilRoBERTa fine-tuned on SEntFiN in the visitor's browser, exported to ONNX and quantized to int8, from a public Hugging Face repository that holds only that model.
  - **No collection**: Nothing collects news. `.github/workflows/scheduled_collection.yml` is deleted.
  - **The backend stays**: The API, the database and the collectors keep their code and tests and still run locally. Nothing deploys them.
- **Reasoning**:
  - No outlet's terms allow the nightly collection (ADR-047).
  - The owner noted that a free server host would sleep and cap memory, so the demo would be slow or would fail.
  - A static site needs no server and no paid account.
  - **The scheduled workflow**: It calls `/api/v1/jobs/collect-and-analyze` at the URL in the `API_BASE_URL` secret. The endpoint exists in the backend code, but no API is deployed. Every scheduled run up to 2026-12-24 failed at the step "Validate API_BASE_URL is configured", because the secret is unset.
- **Alternatives Rejected**:
  - **Keeping the nightly collection**: Rejected for the reasons of ADR-047.
  - **Hosting the API on a free server**: Rejected for the owner's reason above.

## ADR-069: The Site's Highlighted Words Are Recomputed, and Checked against the Faithfulness Run
- **Date**: 2026-12-25
- **Problem**: The Explore page shows, for the faithfulness run's sample, the three explanations as highlighted words with their normalized comprehensiveness. The run (ADR-061) saved each headline's scores and bounds, but not the explainers' word weights.
- **Decision**:
  - **What is recomputed**: `scripts/recompute_weights.py` recomputes the word weights of occlusion, Integrated Gradients and SHAP for the 200 SEntFiN single test headlines the run sampled, for the two fine-tuned models, as the owner asked. It writes them to `reports/demo/explanations.json`.
  - **With the run's code, weights, data and settings**: The script refuses to run unless:
    - `src/news_sentiment` is unchanged since the run's commit (`git diff`);
    - each model's version, with the SHA-256 of its weights, is the one in the run's checkpoint;
    - SEntFiN single test has the SHA-256 the run read.
    It takes the settings from the checkpoint and the batch size of 64 the run used, and follows the calls of the run's `evaluate_headline` for each headline. It runs on this Mac's CPU, and the file records the device and library versions.
  - **The check the owner asked for**: For the first 5 headlines of each model's sample, the script runs the whole evaluation again, bounds included. Each method's normalized comprehensiveness must be within 1e-4 of the run's, with the same predicted label.
  - **A check of every explanation**: For each of the 400 headline-model pairs, the script also deletes the words in each method's recomputed order and normalizes that AOPC by the bounds the run saved. That score is compared with the run's, under the same tolerance.
  - **What the site shows**:
    - The scores are the run's own, from `reports/explainability/headlines/`.
    - Only the highlighted words come from the recomputed weights, and the page says that they were recomputed.
    - A model whose check failed would get its scores without highlights.
  - **The other models and the PhraseBank sample**: Twitter-RoBERTa, FinBERT and the PhraseBank sample get no recomputed weights, so the site shows no explanation for them.
  - **The label of the approximations**: The page labels SHAP and Integrated Gradients as approximations, with the reasons the results file gives (ADR-065).
- **Reasoning**:
  - The faithfulness run produced the scores. Recomputing it whole would change files in `reports/` that a T4 run wrote, and would cost a T4.
  - The owner allowed a recomputation on this Mac if it took at most 30 minutes. It ran within that time. Its duration was not written to a report, so it is not given here.
  - A recomputed weight could differ from the run's through the device or library versions. The two checks show by how much, on scores the run saved.
- **Alternatives Rejected**:
  - **Scores without highlights**: The owner's fallback if the recomputation took longer than 30 minutes. Rejected because the recomputation ran within that time.
  - **Checking only the 5 headlines**: Rejected because the check of every explanation costs little, and it covers every highlight the site shows.

## ADR-070: The Live Model Is the SEntFiN Model as Int8 ONNX, Checked against the PyTorch Model
- **Date**: 2026-12-25
- **Status**: Partly superseded by ADR-071. The quantization is weight-only, not dynamic: the dynamically quantized model failed the browser check. Python's ONNX path runs the graph as written, and CI installs the `demo` extra. Each text is still scored alone.
- **Decision**:
  - **The export**: `scripts/demo_model.py export` refuses weights unless their SHA-256 is the one the benchmark scored for `fine_tuned_sentfin`. It then:
    - exports the weights to an ONNX model of the logits with PyTorch's exporter (`dynamo=True`, opset 18), for any number of texts and tokens;
    - quantizes that model dynamically with onnxruntime: int8 weights (`QInt8`), with each layer's input quantized as it arrives.
  - **One text at a time**: Dynamic quantization takes the range of a layer's input from the whole input, padding included. A text batched with others could score differently from the same text alone. Every text is scored alone: in this check, in the browser check (ADR-071) and on the site.
  - **The check**: On SEntFiN single test, macro-F1 of the PyTorch model, of the float32 ONNX model and of the int8 one, with the project's metrics.
    - **PyTorch**: The PyTorch model is scored again on this Mac, and the check counts how many of its labels match the benchmark's.
    - **Float32**: The float32 model separates errors of the export from those of the quantization.
    - **The limit**: The drop is PyTorch's macro-F1 minus the int8 model's. Above the owner's limit of 0.01, the script fails and the demo waits for the owner.
    - **Checked before rounding**: The limit is checked on the unrounded drop. The report gives the drop rounded to four places, as it gives each macro-F1. The first version took the drop from the rounded values, which could hide a drop just over the limit; a test now covers that case. The committed check was written by that first version. Its pass stands, because rounding moves each macro-F1 by at most half of the fourth place, far less than the distance between its drop and the limit.
    - **Where it is written**: `reports/demo/onnx_check.json` holds the result, with the file size and SHA-256. The site and the model card read the drop from there.
  - **The folder to upload**: `models/fine_tuned_sentfin_onnx/`, gitignored, holds only:
    - `onnx/model_int8.onnx`, the path transformers.js loads for dtype `int8`;
    - `config.json`, from which transformers.js reads the architecture and the labels;
    - `tokenizer.json` and `tokenizer_config.json`;
    - `README.md`, the model card. It gives the Apache-2.0 licence and the SEntFiN credit with its MIT notice, says that the headlines are The Economic Times' text, and reads its numbers from the check.

    The float32 export stays in `models/fine_tuned_sentfin_onnx_build/` and is not uploaded. `*.onnx` and `*.onnx.data` are gitignored.
  - **Dependencies**: `onnx`, `onnxscript` and `onnxruntime` form the `demo` extra. CI does not install it. The tests drive the script with fakes for the exporter and the two ONNX paths, and the real output is the report.
- **Reasoning**:
  - The owner asked for int8.
  - Checking against the PyTorch model on the same test set shows what quantization costs, apart from everything else.
- **Alternatives Rejected**:
  - **Hugging Face Optimum's exporter**: Rejected. It is another dependency, and PyTorch's own exporter worked with the installed versions.
  - **Static quantization**: Rejected because it needs calibration data, which would have to come from a training split and be recorded.
  - **The float32 model in the browser**: Rejected because the visitor would download a file several times larger.

## ADR-071: The Live Model Keeps Its Activations in Float: Weight-Only Int8, Checked in the Browser
- **Date**: 2026-12-25
- **Decision**:
  - **The browser check**: The site's own code for the live model (`frontend/src/lib/liveModel.ts`) runs in headless Google Chrome, driven by `frontend/scripts/browser-check.mjs` with playwright-core.
    - It loads the int8 model with transformers.js from the local folder that will be uploaded (ADR-070), on the WebAssembly backend. A Vite server serves both the page and that folder, and every request to another host is blocked and listed.
    - It scores 50 SEntFiN single test headlines, sampled with seed 42, and explains each by occlusion.
    - `scripts/demo_model.py browser-check` picks the headlines and runs the browser. It compares the browser's output with Python's ONNX path and the project's `OcclusionExplainer`, and writes `reports/demo/browser_check.json`.
    - **The criteria**: The check passes only if every label and every word is the same, every probability is within the owner's 1e-3, and every occlusion weight is within 1e-3 as well. The page shows the occlusion weights, so they are held to the same tolerance. It also fails if the page asked another host for anything or logged an error.
    - **The file**: The check refuses a model file whose SHA-256 is not the one `reports/demo/onnx_check.json` measured, so both reports are about the same file.
  - **What failed**: The dynamically quantized model of ADR-070 failed this check: every label matched, but some probabilities differed by more than the tolerance. These runs, and the search for the cause below, were exploratory. None was written to `reports/`, so no number from them is given. The search, in the order run:
    - Native onnxruntime in Node gave Python's scores exactly. onnxruntime-web, run in Node outside any browser, gave Chrome's. So the difference lies between onnxruntime's native and WebAssembly kernels, not in transformers.js, Chrome or the site's code.
    - Run alone on the same inputs, DynamicQuantizeLinear and MatMulInteger matched exact integer arithmetic on both backends.
    - The float32 model agreed between the two backends to float rounding.
    - What remains is that dynamic quantization rounds every activation to one of 256 steps as the model runs. A difference at the level of float rounding can move an activation across a rounding boundary, and the change of one step travels through the later layers. This was not traced further.
  - **Weight-only int8**: `quantize_int8` stores the weights as symmetric int8, and every activation stays float32.
    - Each MatMul weight gets one scale per output column, with a DequantizeLinear in front of its MatMul.
    - Each embedding table gets one scale per row. The model gathers the int8 rows and their scales, then multiplies them back into float32.
    - The two Gemm layers of the classification head stay float32.
    - The model is written with standard ONNX operators only. The same export checks it against the PyTorch model, with the same limit of 0.01, and writes the result to `reports/demo/onnx_check.json` again.
  - **Python's ONNX path runs the graph as written**: By default, native onnxruntime fuses each DequantizeLinear and MatMul into a MatMulNBits kernel with `accuracy_level` 4, which quantizes the activations to int8 again. onnxruntime-web does not apply this fusion.
    - `scripts/demo_model.py` sets the session config entry `session.disable_quant_qdq` to `1`, and records it in the report. Native onnxruntime then computes what the graph says, as the browser does.
    - The model card gives the setting, for anyone who wants the card's numbers from native onnxruntime.
  - **The browser's setup**:
    - transformers.js 4.3.2 is pinned exactly, and so is onnxruntime-web, at the version transformers.js depends on. A frontend test fails if the two differ.
    - The WebAssembly files are bundled with the site, not fetched from a CDN, so the model is the only thing a visitor downloads from elsewhere.
    - onnxruntime-web runs on one thread: GitHub Pages cannot send the headers that cross-origin isolation, and so threads, would need.
  - **Tests**: Two tests build a small real ONNX model, so they need `onnx` and `onnxruntime`. One checks the int8 graph: int8 weights, no quantized activation, and every weight within half a step. The other checks that Python's ONNX path gives what onnx's reference evaluator computes for the int8 graph. CI's backend tests now install the `demo` extra, so both run there.
- **Reasoning**:
  - The check exists so that the site shows what Python measured. With the activations quantized as the model runs, the scores depended on each backend's float rounding.
  - With only the weights quantized, the download stays about as small as the dynamic model's, and the arithmetic that remains is float, which both backends compute alike.
  - Turning off the fusion makes Python score the file as the browser does, so the quality check measures the model visitors run.
- **Alternatives Rejected**:
  - **Keeping the dynamic model and loosening the tolerance**: Rejected. The tolerance is the owner's.
  - **Keeping the dynamic model and computing Python's numbers with onnxruntime-web**: Rejected. The owner asked for Python's ONNX path as the reference, and the dynamic model's scores would still depend on the backend.
  - **onnxruntime's MatMulNBitsQuantizer**: Rejected. At 8 bits it leaves the embedding table, the largest weight, in float32, and it does not write 8-bit weights as DequantizeLinear.
  - **`session.qdq_matmulnbits_accuracy_level` set to 0**: Rejected, although it also agreed with the browser. It keeps the fused kernel, computing in float. Turning the fusion off runs the operators the file contains.
  - **The float32 model in the browser**: Still rejected, for its download (ADR-070).

## ADR-072: The Site's Data Is One Generated File, with One Schema Checked in Python and in the Browser
- **Date**: 2026-12-25
- **Problem**: The static site (ADR-068) shows the study's results and headlines with no API. No number on it may be typed by hand, and a stale copy must not go unnoticed.
- **Decision**:
  - **One file**: `scripts/build_site_data.py` writes `frontend/public/data/site-data.json` from `reports/` and `data/`. The site reads only that file and the live model.
  - **One schema**: The zod schema in `frontend/src/data/siteData.ts` is the only definition of the file. It is versioned by `schema_version`, and it refuses unknown keys.
    - A frontend test exports it to `frontend/src/data/site-data.schema.json` and fails when the two differ.
    - The script validates its output against that JSON Schema with `jsonschema` before writing, and writes nothing if it fails.
    - The site parses the file with the zod schema when it reads it, and shows the error if it does not match.
  - **Provenance**: The file lists every input with its SHA-256. It holds no date or commit, so the same inputs give the same bytes.
  - **Kept current**: `tests/test_site_data_current.py` rebuilds the file and fails if the committed copy differs. `python scripts/build_site_data.py --check` does the same.
  - **Copied, not computed**: Each fraction in the file is a value of a report; a test checks this. The script only selects, renames and orders. Counts of items are the lengths of the files in `data/`.
  - **What the script refuses**:
    - a failed ONNX quality check or browser check;
    - a browser check of a file other than the one measured;
    - a model scored on other items than the test set, or gold labels that differ from `data/`;
    - faithfulness results without the six main comparisons;
    - per-headline records that changed since the weights were recomputed;
    - a seeds' summary of other weights than the ones the benchmark scored, rather than leave the seeds out;
    - a model of the catalog that the benchmark neither scored on SEntFiN single test nor lists under `not_run`. A model listed there stays in result table 1, marked "not run";
    - a live model without a passing hub check of the file measured (ADR-075).
  - **The order of the models**: By macro-F1 on SEntFiN single test, highest first; ties follow the catalog's order. The default model is DistilRoBERTa fine-tuned on SEntFiN, as the owner asked.
  - **Table 3**: As in `REPORT.md`: the scores of every method, the random orders included; the six main comparisons; and, exploratory, the differences of the main method pairs on every model and set, and comparisons 4 to 6 on the headlines with exact bounds only.
  - **Interval levels**: A confidence level is shown only where a report records one: the drops, the paired comparisons, the decision accuracies and the faithfulness intervals. `benchmark_results.json` records neither the level nor the resample count of each macro-F1 interval, so the site gives neither.
  - **Examples for Try a headline**: Four SEntFiN single test headlines, drawn with seed 42 from `data/benchmarks/sentfin/test.jsonl`. None is written for the site.
- **Reasoning**:
  - One file keeps the site independent of the shape of each report, and lets one test check that it is current.
  - Python and TypeScript each check the same schema, so neither side can drift from the other unnoticed.
  - Keeping the reports' values unrounded lets the test trace each one, and the site rounds only to display them.
- **Alternatives Rejected**:
  - **Reading `reports/` from the browser**: Rejected. It would ship every per-headline record whole, and tie the site to every report's shape.
  - **A schema written in Python and turned into TypeScript types**: Rejected. Types alone check nothing at run time, and the site is the reader that must refuse a broken file.
  - **Typing the macro-F1 interval's level from `tables.py`**: Rejected. It is not a value any report recorded.

## ADR-073: The Site's Three Pages, and Every Number on Them Traced to the Site's Data
- **Date**: 2026-12-25
- **Problem**: The static site (ADR-068) needs pages that show the study as `REPORT.md` reports it, with no number typed by hand, and a live model that a visitor on mobile data does not download by accident.
- **Decision**:
  - **Three pages**: Results (the home page), Explore and Try a headline. They use hash routes (`#/explore`), because GitHub Pages has no rewrite rules.
  - **Results**: Result tables 1, 2 and 3 with their intervals, in the model order of ADR-072.
    - Main results come first. Exploratory ones are tagged "Exploratory" and sit in sections that open on demand.
    - The limits paraphrase `REPORT.md` §9 and link to it.
  - **Explore**: Every SEntFiN single test headline and PhraseBank test sentence, with its label and each model's label.
    - For the 200 headlines of the faithfulness sample, the three explanations of both fine-tuned models show as highlighted words, with their normalized comprehensiveness.
    - The weights are the recomputed ones (ADR-069), and the page says so. A headline whose weights were not kept shows its scores without highlights.
    - SHAP and Integrated Gradients are tagged as approximations (ADR-065).
    - Both datasets are credited, with their licences.
    - This lifts the limit of ADR-062, which kept normalized comprehensiveness off the old website because that site explained the signed score. This site shows explanations of the predicted label, the target the faithfulness run scored (ADR-053), so each score describes the explanation shown next to it.
  - **Try a headline**: Nothing is downloaded until the visitor presses "Download the model".
    - Before that, the page shows the model file's size from `reports/demo/onnx_check.json`, as the owner asked.
    - While the model loads, it shows how much has downloaded.
    - It says that the model runs on the visitor's device and sends nothing anywhere, and that the live model differs from the evaluated one by quantization. It gives the measured drop from `reports/demo/onnx_check.json` and the browser check from `reports/demo/browser_check.json`.
    - The live explanation is occlusion: for each word, the predicted label's probability with the headline minus its probability without that word, as the faithfulness run computes it.
  - **Numbers traced in tests**:
    - Every number a page shows comes from the site's data through one component, which marks the value it shows.
    - Every string of the data the page shows is marked the same way.
    - The page tests check that each marked value is a value of the data and is shown as the site formats it. They also check that no other number appears in the page's text.
    - **The field of each number**: That a value occurs in the data does not show that it came from the right field. So each page is also rendered from a copy of the data in which every number is moved by a tiny amount of its own. Each number the page then shows belongs to exactly one field. The list of those fields, in page order, is kept as a snapshot under `frontend/src/test/fields/`. A number taken from the wrong field changes the list, and a number typed by hand belongs to no field, so either fails the test.
    - Only names such as "ADR-046" and "Table 3", and the pager and the live model's output, are left out.
  - **Errors are shown**:
    - If the site's data fails to load, the page says why and offers to try again.
    - If the live model fails to load, the Try page says why and offers to try again.
    - If a page fails to render, or its code fails to download, that page shows the error and a way to reload, while the other pages still open.
- **Reasoning**:
  - The site rounds a value only to display it, so each number on it can be traced to a report.
  - A visitor should know the cost of the download before paying it.
  - Occlusion needs only the model's predictions, so the browser can compute it with the model it already has, in one run per word. It is exact, not an approximation (ADR-065).
- **Alternatives Rejected**:
  - **Downloading the model when the page opens**: Rejected. It would cost visitors on mobile data without their asking.
  - **Showing SHAP or Integrated Gradients live**: Rejected, although SHAP was the most faithful method on SEntFiN in the faithfulness run (`REPORT.md`, Table 3). Integrated Gradients needs gradients, which the ONNX model does not give, and SHAP needs many more model runs per headline. Both are approximations.
  - **Checking only that each number appears somewhere in the data**: Rejected. The data holds thousands of weights, so almost any short decimal would pass.

## ADR-074: Removing What Reads the API, and Publishing the Site with GitHub Actions
- **Date**: 2026-12-25
- **Problem**: The site must work with the API switched off (ADR-068), but it still had pages that read it.
- **Decision**:
  - **Removed from the site**:
    - the headlines feed and its drawer;
    - Compare;
    - "Add topic";
    - the API status;
    - the API client and its generated types;
    - the dev proxy to the API.
  - **Kept**: The backend's code and tests, the `docker-compose.yml` backend service and `scripts/scheduled_collection.sh`. They run locally.
  - **Publishing**: `.github/workflows/pages.yml` builds the site, checks it and publishes `frontend/dist` to GitHub Pages.
    - It runs after each push to main once the CI Pipeline has passed on it, and builds the commit CI tested. A push whose tests fail, or whose site data is stale, is not published. It can also be run by hand.
    - Vite's base path is `/Sentiment-Analyzer/`, where Pages serves the repository's site.
    - The owner turns it on once, at Settings, Pages, Build and deployment, Source: GitHub Actions.
  - **Hosting files removed**:
    - `frontend/vercel.json`;
    - Netlify's `frontend/public/_redirects`;
    - the frontend's `Dockerfile`, `nginx.conf` and `.dockerignore`;
    - its `docker-compose.yml` service;
    - CI's frontend image build.
    - Nothing else used them.
  - **Site check**: `frontend/scripts/site-check.mjs` serves the built site alone in headless Chrome and blocks every request outside it. It checks each page at 380 px and 1280 px wide:
    - the page shows its content, with every folded section opened;
    - it does not scroll sideways;
    - it logs no error.
    - CI and the Pages workflow both run it.
- **Reasoning**:
  - Each removed page read the API, which nothing deploys.
  - Blocking every other request shows that the site needs nothing but its own files.
  - Checking at 380 px covers phones.
- **Alternatives Rejected**:
  - **Keeping the removed pages behind a switch**: Rejected. The owner asked for them to be removed, and their code stays in git history.
  - **The `gh-pages` branch**: Rejected. It keeps build output in the repository, and the Actions source needs no token.

## ADR-075: The Live Model Is Loaded at a Checked Commit of Its Repository
- **Date**: 2026-12-25
- **Problem**: The Try page gives the macro-F1, the drop and the browser check of one file, the int8 model with the SHA-256 in `reports/demo/onnx_check.json`. It loaded whatever the repository's main branch held, so a later upload would have made those numbers describe another model, and nothing would have shown it.
- **Decision**:
  - **The hub check**: `python scripts/demo_model.py hub-check` reads the public repository through the Hub's API. It reads the commit that main points to, and the files at that commit. It passes only if:
    - the repository is public;
    - it holds only the model, its config, its tokenizer files, its card and `.gitattributes`;
    - its model file has the SHA-256 and size the quality check measured;
    - its config, tokenizer files and card are the ones in the local folder the browser check ran, compared by their git ids.
  - It writes `reports/demo/hub_check.json` with the commit, each file and any problem, and exits 1 on a problem.
  - **The site loads that commit**: `scripts/build_site_data.py` refuses a hub check that did not pass, is of another repository, or is about another file. The site data gives the commit as `live_model.revision`.
    - The loader asks for the repository at that commit, and refuses to load from the Hub without one.
    - A frontend test asks transformers.js which file the loader's options select, and checks that it is the measured file.
  - **A new upload**: After a new upload, the hub check and the site data are rerun, and the site moves to the new commit only if the new file is the one measured.
- **Reasoning**:
  - A commit of the repository cannot change, so the page runs exactly the file its numbers describe.
  - The Hub stores the model with LFS, and its API gives the SHA-256 of an LFS file. So the file can be checked without downloading it.
- **Alternatives Rejected**:
  - **Checking the downloaded file's SHA-256 in the browser**: Rejected. transformers.js fetches the file itself, so the page would have to download it a second time, or fetch it in its place, to hash it. A pinned commit gives the same guarantee before anything downloads.
  - **Typing the commit into the site's code**: Rejected. A script reads it from the Hub and checks it, as every other value the site shows comes from a report.

## ADR-076: The Report Is Four Pages With Three Result Tables, and the Rest Is in Appendices
- **Date**: 2026-12-26
- **Problem**: The report was a long system description with many tables, and its answer to the question was hard to find.
- **Decision**:
  - **Title**: The question, "Do Sentiment Models, and the Explanations They Give, Hold Up on Indian Financial Headlines?". The abstract is the author's approved finding.
  - **Body**: Question, Data, Method, Results, Discussion and Limits, in at most four pages at 11 pt with the margins unchanged. The author chose 11 pt and the limit, which leaves out the references and the appendices.
  - **Results**: Three tables: both datasets and the drop, headlines with mixed labels, and faithfulness.
  - **Appendix A**: The author's conclusions of the earlier phases, word for word. Only pointers to a section or a table changed. `tests/test_approved_text.py` pins them with a hash, and pins the finding and the discussion as text.
  - **Appendix B**: Every paired comparison and the check of Integrated Gradients' sum, because the discussion and the conclusions quote them.
  - **Limits**: The same nine limits in the same order, in fewer words. What each public model's card says about its training data moved to `docs/MODEL_CARD.md`.
  - **Removed**: The error analysis, the plausibility section, the per-seed table, the accuracy and near-duplicate columns, the figures and the separate Markdown tables. Their results stay in `reports/`.
- **Reasoning**:
  - The three tables carry every main result, so a reader can check the answer without the rest.
  - The plausibility section described a study that was not done. The limits now say that human rationales were not collected.
- **Alternatives Rejected**:
  - **Moving the conclusions into a decision record**: Rejected by the author, who wanted them in the report.
  - **Keeping the comparisons out of the report**: Rejected. The approved text quotes numbers that a reader must be able to look up.

## ADR-077: Every Number in the README's and the Report's Prose Needs a Source
- **Date**: 2026-12-26
- **Problem**: `scripts/check_claims.py` compared scores with `reports/`, but only decimals and percentages, and only in sentences that name a model and a metric. A typed sample size, year or number of steps passed unchecked.
- **Decision**: In `README.md`, `docs/report/REPORT.md` and `docs/report/main.tex`, a number in the prose that is not a score must match a known phrase in `src/news_sentiment/evaluation/prose_numbers.py`. Each phrase names its source, such as a file in `reports/`, a dataset's `metadata.json` or the code's own setting, and the number must equal the value there. Any other number is an error.
  - A test changes every number in the three documents, one at a time, to an impossible value and expects an error each time.
  - Another test compares the prose of `REPORT.md` with that of `main.tex`.
  - A table outside the generated sections of these documents is an error.
- **What it does not catch**:
  - a number written as a word, unless a known phrase holds it;
  - a real score of the right model given for the wrong test set or metric;
  - numbers in code or maths;
  - numbers in the other documents' prose that no sentence ties to a model and a metric. In `MODEL_CARD.md` and `DATA_CARD.md` the counts of the two datasets are generated, but the settings are typed.
- **Reasoning**: Most typed numbers now fail as soon as they are typed, and a source that changes makes its sentence fail. A reviewer must still read the cases above.
- **Alternatives Rejected**:
  - **Allowing any number that appears somewhere in `reports/`**: Rejected. The files hold thousands of numbers, so almost any small one would pass.
  - **Generating every sentence with a number**: Rejected. The author's approved text is written by hand and must stay word for word.

## ADR-078: The PDF Is Compiled With a Pinned Tectonic and Is Not Committed
- **Date**: 2026-12-26
- **Decision**:
  - `make report` writes the tables and compiles `docs/report/main.tex` with Tectonic into `build/report/main.pdf`, which git ignores.
  - `scripts/build_report.py` fails on a LaTeX error, text that overflows its box, a missing character, an undefined reference, or a body longer than four pages. The body ends at the label `end:body`.
  - CI compiles the report with Tectonic 0.17.0, whose archive is checked against a fixed SHA-256, and keeps the PDF as the artifact `report-pdf`. The release's PDF comes from there.
  - `release.yml`, which runs on a `v*` tag, now installs the extras the tests need, uses Node 22 and may write the release. Without these it would have failed.
- **Reasoning**: A committed PDF goes stale without anyone noticing. A pinned compiler gives the same page breaks each time.
- **Alternatives Rejected**:
  - **TeX Live in CI**: Rejected. It is a much larger download, and it would not be the compiler used locally.

## ADR-079: Every Reference Was Opened, and Work on Explanations Outside the Training Domain Is Cited
- **Date**: 2026-12-26
- **Decision**:
  - Each entry in `docs/report/references.bib` was compared with its publisher's page, its DOI record or arXiv. Two titles and one year were wrong and are corrected.
  - **Added**: Blitzer et al. (2007), Hase et al. (2021), Chrysostomou and Aletras (2022), Zhao et al. (2022), Loureiro et al. (2022) and Cristescu et al. (2025).
  - **Removed**: TweetEval, RISE and Cohen's kappa, which nothing cites any more. TimeLMs, which describes the Twitter-RoBERTa we use, replaces TweetEval.
  - A test requires every entry to be cited and every citation to have an entry.
- **Reasoning**: Chrysostomou and Aletras had already found explanations that are often more faithful outside the training domain than inside it. Our own result must be read next to theirs.
- **Alternatives Rejected**:
  - **Leaving the uncited entries**: Rejected. `REPORT.md` lists every entry, so its list would name works the report does not use.

## ADR-080: The README Answers the Question in Under 600 Words
- **Date**: 2026-12-26
- **Decision**:
  - **Order**: The approved finding, the live link, one screenshot of the live site, one results table, how to rerun, the limits and the AI assistance note.
  - **Table**: Table 1 of the report without its training and seeds columns, generated from `reports/`.
  - **Screenshot**: `.github/live-site.png`, the Results page of the live site in headless Chrome. It is outside `docs/`, which holds only documents.
  - **Rerun steps**: The four models that need no download, the site's data and the claims check. `git status` then shows whether anything changed.
  - The commands of the local backend moved to `docs/DEPLOYMENT.md`.
- **Reasoning**: A visitor should get the finding first. The four models run on a laptop's CPU, so anyone can check half of the table's rows without a GPU or an account.
- **Alternatives Rejected**:
  - **Rerunning the fine-tuned models in the README's steps**: Rejected. Their PyTorch weights are not public, and training needs a GPU. `docs/MODEL_CARD.md` gives those steps.

## ADR-081: Six Documents Are Deleted, and evaluate.py No Longer Writes One
- **Date**: 2026-12-26
- **Decision**: `docs/` holds the report, this log, `MODEL_CARD.md`, `DATA_CARD.md`, `DEPLOYMENT.md` and `EXPLAINABILITY.md`. The others are deleted, and what was useful moved first:
  - **`EVALUATION.md`**: Its tables are in the report and in `reports/eval/evaluation_report.md`. `scripts/evaluate.py` wrote it, and now writes only `reports/eval/`.
  - **`TRAINING.md`**: The training steps and the model trained on SEntFiN moved to `MODEL_CARD.md`.
  - **`ARCHITECTURE.md`**: The map of the code moved to `DEPLOYMENT.md`. The rest described the old dashboard.
  - **`ERROR_ANALYSIS.md`**: Its one hypothesis is in ADR-045 and its counts are in `reports/error_analysis/`.
  - **`AUDIT.md`**: It recorded that early training results came from a simulated run, that FinBERT's scores were typed into `scripts/report_figures.py`, and that early headlines, second-annotator labels and rationales were written by scripts. Pull request 1 removed these, except the headlines, which it renamed `synthetic_dev_set.jsonl` and marked as test data. It missed invented explanation results and synthetic examples in two documents; they were found and removed on 2026-12-19 (`CHANGELOG.md`). This entry keeps the record.
  - **`LABELING_GUIDE.md`**: ADR-047 dropped the headline set it was written for, so no label in this project follows it. Its own note kept it in case a set is added later; git history serves that purpose.
- **Reasoning**: Every document must be kept true. Fewer documents with one place for each fact are easier to keep true, and easier to read.
- **Alternatives Rejected**:
  - **Keeping `LABELING_GUIDE.md` with its note**: Rejected. A reader could take it for the rules behind SEntFiN's labels, which have their own.

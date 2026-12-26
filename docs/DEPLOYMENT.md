# Deployment

The public demo is a static site on GitHub Pages. It needs no server and no paid account (ADR-068). The backend still runs, but only on your own machine. Nothing deploys it, and the site does not read it.

---

## 1. The site on GitHub Pages

- **Address**: https://dhrupal-01.github.io/Sentiment-Analyzer/
- **What is published**: `frontend/dist`, the Vite build of `frontend/`. Vite's `base` in `frontend/vite.config.ts` is `/Sentiment-Analyzer/`, the path Pages serves this repository at.
- **What it reads**: Only its own files: `data/site-data.json` and the built assets. Try a headline also downloads the live model from Hugging Face, when the visitor asks (section 2).
- **Routes**: Hash routes (`#/explore`, `#/try`), so no rewrite rules are needed.

### Publishing

`.github/workflows/pages.yml` runs after every push to main, once the CI Pipeline has passed on it, and builds the commit CI tested. A push whose tests fail, or whose site data is stale, is not published. It can also be run by hand from the Actions tab, which publishes main as it is. It:

1. installs the frontend with `npm ci`;
2. builds it with `npm run build`;
3. checks the built site with `npm run check:site` (below);
4. uploads `frontend/dist` with `actions/upload-pages-artifact`;
5. publishes it with `actions/deploy-pages`.

It needs no secret and no token.

**Switch it on once**: in the repository, open **Settings → Pages → Build and deployment**, and set **Source** to **GitHub Actions**. Until then the workflow fails at its "Configure Pages" step. After switching it on, publish the site by running the workflow by hand: **Actions → Publish the Site to GitHub Pages → Run workflow**. Otherwise it is published at the next push to main.

### The site's data

Every number on the site comes from `frontend/public/data/site-data.json`. `scripts/build_site_data.py` writes it from `reports/` and `data/` (ADR-072). After rerunning a script that writes to `reports/`:

```bash
python scripts/build_site_data.py          # rewrite the site's data
python scripts/build_site_data.py --check  # fail if the committed copy is stale
```

Commit the new `site-data.json` on its own. `tests/test_site_data_current.py` fails in CI when the committed copy differs from what the inputs give.

### Checking the site before you push

```bash
cd frontend
npm run build
npm run check:site
```

`check:site` serves `dist/` alone in headless Google Chrome and blocks every request outside it, so the API is off. It checks each page at 380 px and 1280 px wide:

- the page shows its content, with every folded section opened;
- the page does not scroll sideways;
- the page logs no error.

CI runs it too. `npm run preview` serves the build at http://localhost:4173/Sentiment-Analyzer/ for a look by hand.

### Another address

If the repository is renamed, or the site moves to a custom domain, change `base` in `frontend/vite.config.ts` to the new path, or to `/` for a domain of its own.

---

## 2. The live model on Hugging Face

- **What Try a headline loads**: DistilRoBERTa fine-tuned on SEntFiN, as weight-only int8 ONNX (ADR-070, ADR-071). It comes from the public repository [Dhrupal-02/distilroberta-sentfin-onnx](https://huggingface.co/Dhrupal-02/distilroberta-sentfin-onnx), at the commit `reports/demo/hub_check.json` records (ADR-075). A later upload changes nothing on the site until the hub check and the site data are rerun.
- **The file**: `onnx/model_int8.onnx`, with the tokenizer files.
- **When it loads**: Only when a visitor presses "Download the model". The model runs in the visitor's browser and sends nothing anywhere.
- **What the repository holds**: Only the ONNX model, its config, its tokenizer files and its model card. The PyTorch weights repositories stay private.

### Replacing the model

```bash
python scripts/demo_model.py export         # export, quantize, check; writes reports/demo/onnx_check.json
python scripts/demo_model.py browser-check  # writes reports/demo/browser_check.json
# upload the folder (below), then:
python scripts/demo_model.py hub-check      # writes reports/demo/hub_check.json, with the commit
python scripts/build_site_data.py           # the site loads that commit and shows the new checks
```

- **What `export` writes**:
  - the folder to upload to `models/fine_tuned_sentfin_onnx/`, which is gitignored;
  - its quality check against the PyTorch model to `reports/demo/onnx_check.json`.
- **When the checks fail**:
  - `export` exits 1 if macro-F1 drops by more than its limit;
  - `browser-check` exits 1 unless the browser matches Python's ONNX path within its tolerance;
  - `hub-check` exits 1 unless the public repository holds only the expected files, its model file is the one measured, and its other files are the ones the browser check ran;
  - `build_site_data.py` refuses a failed check, or a check of a file other than the one measured.
- **Uploading**: Upload the folder yourself with the Hugging Face CLI, logged in as the repository's owner. Never commit an `.onnx` file.

---

## 3. The backend, on your own machine

The API, the database, the collectors and the `newsent` command keep their code and tests.

```bash
# With Docker: the backend and a persistent SQLite volume
docker compose up -d
open http://localhost:8000/docs
docker compose down

# Without Docker
make install
make run-api   # http://127.0.0.1:8000/docs
```

`ACTIVE_MODELS` (for example `ACTIVE_MODELS='["vader"]'`) limits which models the API loads, which keeps its memory use down.

The `newsent` command does the same work without the API. `newsent --help` lists every command:

```bash
newsent topics add "markets" --query "stocks OR economy OR inflation"
newsent collect --source gdelt --limit 50   # headlines for every active topic
newsent analyze --model vader               # label the stored headlines
newsent explain "Tech stocks rally as market confidence improves" --model vader --method occlusion
newsent compare --topic markets             # how often the models agree
```

**No scheduled collection**: The GitHub Actions workflow that called a deployed API every day is deleted (ADR-068). `newsent collect` and `scripts/scheduled_collection.sh` still run by hand. No outlet's terms allow collecting news every night (ADR-047), so check a source's terms before you collect from it.

---

## 4. Where the code is

| Folder | What it does |
| :--- | :--- |
| `src/news_sentiment/models/` | The models behind one interface, `SentimentModel`, and the registry that loads them |
| `src/news_sentiment/explain/` | The three explanation methods: occlusion, Integrated Gradients and SHAP |
| `src/news_sentiment/evaluation/` | Scores, intervals, comparisons, faithfulness, and the tables of every document |
| `src/news_sentiment/sources/` | The collectors: GDELT, RSS and NewsAPI |
| `src/news_sentiment/storage/` | The database (SQLAlchemy, with Alembic migrations) |
| `src/news_sentiment/api/`, `src/news_sentiment/cli.py` | The API and the `newsent` command |
| `scripts/` | The scripts that train, evaluate, write `reports/` and build the site's data |
| `frontend/` | The static site (React and TypeScript, built with Vite) |

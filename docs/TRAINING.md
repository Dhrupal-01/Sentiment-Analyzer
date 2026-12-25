# Training Guide: Fine-Tuning Sentiment Models on Free GPUs

This document provides step-by-step instructions for fine-tuning encoder models (e.g. `distilbert/distilroberta-base`) on the Financial PhraseBank benchmark across multiple random seeds, selecting checkpoints strictly on the validation split, and evaluating the cross-domain transfer gap.

---

## 1. Overview & Reproducibility Principles

1. **Strict Split Isolation**:
<!-- BEGIN:generated:training_splits -->
   - `data/benchmarks/financial_phrasebank/train.jsonl` (1,582 sentences): Training only.
   - `data/benchmarks/financial_phrasebank/val.jsonl` (338 sentences): Checkpoint selection only.
   - `data/benchmarks/financial_phrasebank/test.jsonl` (342 sentences): Held-out benchmark test set. **Never touched during training or hyperparameter tuning**.
<!-- END:generated:training_splits -->
   - In-domain headlines: measured for the **Domain Gap** only when `in_domain_path` points to a human-annotated set. None exists yet, so it is unset.
2. **Multi-Seed Variance**:
   - Standard seeds: `42`, `43`, `44`.
   - Results are reported as sample mean ± standard deviation ($\mu \pm \sigma$), preventing cherry-picking.
3. **Hardware Requirements**:
   - Training completes in **under 15 minutes** on any free GPU:
     - **Google Colab**: Free Nvidia T4 GPU (16GB VRAM)
     - **Kaggle**: Free Nvidia P100 or T4x2 GPU (16GB VRAM)

---

## 2. Option A: Google Colab (Recommended)

Google Colab provides a free, zero-setup GPU environment.

### Step-by-Step Instructions

1. **Open Google Colab**:
   - Navigate to [https://colab.research.google.com](https://colab.research.google.com).
2. **Set GPU Accelerator**:
   - In the top menu, click **Runtime** → **Change runtime type**.
   - Select **T4 GPU** as the Hardware accelerator.
   - Click **Save**.
3. **Upload the Notebook**:
   - Click **File** → **Upload notebook**.
   - Upload `notebooks/02_finetune.ipynb` from this repository.
4. **Optional: Hugging Face upload settings**:
   - In the left sidebar, open **Secrets** (the key icon) and add `HF_TOKEN` (a write token) and `HF_REPO_ID` (for example `your-username/your-model-name`), with notebook access on. Without them the notebook asks, and pressing Enter skips the upload.
5. **Run all cells** (**Runtime** → **Run all**). In order, the notebook:
   - clones `main` and prints the commit it runs on;
   - installs the repository with `pip install -e ".[ml,explain]"`;
   - trains seeds 42, 43 and 44 with `scripts/train.py`, saving `reports/training/` and `models/fine_tuned/best`, then uploads the weights only if both Hugging Face settings are given;
   - evaluates `majority`, `tfidf_logreg`, `vader`, `roberta`, `fine_tuned` and `finbert` with `scripts/evaluate.py`, including the paired-bootstrap comparisons;
   - regenerates the report tables (`scripts/report_figures.py`) and the generated doc sections (`scripts/check_claims.py --update`), then runs `scripts/check_claims.py`, which must pass.
6. **Download the results**:
   - `finetune_results.zip` holds `reports/training/`, `reports/eval/benchmark_results.json`, `reports/eval/evaluation_report.md`, `docs/` and `README.md`: copy them into a new branch of your local repository and commit them.
   - `finetune_weights.zip` holds `models/fine_tuned/best`. It is ignored by git and never committed. The weights are non-commercial, because the Financial PhraseBank license is (see section 6).

---

## 3. Option B: Kaggle Notebooks

Kaggle provides 30 hours per week of free GPU compute (Nvidia P100 / T4).

### Step-by-Step Instructions

1. **Create Kaggle Notebook**:
   - Go to [https://www.kaggle.com/code](https://www.kaggle.com/code) and click **New Notebook**.
2. **Enable GPU & Internet**:
   - In the right-hand **Notebook Options** panel:
     - Set **Accelerator** to **GPU P100** or **GPU T4 x2**.
     - Set **Internet** to **On**.
3. **Upload Dataset or Clone Repo**:
   - In the first code cell, clone the repository:
     ```bash
     !git clone https://github.com/Dhrupal-01/Sentiment-Analyzer.git /kaggle/working/Sentiment-Analyzer
     %cd /kaggle/working/Sentiment-Analyzer
     ```
4. **Install the Repository & Run**:
   ```bash
   !pip install -q -e ".[ml,explain]"
   !python scripts/train.py --config configs/train.yaml
   ```
   Or upload `notebooks/02_finetune.ipynb` and run all of its cells, as in Option A.
5. **Save Kaggle Output**:
   - The artifacts in `/kaggle/working/Sentiment-Analyzer/models/fine_tuned/best` will appear in the output pane for instant download.

---

## 4. Benchmark & Training Results

<!-- BEGIN:generated:training_results -->
### Multi-Seed Training Metrics (Financial PhraseBank)

| Seed | Val Macro-F1 | Val Acc | Test Macro-F1 | Test Acc | Checkpoint |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 42 | 0.9833 | 98.5% | 0.9586 | 97.4% | `models/fine_tuned/seed_42/best` |
| 43 | 0.9745 | 98.2% | 0.9735 | 98.2% | `models/fine_tuned/seed_43/best` |
| 44 | 0.9745 | 98.2% | 0.9496 | 96.8% | `models/fine_tuned/seed_44/best` |
| **Summary ($\mu \pm \sigma$)** | **0.977 ± 0.005** | **98.3% ± 0.2%** | **0.961 ± 0.012** | **97.5% ± 0.7%** | `models/fine_tuned/best` |
<!-- END:generated:training_results -->

In `metrics.csv`, a seed's test row carries the epoch and step where training stopped, but its scores come from that seed's best checkpoint, chosen on validation Macro-F1.

---

## 5. Configuration Reference (`configs/train.yaml`)

```yaml
model:
  base_model: "distilbert/distilroberta-base"
  num_labels: 3
  id2label:
    0: "negative"
    1: "neutral"
    2: "positive"
  label2id:
    negative: 0
    neutral: 1
    positive: 2

data:
  dataset: "financial_phrasebank"
  train_path: "data/benchmarks/financial_phrasebank/train.jsonl"
  val_path: "data/benchmarks/financial_phrasebank/val.jsonl"
  test_path: "data/benchmarks/financial_phrasebank/test.jsonl"
  in_domain_path: null
  max_length: 128

training:
  learning_rate: 2.0e-5
  num_train_epochs: 4
  per_device_train_batch_size: 16
  per_device_eval_batch_size: 32
  warmup_ratio: 0.1
  weight_decay: 0.01
  eval_strategy: "epoch"
  save_strategy: "epoch"
  metric_for_best_model: "macro_f1"
  greater_is_better: true
  load_best_model_at_end: true
  seeds:
    - 42
    - 43
    - 44
  output_dir: "models/fine_tuned"
  logging_dir: "reports/training"

hub:
  # --push-to-hub turns this on. The repository comes from the variable named here and the
  # token from HF_TOKEN, never from this file; without both, the upload is skipped.
  push_to_hub: false
  repo_id_env: "HF_REPO_ID"
```

---

## 6. Pushing Model to Hugging Face Hub (Optional)

To upload the best checkpoint to the Hugging Face Hub:

1. Obtain a Write Access Token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. Set the token and the repository in the environment (nothing is hard-coded):
   ```bash
   export HF_TOKEN="your_hf_write_token"
   export HF_REPO_ID="your-username/your-model-name"
   ```
3. Run training with `--push-to-hub`:
   ```bash
   .venv/bin/python scripts/train.py --config configs/train.yaml --push-to-hub
   ```

The upload runs only after `run_summary.json` and `metrics.csv` are saved. Without `HF_TOKEN` or `HF_REPO_ID` it is skipped; if it fails, the error is printed and the saved results stay as they are. The repository is created private, with a model card that marks the weights **non-commercial**: they are a derivative of the Financial PhraseBank, licensed CC BY-NC-SA 3.0. The model trained on SEntFiN uploads elsewhere (section 7).

---

## 7. Fine-Tuning on SEntFiN

`configs/train_sentfin.yaml` trains the same base model, at the same revision and with the same hyperparameters, on the SEntFiN "single" train split (ADR-049). It differs from `configs/train.yaml` only in:

- `data`: `dataset: "sentfin_single"` and the files `data/benchmarks/sentfin/train.jsonl`, `val.jsonl` and `test.jsonl`. Each checkpoint, and the seed, is chosen on SEntFiN validation; SEntFiN test is used only for the final scores.
- `training.output_dir: "models/fine_tuned_sentfin"` and `training.logging_dir: "reports/training_sentfin"`, so the PhraseBank model's weights and results are never overwritten.
- `hub.repo_id_env: "HF_SENTFIN_REPO_ID"`: the upload goes to the repository that variable names. `scripts/train.py` refuses it when that is the repository `HF_REPO_ID` names.

Run it on a GPU with `notebooks/04_finetune_sentfin.ipynb`, as in Option A, with the secrets `HF_TOKEN`, `HF_SENTFIN_REPO_ID` and `HF_REPO_ID`. The notebook stops before training if the two repositories are the same. It evaluates every model, the PhraseBank model included: its weights are downloaded from `HF_REPO_ID` and kept only if their SHA-256 is the one in `reports/training/run_summary.json`. It downloads `finetune_sentfin_results.zip` and `finetune_sentfin_weights.zip`.

Locally:

```bash
.venv/bin/python scripts/train.py --config configs/train_sentfin.yaml
```

The registry loads the result as `fine_tuned_sentfin`, from `models/fine_tuned_sentfin/best` or from the folder `FINE_TUNED_SENTFIN_MODEL_PATH` names. The API does not offer it. The static site's Try a headline runs its int8 ONNX export in the visitor's browser (ADR-070, ADR-071).

The weights are licensed Apache-2.0, like the base model. The model card uploaded with them says that the training headlines are The Economic Times' text, published with their labels by SEntFiN's authors under the MIT licence, and carries their licence notice.

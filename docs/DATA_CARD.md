# Data Card: News Headline Sentiment & Rationale Benchmark

**Version**: 1.0.0  
**Authors**: Dhrupal  
**Date**: October 2026  
**License**: CC BY 4.0 / CC BY-NC-SA 3.0 (Financial PhraseBank Subset) / MIT (SEntFiN 1.0)

---

## 1. Dataset Summary

This repository references three dataset resources:

1. **Synthetic News Headline Development Set** (`data/benchmarks/synthetic_dev_set.jsonl`):
   - **Sample Count**: 300 author-written headlines.
   - **Nature**: Synthetic, author-written, for pipeline testing only, not a benchmark.
   - **Stratification**: 5 synthetic topic categories (`markets`, `tech`, `climate`, `politics`, `world`).
   - **Class Distribution**: 100 Positive, 100 Neutral, 100 Negative.
   - **Status**: Not sampled from wire feeds; created purely for test suite validation and integration testing. A set of fresh headlines labelled by two people was planned and has been dropped (ADR-047).

2. **Financial PhraseBank Benchmark Splits** (`data/benchmarks/financial_phrasebank/`):
<!-- BEGIN:generated:data_card_splits -->
   - **Total Samples**: 2,264 sentences in the 100% agreement subset (`Sentences_AllAgree`) of Malo et al. (2014).
   - **Fixed Splits** (`seed=42`): Train ($N=1,582$), Validation ($N=338$), Test ($N=342$). Split indices are archived in `splits.json`.
   - **Removed from train** (exact copies of evaluation sentences): id 625 (copy of validation id 626); id 1026 (copy of test id 1027).
   - **Near-duplicates, kept** (same text after this rule: lower-case, then keep only the letters a-z (drops numbers, spaces, punctuation); listed in `splits.json`): 3 test sentences match train sentences (test ids 165, 1534, 2154); 6 validation sentences match train sentences (validation ids 163, 173, 1110, 1528, 1532, 2160); validation 163 and test 165.
   - **Exact duplicates within one split, kept**: train ids 518 and 519; train ids 928 and 929; validation ids 1408 and 1409.
<!-- END:generated:data_card_splits -->

3. **SEntFiN 1.0** (`data/benchmarks/sentfin/`), in three sets: `single`, `agree` and `mixed`:
   - **Source**: Sinha, Kedas, Kumar and Malo (2022), *SEntFiN 1.0: Entity-aware sentiment analysis for financial news*, [doi:10.1002/asi.24634](https://doi.org/10.1002/asi.24634). Downloaded by `scripts/fetch_sentfin.py` from [pyRis/SEntFiN](https://github.com/pyRis/SEntFiN) at commit `eba4361` and checked against a fixed SHA-256. MIT licence; the notice is in `LICENSE` next to the data.
   - **Headlines**: Sampled by its authors from The Economic Times, 2011 to 2015. One outlet and an older period, so it does not stand for Indian financial news in general. Some headlines are about foreign companies and markets.
   - **Whose text**: The headlines are The Economic Times' text. This project relies on the release SEntFiN's authors published, under the MIT licence, and collects nothing from The Economic Times' site itself. That is why it uses SEntFiN while it collects no fresh headlines (ADR-047).
   - **Labels**: Three annotators labelled each company as positive, neutral or negative, thinking like investors. They settled disagreements by consensus, and the curator, one of the authors, decided only when that failed. The companies include indices, sectors and commodities. A regulator or government body is neutral by rule.
   - **A label describes a company, not the headline**: For `single` and `agree` this project uses the label its companies share as the label of the headline, which is an approximation. A `mixed` headline has no such label, so none is given.
<!-- BEGIN:generated:data_card_sentfin -->
   - **Rows**: 10,753 rows in `SEntFiN.csv`; 13 left out because their labels do not parse (ids 3615, 3783, 4909, 5014, 5321, 7226, 8167, 8202, 9624, 9824, 10269, 10355, 10621).
   - **`single`** (one company): 7,906 headlines: 2,837 positive, 2,693 neutral, 2,376 negative.
   - **Split of `single`** (`seed=42`, within each label): Train ($N=5,532$), Validation ($N=1,184$), Test ($N=1,190$).
   - **`agree`** (several companies, all with the same label; test only): 1,608 headlines: 523 positive, 752 neutral, 333 negative.
   - **`mixed`** (several companies whose labels differ; test only): 1,226 headlines, with no headline label. 156 have both a positive and a negative company.
   - **Near-duplicates** (same text after this rule: lower-case, then keep only the letters a-z (drops numbers, spaces, punctuation)): 85 groups in `single`, each kept on one side of the split; listed in `splits.json`.
   - **Moved to test**: 23 `single` headlines match one in `agree` or `mixed` under the same rule (ids 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 935, 1037, 1038, 1612, 8152).
   - **Repeated titles**: 67 rows repeat the exact title of an earlier row. 8 titles appear in `single` with two different labels, and both copies are kept: ids 1147 (neutral) and 4262 (negative), both in train; 3815 (negative) and 6139 (neutral), both in train; 3960 (neutral) and 9428 (negative), both in validation; 4528 (negative) and 6764 (neutral), both in validation; 5695 (neutral) and 8950 (negative), both in train; 5764 (neutral) and 9016 (negative), both in train; 6076 (neutral) and 9256 (negative), both in train; 6246 (neutral) and 9400 (negative), both in train.
   - **Overlap with the Financial PhraseBank**: none under the same rule, checked against the 2,262 sentences in its splits.
<!-- END:generated:data_card_sentfin -->

---

## 2. Dataset Composition & Schema

### Synthetic Development Set Schema
Each line in `data/benchmarks/synthetic_dev_set.jsonl` is a JSON record:
```json
{
  "id": 1,
  "text": "<headline text>",
  "label": "positive",
  "topic": "markets",
  "outlet": "SyntheticNews"
}
```

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | Integer | Unique identifier ($1 \le \text{id} \le 300$). |
| `text` | String | Synthetic news headline string. |
| `label` | String | Assigned sentiment label: `positive`, `neutral`, or `negative`. |
| `topic` | String | Topic category: `markets`, `tech`, `climate`, `politics`, or `world`. |
| `outlet` | String | Synthetic source attribution. |

### SEntFiN Schema
Each line of `train.jsonl`, `val.jsonl`, `test.jsonl` (the split of `single`), `agree.jsonl` and `mixed.jsonl` in `data/benchmarks/sentfin/` is a JSON record:

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | Integer | The row's `S No.` in `SEntFiN.csv`. |
| `text` | String | The headline. |
| `label` | String | The label its companies share: `positive`, `neutral`, or `negative`. Absent in `mixed.jsonl`. |
| `entities` | Object | Each company named in the headline, with its label. |

---

## 3. Annotation Protocol & Planned Work

### A. Annotation Tooling & Protocols
Tooling and database schemas for annotation are provided in the CLI:
- `newsent label`: Interactive CLI for single-annotator labeling.
- `newsent label-agreement`: Computes inter-annotator agreement metrics.

### B. Status
- The development set in `data/benchmarks/synthetic_dev_set.jsonl` is synthetic and author-written for pipeline verification only.
- The planned set of fresh headlines, to be labelled by two people, was dropped (ADR-047). No headline set uses this tooling now.

---

## 4. Intended Use

- **Primary Use**: Pipeline testing, CI test execution, and verification of inference, explainability, and database schemas.
- **Limitation**: Not an authentic benchmark; results on the synthetic development set do not represent real-world generalization performance.
- **SEntFiN**: `train` and `val` are for training and model selection. `test`, `agree` and `mixed` are for testing only.

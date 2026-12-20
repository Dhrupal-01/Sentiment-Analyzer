# Data Card: News Headline Sentiment & Rationale Benchmark

**Version**: 1.0.0  
**Authors**: Dhrupal  
**Date**: October 2026  
**License**: CC BY 4.0 / CC BY-NC-SA 3.0 (Financial PhraseBank Subset)

---

## 1. Dataset Summary

This repository references two dataset resources:

1. **Synthetic News Headline Development Set** (`data/benchmarks/synthetic_dev_set.jsonl`):
   - **Sample Count**: 300 author-written headlines.
   - **Nature**: Synthetic, author-written, for pipeline testing only, not a benchmark.
   - **Stratification**: 5 synthetic topic categories (`markets`, `tech`, `climate`, `politics`, `world`).
   - **Class Distribution**: 100 Positive, 100 Neutral, 100 Negative.
   - **Status**: Not sampled from wire feeds; created purely for test suite validation and integration testing. Authentic human in-domain benchmarking remains planned.

2. **Financial PhraseBank Benchmark Splits** (`data/benchmarks/financial_phrasebank/`):
<!-- BEGIN:generated:data_card_splits -->
   - **Total Samples**: 2,264 sentences in the 100% agreement subset (`Sentences_AllAgree`) of Malo et al. (2014).
   - **Fixed Splits** (`seed=42`): Train ($N=1,582$), Validation ($N=338$), Test ($N=342$). Split indices are archived in `splits.json`.
   - **Removed from train** (exact copies of evaluation sentences): id 625 (copy of validation id 626); id 1026 (copy of test id 1027).
   - **Near-duplicates, kept** (same text after this rule: lower-case, then keep only the letters a-z (drops numbers, spaces, punctuation); listed in `splits.json`): 3 test sentences match train sentences (test ids 165, 1534, 2154); 6 validation sentences match train sentences (validation ids 163, 173, 1110, 1528, 1532, 2160); validation 163 and test 165.
   - **Exact duplicates within one split, kept**: train ids 518 and 519; train ids 928 and 929; validation ids 1408 and 1409.
<!-- END:generated:data_card_splits -->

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

---

## 3. Annotation Protocol & Planned Work

### A. Annotation Tooling & Protocols
Tooling and database schemas for annotation are provided in the CLI:
- `newsent label`: Interactive CLI for single-annotator labeling.
- `newsent label-agreement`: Computes inter-annotator agreement metrics.

### B. Status
- The development set in `data/benchmarks/synthetic_dev_set.jsonl` is synthetic and author-written for pipeline verification only.
- Dual-annotation protocols and independent human reviews remain pending for future authentic benchmarking.

---

## 4. Intended Use

- **Primary Use**: Pipeline testing, CI test execution, and verification of inference, explainability, and database schemas.
- **Limitation**: Not an authentic benchmark; results on the synthetic development set do not represent real-world generalization performance.

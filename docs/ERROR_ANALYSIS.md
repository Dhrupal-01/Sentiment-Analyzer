# Error Analysis & Linguistic Failure Modes

## 1. Executive Summary

This document analyses the errors of the VADER lexicon baseline on the **Financial PhraseBank** test split ($N = 342$), the only evaluation run so far. Every example below is a Financial PhraseBank sentence that VADER misclassified, copied verbatim from `reports/eval/benchmark_results.json`.

No transformer model and no in-domain headline set has been evaluated yet, so nothing here describes how other models or news headlines behave.

Each error is assigned to one category by the rules in `src/news_sentiment/evaluation/error_analysis.py`:
1. **Neutral Reporting of Negative/Adverse Events**
2. **Negation**
3. **Domain-Specific Terms**
4. **Sarcasm & Scare Quotes**
5. **Mixed / Multi-Clause Sentiment**

Errors that match none of these rules fall into **Other**.

---

## 2. Error Categorization Taxonomy

The examples are VADER's own errors in each category. VADER scores a sentence from the words it finds in its lexicon; the last column names those words and their lexicon values.

| Taxonomy Category | Linguistic & Domain Mechanism | Example (Financial PhraseBank, VADER error) | What VADER Scored |
|---|---|---|---|
| **`neutral_reporting_of_negative_events`** | Objective reporting where the vocabulary contains adverse events, although the statement itself is neutral. | *"The latest result included per-share charges of 5 cents for stock compensation , 1 cent for research and development and 1 cent for strategic investments ."* (neutral, predicted negative) | *charges* (-1.1) is the only lexicon word. |
| **`negation`** | Negating particles (*not*, *no*, *no longer*) invert or qualify the clause valence. | *"The changes will take effect on 1 January 2010 , and they are not estimated to have an impact on the number of employees ."* (neutral, predicted positive) | *number* (+0.3) is the only lexicon word; *not* is too far from it to negate it. |
| **`domain_terms`** | Financial terminology whose everyday polarity differs from its financial meaning (*shares*, *outstanding*). | *"Following the registration , the number of issued and outstanding shares of Basware is 12,890,829 ."* (neutral, predicted positive) | *outstanding* (+3.0), *shares* (+1.2) and *number* (+0.3), all used here in their neutral financial sense. |
| **`sarcasm`** | Scare quotes or distancing words such as *so-called*. | *"RFID ( Radio Frequency Identification ) is a method of so-called intelligent transport , whereby information can be read and saved remotely ."* (neutral, predicted positive) | *intelligent* (+2.0) and *saved* (+1.8); *so-called* is not in the lexicon. |
| **`mixed_sentiment`** | Clauses joined by a contrast word (*but*, *however*, *while*) that pull in different directions. | *"However , the company saw its net profit for the third quarter down to EUR1 .4 m from EUR1 .5 m for the corresponding period of 2009 ."* (negative, predicted positive) | *profit* (+1.9) is the only lexicon word; *down* and *however* are not scored. |
| **`other`** | No category rule matched. | *"Net income from life insurance rose to EUR 16.5 mn from EUR 14.0 mn , and net income from non-life insurance to EUR 22.6 mn from EUR 15.2 mn in 2009 ."* (positive, predicted neutral) | No lexicon word, so the score is zero. |

---

## 3. Quantitative Error Distribution

The table below summarizes the quantitative breakdown of error categories produced by the evaluation harness (`scripts/evaluate.py`):

| Evaluation Benchmark | Model | Total Errors | Negation | Domain Terms | Sarcasm | Mixed Sentiment | Neutral Reporting | Other / Borderline |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Financial PhraseBank** | `vader` | 140 | 3 | 23 | 2 | 4 | 1 | 107 |

---

## 4. Case Studies (Financial PhraseBank)

Each explanation names the words VADER found in its lexicon and their values. VADER sums these values and normalizes the sum to a compound score in $[-1, 1]$.

### A. Negation

1. **Sentence**: *"No other ev3 devices were involved in this action ."*
   - **Ground Truth**: `neutral`
   - **VADER Prediction**: `negative` (compound $-0.296$)
   - **Why**: The whole score comes from *No* ($-1.2$), the only word in the lexicon. *action* is not in the lexicon. The sentence states that no other devices were affected, which is neutral, but VADER scores *No* as a negative word on its own.

2. **Sentence**: *"Besides , as there is no depositor preference in Finland , senior debt and deposits rank on a par , which is also taken into consideration , the agency added ."*
   - **Ground Truth**: `neutral`
   - **VADER Prediction**: `negative` (compound $-0.5719$)
   - **Why**: Two lexicon words carry the score: *no* ($-1.2$) and *debt* ($-1.5$). *preference*, *par* and *consideration* are not in the lexicon. In this sentence, *debt* names a class of liabilities and *no* describes a legal rule, so neither expresses sentiment.

### B. Mixed Sentiment

1. **Sentence**: *"Metsaliitto , however , narrowed its net loss for the second quarter of 2007 to 5.0 mln euro $ 6.9 mln from 61 mln euro $ 83.7 mln a year ago ."*
   - **Ground Truth**: `positive`
   - **VADER Prediction**: `negative` (compound $-0.3182$)
   - **Category**: `mixed_sentiment`, because the sentence contains *however*.
   - **Why**: The whole score comes from *loss* ($-1.3$). *narrowed* and *however* are not in the lexicon, so VADER cannot see that the loss shrank, which is good news.

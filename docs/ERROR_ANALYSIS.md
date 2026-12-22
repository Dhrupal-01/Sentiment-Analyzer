# Error Analysis & Linguistic Failure Modes

## 1. Executive Summary

Sections 1 to 4 analyse the errors of the VADER lexicon baseline on the **Financial PhraseBank** test split ($N = 342$). Section 5 covers the fine-tuned model's errors on the same split. Every example below is a Financial PhraseBank sentence copied verbatim from `reports/eval/benchmark_results.json`.

No in-domain headline set has been evaluated yet, so nothing here describes how news headlines behave.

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

---

## 5. Fine-Tuned Model Errors (Financial PhraseBank)

The fine-tuned model (best seed) misclassifies 9 of the 342 test sentences. The labels below are from `reports/eval/benchmark_results.json`; the group counts are from `reports/error_analysis/comparison_patterns.json`, written by `scripts/comparison_patterns.py`.

Everything in this section is a hypothesis. The sample is tiny, and the patterns were found after seeing the errors. No attribution method was run on these sentences, so which words the model relied on is not measured.

1. **372** (negative, predicted positive): *"ADP News - Apr 22 , 2009 - Finnish business information systems developer Solteq Oyj HEL : STQ1V said today its net loss widened to EUR 189,000 USD 245,000 for the first quarter of 2009 from EUR 10,000 for the same peri"*
2. **539** (neutral, predicted positive): *"Amanda said that it had already made a USD5 .0 m investment commitment in Russia Partners II fund in July 2005 ."*
3. **810** (positive, predicted negative): *"The refining margin for the year was $ 13.39 - bbl , compared to $ 10.46 - bbl in the prior year ."*
4. **848** (positive, predicted neutral): *"The company is well positioned in Brazil and Uruguay ."*
5. **879** (positive, predicted negative): *"Quarterly diluted EPS on continuing operations came in at 0.21 eur , compared with last year 's 0.12 eur ."*
6. **1897** (negative, predicted positive): *"Finnish textiles and clothing group Marimekko Oyj posted a net profit of 7.99 mln euro $ 10.4 mln for 2006 , compared to 8.4 mln euro $ 10.9 mln for 2005 ."*
7. **1926** (neutral, predicted negative): *"The company reported a profit of 800,000 euro ($ 1.2 mln)on the sale of its Varesvuo Partners sub-group and a loss of 400,000 euro $ 623,000 caused by the sale of its program production subsidiary Oy Filmiteollisuus Fine Ab ."*
8. **2067** (neutral, predicted negative): *"Typically , the transmission power level can be decreased when the interference noise is above a predefined value ."*
9. **2074** (positive, predicted negative): *"Key shareholders of Finnish IT services provider TietoEnator Oyj on Friday rejected a hostile EUR1 .08 billion $ 1.67 billion offer from buyout shop Nordic Capital , giving new life to a possible counter offer from Blackstone Group LP and Norwegian telecom Telenor ASA ."*

### A. Comparing this year's figure with last year's

The clearest pattern is comparing this year's figure with last year's when no word gives the direction (810, 879, 1897). All three swap positive and negative. The other six errors don't fit this.

The rule in `src/news_sentiment/evaluation/comparison_patterns.py` makes "no word gives the direction" exact: a sentence with two figures and a comparison marker, no direction word, and no loss set against a profit is `number_only`. It finds 4 such test sentences, and 3 of them are 810, 879 and 1897; the fourth, 833, is classified correctly. Of the 62 comparisons with a direction word, 1 is an error (372), and the 4 that set a loss against a profit have none. The rule was written after seeing these nine errors, so on this split it describes them and does not test the pattern. ADR-045 sets the test for Phase 2. It has been run on the fine-tuned model's predictions for every SEntFiN `single` headline, with the rule frozen at `e52d413`: SEntFiN has fewer `number_only` headlines than the minimum ADR-045 sets, so the report gives the counts and makes no claim (`reports/error_analysis/sentfin_comparison_patterns.json`).

### B. 372: the direction word is there, but the noun decides

372 has a direction word, "widened", so it is not a number-only comparison. Whether widening is good or bad depends on the noun: a net loss that widens is bad news, and the model predicted positive. The opposite case, 342 (*"narrowed its net loss"*), is classified correctly.

### C. Single words (a second, weaker hypothesis)

539, 1926, 2067 and 2074 may follow single words rather than what the sentence says: *"investment commitment"* in 539 (predicted positive), *"loss"* in 1926 (predicted negative), *"decreased"* and *"interference noise"* in 2067 (predicted negative), and *"rejected"* and *"hostile"* in 2074 (predicted negative, though shareholders rejecting the offer is labelled positive). This rests on these few sentences alone and was also found after seeing the errors. 848 fits neither hypothesis.

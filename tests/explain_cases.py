"""Sentences whose words split differently across tokenizers: 13.1, company's, S&P, non-life.

All come from the Financial PhraseBank train split. PhraseBank is pre-tokenized and writes
"company 's"; COMPANYS removes that one space so the attached form "company's" is covered.
"""

DECIMAL = (
    "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period "
    "in 2007 representing 7.7 % of net sales ."
)
AMPERSAND = (
    "Technical indicators for the stock are bullish and S&P gives NOK a positive 4 STARS "
    "out of 5 buy ranking ."
)
HYPHEN = (
    "Net income from life insurance rose to EUR 16.5 mn from EUR 14.0 mn , and net income "
    "from non-life insurance to EUR 22.6 mn from EUR 15.2 mn in 2009 ."
)
COMPANYS = "At the end of March 2009 , the company's loans amounted to EUR 10.113 mn ."

TRICKY_SENTENCES = [DECIMAL, AMPERSAND, HYPHEN, COMPANYS]

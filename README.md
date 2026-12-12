# Amazon Review Sentiment Analysis (VADER vs TextBlob)

Do the words in a review match the stars the customer gave? This project scores
Amazon food reviews with two popular lexicon-based NLP tools, **VADER** and
**TextBlob**, and measures how well each one agrees with the star ratings and
with each other.

> Built during my Data Analytics internship at CodTech IT Solutions
> (July–August 2024), then refactored into a reproducible project.

## What it does

1. **Loads and cleans** the data: drops missing/duplicate reviews, optional sampling.
2. **NLTK demo**: tokenization, part-of-speech tagging and named-entity recognition on a sample review.
3. **Scores every review** with VADER (`neg / neu / pos / compound`) and TextBlob (`polarity / subjectivity`).
4. **Turns scores into labels** (Positive / Neutral / Negative) and compares them with labels derived from star ratings.
5. **Visualises** distributions, trends over time, word clouds and tool-vs-rating agreement.

## Dataset

[Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Kaggle, ~568k reviews).
Download `Reviews.csv` and place it in the `data/` folder. The file is not
included in this repo because of its size.

Columns used: `Id`, `Score` (1–5 stars), `Text`, `Time` (UNIX timestamp).

## Getting started

```bash
git clone https://github.com/Chaitali2004/CodTech---Task2.git
cd CodTech---Task2
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt

# quick run on 20,000 random reviews (about a minute)
python sentiment_analysis.py --data data/Reviews.csv --sample 20000

# full dataset (slower, VADER + TextBlob on ~568k reviews)
python sentiment_analysis.py --data data/Reviews.csv
```

Needed NLTK data is downloaded automatically on first run.

**Output**

| Path | Contents |
|---|---|
| `outputs/figures/` | 9 charts (PNG) |
| `outputs/reviews_with_sentiment.csv` | Original data plus all sentiment scores and labels |
| console | Headline statistics (correlations, agreement %) |

## Results

<!-- Run the script, then copy the numbers it prints into this table. -->

| Metric | Value |
|---|---|
| Reviews analysed | _fill in_ |
| Reviews rated 4–5 stars | _fill in_ % |
| Correlation: VADER vs stars | _fill in_ |
| Correlation: TextBlob vs stars | _fill in_ |
| VADER label matches star label | _fill in_ % |
| TextBlob label matches star label | _fill in_ % |
| VADER and TextBlob agree | _fill in_ % |

### Sample figures

| | |
|---|---|
| ![Ratings](outputs/figures/01_rating_distribution.png) | ![VADER by rating](outputs/figures/02_vader_compound_by_rating.png) |
| ![Over time](outputs/figures/05_sentiment_over_time.png) | ![Word clouds](outputs/figures/06_wordclouds.png) |
| ![VADER vs TextBlob](outputs/figures/08_vader_vs_textblob.png) | ![Agreement](outputs/figures/09_agreement_with_stars.png) |

## Key findings

*(Update these with your own numbers after running.)*

- **Sentiment follows stars.** Mean VADER compound score rises steadily from 1-star to 5-star reviews.
- **Positive skew.** Most reviews are 4–5 stars, so the score distribution leans positive. This is typical of review data, where satisfied customers are more likely to leave a review.
- **Neutral and mixed reviews are hardest.** 3-star reviews often mix praise and complaints, and both tools struggle to label them.
- **Tools mostly agree on direction** (positive vs negative), but differ in magnitude because they use different lexicons and rules.

## Methods and limitations

- **VADER** is a rule-based, lexicon tool tuned for social-media text. It handles
  negation, capitalisation, punctuation and intensifiers.
- **TextBlob** (default `PatternAnalyzer`) is also lexicon-based; it averages word
  polarities and does not use machine learning out of the box.
- Star ratings are only a proxy for true sentiment: sarcasm, mixed opinions and
  product-quality complaints written in polite language can all mislead lexicon tools.
- Reviews are not de-HTML-ed beyond stop-word filtering (e.g. `<br />` tags appear in the raw text).

## Ideas for next steps

- Train a supervised classifier (TF-IDF + Logistic Regression) and compare it with VADER/TextBlob.
- Try a transformer model (e.g. a DistilBERT sentiment pipeline) on a sample.
- Topic modelling (LDA) on negative reviews to find common complaints.
- Wrap results in a Streamlit dashboard.

## Project structure

```
.
├── sentiment_analysis.py    # main script
├── requirements.txt
├── data/                    # put Reviews.csv here (git-ignored)
└── outputs/
    └── figures/             # generated charts
```

## About

**Chaitali Jain**: Data Analytics intern, CodTech IT Solutions (ID: CT6WDS1358), mentor: Muzammil Ahmed.

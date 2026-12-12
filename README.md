# Amazon Review Sentiment Analysis (VADER vs TextBlob)

Do the words in a review match the stars the customer gave? This project analyses
Amazon food reviews with Natural Language Processing (NLP), scoring each review with
**VADER** and **TextBlob** and visualising how sentiment relates to star ratings and time.

## Internship Details

| | |
|---|---|
| **Name** | Chaitali Jain |
| **Company** | CodTech IT Solutions |
| **Intern ID** | CT6WDS1358 |
| **Domain** | Data Analytics |
| **Duration** | July – August 2024 |
| **Mentor** | Muzammil Ahmed |

## Project Overview

The goal is to clean and preprocess review text, measure sentiment with two different
tools, and visualise the results to find patterns in how customers express satisfaction.

**Key objectives**

- **Data loading and exploration:** load the dataset and inspect its structure.
- **Data cleaning:** check for missing values and prepare the text.
- **Tokenization and POS tagging:** basic NLP preprocessing with NLTK.
- **Sentiment analysis:** score every review with VADER and TextBlob.
- **Visualization:** chart the scores by rating, over time and by frequent words.

## Tools and Libraries

Python, pandas, NumPy, NLTK, TextBlob, VADER, Matplotlib, Seaborn, WordCloud, tqdm

## Dataset

The data is the Amazon Fine Food Reviews dataset (`Reviews.csv`), containing review text,
star rating (1–5) and timestamp.

![Dataset preview](https://github.com/user-attachments/assets/c213f5c4-a1ed-461d-850d-d7f1b64d3b32)

## Analysis Steps

1. Import required libraries and set the plotting style
2. Read the data and display basic information
3. Exploratory data analysis
4. NLTK tokenization, POS tagging and named-entity recognition
5. Sentiment scoring with VADER and TextBlob
6. Visualisation and comparison

## Exploratory Data Analysis

### 1. Rating analysis

![Rating value counts](https://github.com/user-attachments/assets/c74227dc-2025-4a3f-88a6-75aead9cedf7)

### 2. Review count by star rating

![Review count by star rating](https://github.com/user-attachments/assets/755d14cc-4c75-4ac8-b304-6daa67c42e47)

### 3. NLTK tokenization, tagging and named-entity recognition

The script tokenizes a sample review, tags each word's part of speech and extracts named entities.

![NLTK tokenization and tagging](https://github.com/user-attachments/assets/530d8ea1-8066-42ac-bd16-0ea0389770ca)

## Sentiment Analysis and Visualization

### 1. VADER results by star rating

![VADER scores by star rating](https://github.com/user-attachments/assets/cdd38e21-3d69-4df9-aa38-a04f7844bf18)

### 2. Distribution of sentiment scores

![Distribution of compound scores](https://github.com/user-attachments/assets/7c3a2415-cba0-4311-9247-9c523be362c8)

### 3. Time series analysis

Monthly average sentiment over time.

![Average sentiment over time](https://github.com/user-attachments/assets/1a845404-e375-4396-9b8f-5e33a12e00e4)

### 4. Word cloud of the most frequent words

![Word cloud](https://github.com/user-attachments/assets/3cdfa9bb-7853-4867-a64e-3b0028e8ed32)

### 5. Average sentiment scores by rating

![Average sentiment by rating](https://github.com/user-attachments/assets/07a4a2be-3b9f-4b5c-ac00-ad2893790a1b)

### 6. VADER vs TextBlob

![VADER vs TextBlob comparison](https://github.com/user-attachments/assets/f9095a87-52c1-4f6c-80e7-06f1357ffa07)

## Key Findings

- **Sentiment follows star ratings.** Higher-rated reviews have higher VADER compound
  scores and higher TextBlob polarity, while low-rated reviews score negative on both.
- **The distribution leans positive.** Most reviews are positive, which is common in
  review data because satisfied customers are more likely to write one.
- **Sentiment changes over time.** Monthly averages show how overall sentiment moves,
  which could be linked to product or service changes.
- **The word cloud shows common topics.** Frequent words point to the main themes
  customers discuss, giving context to the numeric scores.
- **VADER and TextBlob mostly agree on direction** (positive vs negative) but differ in
  magnitude, because they use different lexicons and rules.

## Limitations

- Both tools are **lexicon-based**. TextBlob's default analyzer does not use machine
  learning, and neither tool reliably handles sarcasm or mixed opinions.
- Star ratings are only a proxy for true sentiment.
- 3-star reviews often mix praise and complaints and are the hardest to classify.

## Future Improvements

- Train a supervised classifier (TF-IDF + Logistic Regression) and compare it with VADER and TextBlob.
- Try a transformer model (e.g. DistilBERT) on a sample of reviews.
- Remove stop-words and HTML tags (like `<br />`) before building the word cloud.
- Use topic modelling (LDA) to find the most common complaints in negative reviews.
- Build an interactive dashboard with Streamlit.

## How to Run

```bash
pip install pandas numpy matplotlib seaborn nltk textblob wordcloud tqdm
```

1. Download `Reviews.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews).
2. Update the file path at the top of `Task-2` to where you saved it.
3. Run the script: `python Task-2`

## Conclusion

This project shows that NLP techniques can be applied to Amazon reviews to extract
meaningful insight into customer sentiment. Comparing VADER and TextBlob showed that
review sentiment tracks star ratings, that the data is skewed positive, and that the two
tools broadly agree on direction while differing in magnitude.

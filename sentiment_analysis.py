"""
Amazon Fine Food Reviews - Sentiment Analysis
=============================================
Compares two lexicon-based sentiment tools (VADER and TextBlob) on Amazon
reviews and checks how well each one agrees with the customers' star ratings.

Usage
-----
    python sentiment_analysis.py --data data/Reviews.csv
    python sentiment_analysis.py --data data/Reviews.csv --sample 20000
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files; works without a display
import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from nltk.sentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from tqdm import tqdm
from wordcloud import STOPWORDS, WordCloud

sns.set_theme(style="whitegrid")
tqdm.pandas()

REQUIRED_NLTK = [
    "punkt",
    "punkt_tab",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "maxent_ne_chunker",
    "maxent_ne_chunker_tab",
    "words",
    "vader_lexicon",
]


# --------------------------------------------------------------------------
# Setup & loading
# --------------------------------------------------------------------------
def download_nltk_data():
    """Download the NLTK resources the script needs (quietly, once)."""
    for pkg in REQUIRED_NLTK:
        nltk.download(pkg, quiet=True)


def load_data(path, sample=None, seed=42):
    """Load the reviews CSV, drop unusable rows and optionally sub-sample."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")

    required = {"Id", "Score", "Text", "Time"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}")

    print("\nMissing values per column:")
    print(df.isnull().sum()[df.isnull().sum() > 0].to_string() or "none")

    df = df.dropna(subset=["Text", "Score"]).drop_duplicates(subset=["Id"])
    df["Text"] = df["Text"].astype(str)

    if sample and sample < len(df):
        df = df.sample(sample, random_state=seed).reset_index(drop=True)
        print(f"Using a random sample of {len(df):,} reviews")
    return df


# --------------------------------------------------------------------------
# NLP demo & scoring
# --------------------------------------------------------------------------
def nltk_demo(text):
    """Show tokenization, POS tagging and named-entity recognition on one review."""
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    print("\n--- NLTK demo ---")
    print("Sample review:", text[:200], "...")
    print("First 10 tokens:", tokens[:10])
    print("First 10 POS tags:", tagged[:10])
    print("Named entities:")
    nltk.chunk.ne_chunk(tagged).pprint()


def add_sentiment_scores(df):
    """Add VADER (neg/neu/pos/compound) and TextBlob (polarity/subjectivity) columns."""
    sia = SentimentIntensityAnalyzer()

    print("\nScoring with VADER...")
    vader = df["Text"].progress_apply(sia.polarity_scores).apply(pd.Series)
    df = pd.concat([df, vader], axis=1)

    print("Scoring with TextBlob...")
    blobs = df["Text"].progress_apply(lambda t: TextBlob(t).sentiment)
    df["textblob_polarity"] = blobs.apply(lambda s: s.polarity)
    df["textblob_subjectivity"] = blobs.apply(lambda s: s.subjectivity)
    return df


def add_labels(df):
    """Turn scores into Positive / Neutral / Negative labels.

    - Star rating : 4-5 = Positive, 3 = Neutral, 1-2 = Negative
    - VADER       : standard thresholds, compound >= 0.05 / <= -0.05
    - TextBlob    : polarity > 0.05 / < -0.05 (same band for a fair comparison)
    """

    def from_stars(s):
        return "Positive" if s >= 4 else "Negative" if s <= 2 else "Neutral"

    def from_score(x):
        return "Positive" if x >= 0.05 else "Negative" if x <= -0.05 else "Neutral"

    df["star_label"] = df["Score"].apply(from_stars)
    df["vader_label"] = df["compound"].apply(from_score)
    df["textblob_label"] = df["textblob_polarity"].apply(from_score)
    return df


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def summarize(df):
    """Print the headline numbers used in the README and return them as a dict."""
    order = ["Positive", "Neutral", "Negative"]
    stats = {
        "reviews": len(df),
        "pct_4_5_stars": (df["Score"] >= 4).mean() * 100,
        "corr_vader_stars": df["compound"].corr(df["Score"]),
        "corr_textblob_stars": df["textblob_polarity"].corr(df["Score"]),
        "corr_vader_textblob": df["compound"].corr(df["textblob_polarity"]),
        "acc_vader": (df["vader_label"] == df["star_label"]).mean() * 100,
        "acc_textblob": (df["textblob_label"] == df["star_label"]).mean() * 100,
        "agree_vader_textblob": (df["vader_label"] == df["textblob_label"]).mean() * 100,
    }

    print("\n=== Headline results ===")
    print(f"Reviews analysed                : {stats['reviews']:,}")
    print(f"Reviews rated 4-5 stars         : {stats['pct_4_5_stars']:.1f}%")
    print(f"Correlation VADER vs stars      : {stats['corr_vader_stars']:.3f}")
    print(f"Correlation TextBlob vs stars   : {stats['corr_textblob_stars']:.3f}")
    print(f"Correlation VADER vs TextBlob   : {stats['corr_vader_textblob']:.3f}")
    print(f"VADER label matches star label  : {stats['acc_vader']:.1f}%")
    print(f"TextBlob label matches stars    : {stats['acc_textblob']:.1f}%")
    print(f"VADER and TextBlob agree        : {stats['agree_vader_textblob']:.1f}%")

    print("\nAverage scores by star rating:")
    print(
        df.groupby("Score")[["pos", "neu", "neg", "compound", "textblob_polarity"]]
        .mean()
        .round(3)
        .to_string()
    )
    print("\nVADER label distribution (%):")
    print((df["vader_label"].value_counts(normalize=True)[order] * 100).round(1).to_string())
    return stats


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def save(fig_dir, name):
    plt.tight_layout()
    plt.savefig(fig_dir / name, dpi=150)
    plt.close()
    print(f"  saved {name}")


def make_plots(df, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    print("\nSaving figures...")

    # 1. Star rating distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Score", color="#4C72B0")
    plt.title("Number of Reviews by Star Rating")
    plt.xlabel("Star rating")
    plt.ylabel("Reviews")
    save(fig_dir, "01_rating_distribution.png")

    # 2. VADER compound score by star rating
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="Score", y="compound", color="#55A868")
    plt.title("VADER Compound Score by Star Rating")
    plt.xlabel("Star rating")
    plt.ylabel("Mean compound score")
    save(fig_dir, "02_vader_compound_by_rating.png")

    # 3. VADER pos / neu / neg by star rating
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, col, title, colour in zip(
        axs, ["pos", "neu", "neg"], ["Positive", "Neutral", "Negative"],
        ["#55A868", "#8C8C8C", "#C44E52"],
    ):
        sns.barplot(data=df, x="Score", y=col, ax=ax, color=colour)
        ax.set_title(title)
        ax.set_xlabel("Star rating")
    axs[0].set_ylabel("Mean score")
    save(fig_dir, "03_vader_pos_neu_neg.png")

    # 4. Distribution of compound scores
    plt.figure(figsize=(10, 5))
    sns.histplot(df["compound"], bins=30, kde=True, color="#4C72B0")
    plt.title("Distribution of VADER Compound Scores")
    plt.xlabel("Compound score")
    save(fig_dir, "04_compound_distribution.png")

    # 5. Sentiment over time (monthly mean)
    ts = df.assign(date=pd.to_datetime(df["Time"], unit="s")).set_index("date")
    monthly = ts["compound"].resample("MS").mean()
    plt.figure(figsize=(12, 5))
    monthly.plot(color="#4C72B0")
    plt.title("Average VADER Sentiment Over Time (Monthly)")
    plt.ylabel("Mean compound score")
    plt.xlabel("")
    save(fig_dir, "05_sentiment_over_time.png")

    # 6. Word clouds - positive vs negative reviews
    extra_stop = {"br", "href", "amp", "one", "get", "will", "us", "also", "really"}
    stop = STOPWORDS | extra_stop
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    for ax, label, cmap in zip(axs, ["Positive", "Negative"], ["Greens", "Reds"]):
        text = " ".join(df.loc[df["star_label"] == label, "Text"])
        if not text.strip():
            ax.axis("off")
            continue
        wc = WordCloud(width=800, height=500, background_color="white", colormap=cmap,
                       stopwords=stop, random_state=21, max_words=100).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(f"Most frequent words: {label} reviews (4-5 / 1-2 stars)")
        ax.axis("off")
    save(fig_dir, "06_wordclouds.png")

    # 7. Average sentiment by rating
    avg = df.groupby("Score")[["pos", "neu", "neg", "compound"]].mean()
    avg.plot(kind="bar", figsize=(10, 6), rot=0)
    plt.title("Average VADER Scores by Star Rating")
    plt.xlabel("Star rating")
    plt.ylabel("Mean score")
    save(fig_dir, "07_avg_scores_by_rating.png")

    # 8. VADER vs TextBlob distributions
    plt.figure(figsize=(11, 5.5))
    sns.histplot(df["compound"], color="#4C72B0", label="VADER (compound)", kde=True, alpha=0.5)
    sns.histplot(df["textblob_polarity"], color="#C44E52", label="TextBlob (polarity)", kde=True, alpha=0.5)
    plt.title("VADER vs TextBlob Score Distributions")
    plt.xlabel("Sentiment score (-1 to +1)")
    plt.legend()
    save(fig_dir, "08_vader_vs_textblob.png")

    # 9. How closely do tools match the star-derived label? (confusion matrices)
    order = ["Positive", "Neutral", "Negative"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, name in zip(axs, ["vader_label", "textblob_label"], ["VADER", "TextBlob"]):
        cm = pd.crosstab(df["star_label"], df[col], normalize="index").reindex(
            index=order, columns=order, fill_value=0) * 100
        sns.heatmap(cm, annot=True, fmt=".0f", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(f"{name} label vs star-rating label (% of each row)")
        ax.set_xlabel(f"{name} prediction")
        ax.set_ylabel("Star-rating label")
    save(fig_dir, "09_agreement_with_stars.png")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Amazon review sentiment analysis")
    parser.add_argument("--data", default="data/Reviews.csv", help="path to Reviews.csv")
    parser.add_argument("--sample", type=int, default=None,
                        help="analyse a random sample of N reviews (faster)")
    parser.add_argument("--out", default="outputs", help="output folder")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    download_nltk_data()
    df = load_data(args.data, sample=args.sample)
    nltk_demo(df["Text"].iloc[min(50, len(df) - 1)])
    df = add_sentiment_scores(df)
    df = add_labels(df)
    summarize(df)
    make_plots(df, out / "figures")

    csv_path = out / "reviews_with_sentiment.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nScored data saved to {csv_path}")


if __name__ == "__main__":
    main()

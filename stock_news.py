"""Yahoo Finance news retrieval and FinBERT sentiment helpers."""
import re
from urllib.parse import urlparse

import pandas as pd

from data_loader import _yahoo_session
from nifty50 import NIFTY50_STOCKS


FINBERT_MODEL = "ProsusAI/finbert"
SENTIMENT_ORDER = ("Positive", "Negative", "Neutral")


def _article_content(item):
    content = item.get("content")
    return content if isinstance(content, dict) else item


def _publication_time(value):
    if isinstance(value, (int, float)):
        return pd.to_datetime(value, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(value, utc=True, errors="coerce")


def _article_url(content, item):
    for key in ("canonicalUrl", "clickThroughUrl"):
        candidate = content.get(key)
        if isinstance(candidate, dict):
            candidate = candidate.get("url")
        if candidate:
            parsed = urlparse(str(candidate))
            if parsed.scheme in ("http", "https") and parsed.netloc:
                return str(candidate)
    candidate = item.get("link") or item.get("url")
    if candidate:
        parsed = urlparse(str(candidate))
        if parsed.scheme in ("http", "https") and parsed.netloc:
            return str(candidate)
    return ""


def normalize_yahoo_news(items, limit=50):
    """Normalize Yahoo Finance's current and legacy article formats."""
    normalized = []
    seen = set()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        content = _article_content(item)
        headline = str(content.get("title") or item.get("title") or "").strip()
        provider = content.get("provider")
        provider_name = (
            provider.get("displayName")
            if isinstance(provider, dict)
            else provider
        )
        source = str(
            provider_name
            or item.get("publisher")
            or item.get("source")
            or ""
        ).strip()
        published = _publication_time(
            content.get("pubDate")
            or item.get("providerPublishTime")
            or item.get("published")
        )
        if not headline or not source or pd.isna(published):
            continue

        identity = (headline.casefold(), source.casefold(), published.isoformat())
        if identity in seen:
            continue
        seen.add(identity)
        summary = str(content.get("summary") or item.get("summary") or "")
        summary = re.sub(r"\s+", " ", summary).strip()
        normalized.append({
            "Headline": headline,
            "Published at": published.tz_convert("Asia/Kolkata"),
            "Source": source,
            "URL": _article_url(content, item),
            "Summary": summary,
        })

    normalized.sort(key=lambda article: article["Published at"], reverse=True)
    return normalized[:max(0, int(limit))]


def fetch_company_news(ticker, limit=50):
    """Fetch actual Yahoo Finance articles for one configured NIFTY 50 ticker."""
    if ticker not in {symbol for _, symbol in NIFTY50_STOCKS}:
        raise ValueError(f"{ticker!r} is not a configured NIFTY 50 ticker.")

    import yfinance as yf

    with _yahoo_session() as session:
        stock = yf.Ticker(ticker, session=session)
        fetch_news = getattr(stock, "get_news", None)
        items = fetch_news(count=limit) if callable(fetch_news) else stock.news
    return normalize_yahoo_news(items, limit=limit)


def load_finbert_model():
    """Load the pretrained ProsusAI FinBERT tokenizer and sequence classifier."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL)
    model.eval()
    return tokenizer, model


def score_finbert_texts(texts, tokenizer, model):
    """Return FinBERT probabilities, labels, and signed polarity scores."""
    import torch

    if not texts:
        return []
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**encoded).logits
        probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

    label_names = model.config.id2label
    labels = {
        str(label_names[index]).strip().lower(): index
        for index in range(len(label_names))
    }
    if not set(("positive", "negative", "neutral")).issubset(labels):
        raise ValueError(
            f"{FINBERT_MODEL} returned unsupported sentiment labels: "
            f"{sorted(labels)}"
        )

    results = []
    for scores in probabilities:
        positive = float(scores[labels["positive"]])
        negative = float(scores[labels["negative"]])
        neutral = float(scores[labels["neutral"]])
        sentiment = max(
            (("Positive", positive), ("Negative", negative), ("Neutral", neutral)),
            key=lambda item: item[1],
        )[0]
        results.append({
            "Sentiment": sentiment,
            "Confidence": max(positive, negative, neutral),
            "Net sentiment": positive - negative,
            "Positive probability": positive,
            "Negative probability": negative,
            "Neutral probability": neutral,
        })
    return results


def summarize_sentiment(scored_articles):
    """Build overall class shares and a daily mean FinBERT polarity trend."""
    articles = pd.DataFrame(scored_articles)
    if articles.empty:
        distribution = pd.DataFrame({
            "Sentiment": SENTIMENT_ORDER,
            "Articles": [0, 0, 0],
            "Share (%)": [0.0, 0.0, 0.0],
        })
        return distribution, pd.DataFrame(
            columns=["Date", "Net sentiment", "Articles"]
        )

    counts = articles["Sentiment"].value_counts()
    total = len(articles)
    distribution = pd.DataFrame({
        "Sentiment": SENTIMENT_ORDER,
        "Articles": [int(counts.get(sentiment, 0)) for sentiment in SENTIMENT_ORDER],
    })
    distribution["Share (%)"] = distribution["Articles"] / total * 100

    published = pd.to_datetime(articles["Published at"], utc=True, errors="coerce")
    articles = articles.loc[published.notna()].copy()
    articles["Date"] = published.loc[published.notna()].dt.tz_convert(
        "Asia/Kolkata"
    ).dt.date
    trend = (
        articles.groupby("Date", as_index=False)
        .agg(
            **{
                "Net sentiment": ("Net sentiment", "mean"),
                "Articles": ("Headline", "count"),
            }
        )
        .sort_values("Date")
    )
    return distribution, trend

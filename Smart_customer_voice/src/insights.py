"""Business analytics on analyzed feedback: KPIs, problems, keywords, trends, spikes."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.config import NOT_COMPLAINT, SENTIMENTS


def has_dates(df): return df["review_date"].notna().any()
def has_products(df): return df["product"].nunique() > 1
def negatives(df): return df[df["sentiment"] == "Negative"]


def compute_kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    counts = df["sentiment"].value_counts()
    pct = lambda s: round(100 * counts.get(s, 0) / n, 1) if n else 0.0
    rating = df["rating"].mean() if df["rating"].notna().any() else None
    return {"total": int(n), "positive_pct": float(pct("Positive")), "neutral_pct": float(pct("Neutral")),
            "negative_pct": float(pct("Negative")), "net_sentiment": round(float(pct("Positive") - pct("Negative")), 1),
            "avg_rating": None if rating is None else round(float(rating), 2),
            "avg_confidence": round(float(df["sentiment_confidence"].mean()), 3) if n else 0.0}


GENERIC = {"not", "very", "too", "but", "no", "ordered", "order", "orders", "bought", "buy", "buying", "get",
           "got", "would", "also", "really", "item", "product", "one", "even", "just", "like", "back", "took"}


def top_keywords(texts, n=15, ngram_range=(1, 1), min_df=2) -> pd.DataFrame:
    texts = [t for t in texts if isinstance(t, str) and t.strip()]
    if len(texts) < 2:
        return pd.DataFrame(columns=["term", "count"])
    try:
        vec = CountVectorizer(ngram_range=ngram_range, min_df=min(min_df, len(texts)))
        m = vec.fit_transform(texts)
    except ValueError:
        return pd.DataFrame(columns=["term", "count"])
    counts = np.asarray(m.sum(axis=0)).ravel()
    out = pd.DataFrame({"term": vec.get_feature_names_out(), "count": counts})
    out = out[~out["term"].map(lambda t: all(w in GENERIC for w in t.split()))]   # drop filler terms
    return out.sort_values("count", ascending=False).head(n).reset_index(drop=True)


def sentiment_distribution(df):
    return df["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0).rename_axis("sentiment").reset_index(name="count")


def complaint_counts(df) -> pd.DataFrame:
    neg = negatives(df)
    c = neg["complaint_category"].value_counts().rename_axis("category").reset_index(name="count")
    c["share_pct"] = (100 * c["count"] / max(len(neg), 1)).round(1)
    return c


def most_negative_feedback(df, n=10) -> pd.DataFrame:
    cols = [c for c in ["review_date", "product", "rating", "complaint_category", "neg_score", "review_text"] if c in df]
    return negatives(df).sort_values(["neg_score", "rating"], ascending=[False, True]).head(n)[cols]


def product_performance(df) -> pd.DataFrame:
    def top_complaint(s):
        s = s[s != NOT_COMPLAINT]
        return s.mode().iloc[0] if len(s) else "-"
    g = df.groupby("product")
    out = pd.DataFrame({
        "reviews": g.size(),
        "positive_pct": g["sentiment"].apply(lambda s: round(100 * (s == "Positive").mean(), 1)),
        "negative_pct": g["sentiment"].apply(lambda s: round(100 * (s == "Negative").mean(), 1)),
        "avg_rating": g["rating"].mean().round(2),
        "top_complaint": g["complaint_category"].apply(top_complaint)})
    return out.sort_values("negative_pct", ascending=False).reset_index()


# ---------------- trends ----------------
def _period_start(dates, freq):
    return dates.dt.to_period("W-SUN" if freq == "W" else "M").dt.start_time


def trend_table(df, freq="W") -> pd.DataFrame:
    d = df[df["review_date"].notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["period"] = _period_start(d["review_date"], freq)
    t = d.pivot_table(index="period", columns="sentiment", values="review_id", aggfunc="count", fill_value=0)
    for s in SENTIMENTS:
        if s not in t:
            t[s] = 0
    full = pd.date_range(t.index.min(), t.index.max(), freq="7D" if freq == "W" else "MS")
    t = t.reindex(full, fill_value=0)[SENTIMENTS]
    t["total"] = t.sum(axis=1)
    t["negative_rate"] = (100 * t["Negative"] / t["total"].replace(0, np.nan)).round(1)
    t.index.name = "period"
    return t.reset_index()


def _weekly_series(d, category=None):
    d = d[d["review_date"].notna()].copy()
    if category:
        d = d[d["complaint_category"] == category]
    if d.empty:
        return pd.Series(dtype=float)
    d["period"] = _period_start(d["review_date"], "W")
    s = d.groupby("period").size()
    full = pd.date_range(_period_start(pd.Series([d["review_date"].min()]), "W").iloc[0],
                         _period_start(pd.Series([d["review_date"].max()]), "W").iloc[0], freq="7D")
    return s.reindex(full, fill_value=0)


def detect_spikes(df, category=None, window=4, z=2.0, min_count=5) -> pd.DataFrame:
    """Flag weeks whose complaint count is far above the previous `window` weeks."""
    base_df = negatives(df)
    s = _weekly_series(base_df, category)
    rows = []
    for i in range(window, len(s)):
        base = s.iloc[i - window:i]
        mean = base.mean()
        spread = max(base.std(), mean ** 0.5, 1.0)
        threshold = max(mean + z * spread, mean * 1.5)
        if s.iloc[i] > threshold and s.iloc[i] >= min_count:
            rows.append({"week_start": s.index[i], "category": category or "All complaints",
                         "complaints": int(s.iloc[i]), "baseline_avg": round(mean, 1),
                         "increase_pct": round(100 * (s.iloc[i] - mean) / max(mean, 1), 0)})
    return pd.DataFrame(rows, columns=["week_start", "category", "complaints", "baseline_avg", "increase_pct"])


def all_spikes(df) -> pd.DataFrame:
    parts = [detect_spikes(df)]
    for cat in negatives(df)["complaint_category"].unique():
        if cat != NOT_COMPLAINT:
            parts.append(detect_spikes(df, category=cat, min_count=4))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts).sort_values("week_start", ascending=False).reset_index(drop=True) if parts else parts_empty()


def parts_empty():
    return pd.DataFrame(columns=["week_start", "category", "complaints", "baseline_avg", "increase_pct"])


def category_change(df, weeks=4) -> pd.DataFrame:
    """Complaints per category in the last `weeks` vs the `weeks` before that."""
    cols = ["category", "recent", "previous", "change_pct"]
    neg = negatives(df)
    neg = neg[neg["review_date"].notna() & (neg["complaint_category"] != NOT_COMPLAINT)]
    if neg.empty:
        return pd.DataFrame(columns=cols)
    end = df["review_date"].max()
    r0, p0 = end - pd.Timedelta(weeks=weeks), end - pd.Timedelta(weeks=2 * weeks)
    recent = neg[neg["review_date"] > r0]["complaint_category"].value_counts()
    prev = neg[(neg["review_date"] > p0) & (neg["review_date"] <= r0)]["complaint_category"].value_counts()
    out = pd.DataFrame({"recent": recent, "previous": prev}).fillna(0).astype(int)
    out["change_pct"] = np.where(out["previous"] > 0, 100 * (out["recent"] - out["previous"]) / out["previous"].replace(0, 1), np.nan).round(0)
    return out.rename_axis("category").reset_index()[cols]


def recurring_problems(df, min_per_week=2) -> pd.DataFrame:
    """How persistent is each complaint category? (share of weeks with >= min_per_week complaints)"""
    neg = negatives(df)
    neg = neg[neg["complaint_category"] != NOT_COMPLAINT]
    if neg["review_date"].notna().sum() == 0:
        return pd.DataFrame(columns=["category", "weeks_active_pct", "avg_per_week"])
    n = neg[neg["review_date"].notna()].copy()
    n["period"] = _period_start(n["review_date"], "W")
    p = n.pivot_table(index="period", columns="complaint_category", values="review_id", aggfunc="count", fill_value=0)
    p = p.reindex(pd.date_range(p.index.min(), p.index.max(), freq="7D"), fill_value=0)
    out = pd.DataFrame({"weeks_active_pct": (100 * (p >= min_per_week).mean()).round(0), "avg_per_week": p.mean().round(1)})
    return out.rename_axis("category").reset_index().sort_values("weeks_active_pct", ascending=False)


def critical_issues(df) -> pd.DataFrame:
    """Rank complaint categories and assign High / Medium / Low severity from the data."""
    cc = complaint_counts(df)
    cc = cc[cc["category"] != NOT_COMPLAINT]
    if cc.empty:
        return pd.DataFrame(columns=["category", "count", "share_pct", "recent", "previous", "change_pct", "avg_neg_score", "severity"])
    ch = category_change(df)
    out = cc.merge(ch, on="category", how="left")
    out["recent"] = out["recent"].fillna(0).astype(int)
    out["previous"] = out["previous"].fillna(0).astype(int)
    conf = negatives(df).groupby("complaint_category")["neg_score"].mean().round(2)
    out["avg_neg_score"] = out["category"].map(conf)

    def sev(r):
        chg = r["change_pct"] if pd.notna(r["change_pct"]) else 0
        if r["category"] == "Other":                      # vague complaints never rank as High
            return "Medium" if r["share_pct"] >= 10 else "Low"
        if r["share_pct"] >= 25 or (chg >= 50 and r["recent"] >= 8):
            return "High"
        if r["share_pct"] >= 10 or (chg >= 25 and r["recent"] >= 5):
            return "Medium"
        return "Low"
    out["severity"] = out.apply(sev, axis=1)
    return out.rename(columns={"count": "count"}).reset_index(drop=True)

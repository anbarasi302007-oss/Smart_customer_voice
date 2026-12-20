"""Loading, validating and cleaning feedback data. Used for BOTH training and live use,
so text is always cleaned the same way."""
import re
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import COLUMN_ALIASES, COMPLAINT_CATEGORIES, COMPLAINT_KEYWORDS

# ---------- stopwords (NLTK if available, scikit-learn list as fallback) ----------
# Negations and contrast words are KEPT: "not good" must stay different from "good".
KEEP_WORDS = {"not", "no", "nor", "never", "cannot", "nothing", "nobody", "none", "without",
              "neither", "too", "very", "but", "against"}


def _build_stopwords() -> set:
    words = None
    try:
        from nltk.corpus import stopwords
        try:
            words = set(stopwords.words("english"))
        except LookupError:
            import nltk
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
    except Exception:
        words = None
    if not words:
        words = set(ENGLISH_STOP_WORDS)
    return words - KEEP_WORDS


STOPWORDS = _build_stopwords()

_CONTRACTIONS = [(r"won't", "will not"), (r"can't", "can not"), (r"n't", " not"), (r"'re", " are"),
                 (r"'ve", " have"), (r"'ll", " will"), (r"'m", " am"), (r"'d", " would")]


def clean_text(text) -> str:
    """lowercase -> expand contractions -> strip URLs/symbols/digits -> remove stopwords."""
    t = str(text).lower().replace("’", "'")
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    for pattern, repl in _CONTRACTIONS:
        t = re.sub(pattern, repl, t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)          # "soooo" -> "soo"
    t = re.sub(r"[^a-z\s]", " ", t)               # keep letters only
    tokens = [w for w in t.split() if len(w) > 1 and w not in STOPWORDS]
    return " ".join(tokens)


# ---------- file loading and validation ----------
def load_file(file) -> pd.DataFrame:
    """Read a CSV or Excel file (path or Streamlit upload object)."""
    name = str(getattr(file, "name", file)).lower()
    try:
        if name.endswith(".csv"):
            try:
                df = pd.read_csv(file)
            except UnicodeDecodeError:
                if hasattr(file, "seek"):
                    file.seek(0)
                df = pd.read_csv(file, encoding="latin-1")
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            raise ValueError("Unsupported file type. Please upload a .csv or .xlsx file.")
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty.")
    if df.empty:
        raise ValueError("The file has no rows.")
    return df


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to our standard names and make sure all standard columns exist."""
    df = df.copy()
    lookup = {str(c).strip().lower(): c for c in df.columns}
    rename = {}
    for std, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lookup and lookup[alias] not in rename:
                rename[lookup[alias]] = std
                break
    df = df.rename(columns=rename)
    if "review_text" not in df.columns:
        raise ValueError("Could not find a feedback text column. Rename your text column to "
                         f"'review_text' (or 'review', 'feedback', 'comment'). Found: {list(df.columns)}")
    for col in ["rating", "sentiment", "review_date", "product", "review_id"]:
        if col not in df.columns:
            df[col] = None
    return df


def clean_dataframe(df: pd.DataFrame):
    """Full cleaning. Returns (clean_df, report_dict)."""
    df = standardize_columns(df)
    rows_in = len(df)

    df["review_text"] = df["review_text"].astype("string").str.strip()
    missing_text = df["review_text"].isna() | (df["review_text"] == "")
    df = df[~missing_text].copy()

    dup_cols = ["review_text"] + [c for c in ["product", "review_date"] if df[c].notna().any()]
    before = len(df)
    df = df.drop_duplicates(subset=dup_cols).copy()
    duplicates = before - len(df)

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce").dt.normalize()
    df["product"] = df["product"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    df["review_text"] = df["review_text"].astype(str)
    df["clean_text"] = df["review_text"].map(clean_text)

    empty_clean = df["clean_text"].str.strip() == ""
    df = df[~empty_clean].copy()

    if df["review_id"].isna().all():
        df["review_id"] = [f"F{i:06d}" for i in range(1, len(df) + 1)]
    df["review_id"] = df["review_id"].astype(str)

    df = df.reset_index(drop=True)
    report = {
        "rows_in": rows_in,
        "missing_text_removed": int(missing_text.sum()),
        "duplicates_removed": int(duplicates),
        "empty_after_cleaning_removed": int(empty_clean.sum()),
        "rows_out": len(df),
        "missing_dates": int(df["review_date"].isna().sum()),
        "missing_ratings": int(df["rating"].isna().sum()),
        "has_dates": bool(df["review_date"].notna().any()),
        "has_products": bool(df["product"].nunique() > 1),
    }
    return df, report


# ---------- labels used for TRAINING ----------
def rating_to_sentiment(r):
    if pd.isna(r):
        return None
    return "Positive" if r >= 4 else ("Neutral" if r == 3 else "Negative")


def derive_sentiment(df: pd.DataFrame) -> pd.Series:
    """Use an existing sentiment column if valid, otherwise derive from star rating."""
    labels = df["sentiment"].astype(str).str.strip().str.capitalize()
    valid = labels.isin(["Positive", "Negative", "Neutral"])
    from_rating = df["rating"].map(rating_to_sentiment)
    return labels.where(valid, from_rating)


_PATTERNS = {}
for _cat, _kws in COMPLAINT_KEYWORDS.items():
    _parts = [re.escape(k[:-1]) + r"\w*" if k.endswith("*") else re.escape(k) for k in _kws]
    _PATTERNS[_cat] = re.compile(r"\b(?:" + "|".join(_parts) + r")\b", re.I)


def weak_label_category(text: str) -> str:
    """Keyword-based WEAK label for complaint category (ties -> earlier category)."""
    text = str(text).replace("’", "'")
    best, best_n = "Other", 0
    for cat in COMPLAINT_CATEGORIES[:-1]:
        n = len(_PATTERNS[cat].findall(text))
        if n > best_n:
            best, best_n = cat, n
    return best

"""Load the saved models and label new feedback."""
import joblib
import numpy as np
import pandas as pd

from src import config

_cache = {}


def models_ready() -> bool:
    return config.SENTIMENT_MODEL_PATH.exists() and config.COMPLAINT_MODEL_PATH.exists()


def load_models():
    if not _cache:
        _cache["sent"] = joblib.load(config.SENTIMENT_MODEL_PATH)
        _cache["comp"] = joblib.load(config.COMPLAINT_MODEL_PATH)
    return _cache["sent"], _cache["comp"]


def _probabilities(pipe, texts):
    """Return class probabilities (softmax of margins for models without predict_proba)."""
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(texts)
    d = pipe.decision_function(texts)
    if d.ndim == 1:
        d = np.vstack([-d, d]).T
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def analyze_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add sentiment, confidence, negativity score and complaint category."""
    sent, comp = load_models()
    out = df.copy()
    pipe = sent["pipeline"]
    proba = _probabilities(pipe, out["clean_text"])
    classes = list(pipe.classes_)
    out["sentiment"] = [classes[i] for i in proba.argmax(axis=1)]
    out["sentiment_confidence"] = proba.max(axis=1).round(3)
    out["neg_score"] = proba[:, classes.index("Negative")].round(3) if "Negative" in classes else 0.0

    out["complaint_category"] = config.NOT_COMPLAINT
    out["complaint_confidence"] = np.nan
    mask = out["sentiment"] == "Negative"
    if mask.any():
        cpipe = comp["pipeline"]
        cproba = _probabilities(cpipe, out.loc[mask, "clean_text"])
        cclasses = list(cpipe.classes_)
        out.loc[mask, "complaint_category"] = [cclasses[i] for i in cproba.argmax(axis=1)]
        out.loc[mask, "complaint_confidence"] = cproba.max(axis=1).round(3)
    return out

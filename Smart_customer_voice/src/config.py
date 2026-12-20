"""Central configuration: paths, constants, category keywords, column aliases."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "database" / "feedback.db"

SAMPLE_FILE = DATA_RAW / "sample_feedback.csv"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
COMPLAINT_MODEL_PATH = MODELS_DIR / "complaint_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

SENTIMENTS = ["Negative", "Neutral", "Positive"]
NOT_COMPLAINT = "Not a complaint"

# Priority order matters: on a tie in keyword matches, the earlier category wins.
COMPLAINT_CATEGORIES = [
    "Product Quality", "Customer Service", "Delivery Issues", "Pricing Problems",
    "Payment Issues", "Technical Problems", "User Experience", "Other",
]

# Keywords ending in "*" are prefix matches (deliver* -> delivery, delivered).
# Others match as whole words/phrases. These create WEAK labels (not human-annotated).
COMPLAINT_KEYWORDS = {
    "Product Quality": ["quality", "broke*", "broken", "defective", "damaged", "damage", "cheap",
        "fell apart", "stopped working", "faulty", "flimsy", "stale", "rotten", "fake",
        "counterfeit", "scratch*", "torn", "tear", "worn", "dirty", "smell*", "expired",
        "melted", "spoiled", "not as described", "tasted", "cold food", "stitching"],
    "Customer Service": ["customer service", "staff", "rude", "support", "representative", "agent",
        "manager", "ignored", "unhelpful", "attitude", "waiter", "waitress", "employee*",
        "no response", "never replied", "unprofessional", "helpline", "hung up", "call back",
        "called me back"],
    "Delivery Issues": ["deliver*", "ship*", "courier", "parcel", "package", "tracking", "delay*",
        "late", "arriv*", "dispatch*", "transit", "wrong address"],
    "Pricing Problems": ["price*", "pricey", "expensive", "overpriced", "cost*", "costly", "rip off",
        "ripoff", "not worth", "too much", "hidden fee*", "value for money", "afford*"],
    "Payment Issues": ["payment*", "charged", "double charged", "refund*", "billing", "credit card",
        "debit", "card declined", "declined", "transaction*", "invoice", "overcharged", "upi",
        "money was deducted", "deducted"],
    "Technical Problems": ["app", "website", "site", "crash*", "bug*", "error*", "glitch*",
        "not loading", "never loads", "login", "log in", "password", "freez*", "froze",
        "server", "otp", "technical"],
    "User Experience": ["hard to use", "confusing", "difficult to navigate", "navigat*", "interface",
        "user friendly", "cluttered", "too many steps", "complicated", "layout", "hard to find",
        "could not find", "uncomfortable", "noisy", "crowded", "long wait*", "waiting time",
        "cramped", "ambience"],
}

# Map many possible uploaded column names to our standard names.
COLUMN_ALIASES = {
    "review_text": ["review_text", "review", "text", "feedback", "comment", "comments", "content",
                    "reviews.text", "reviewtext", "review_body", "customer_feedback"],
    "rating": ["rating", "stars", "score", "star_rating", "overall", "reviews.rating"],
    "sentiment": ["sentiment", "label", "polarity"],
    "review_date": ["review_date", "date", "timestamp", "time", "created_at", "reviewtime",
                    "reviews.date", "feedback_date"],
    "product": ["product", "product_name", "item", "service", "item_name", "name"],
    "review_id": ["review_id", "id", "feedback_id"],
}

"""Rule-based recommendation engine. Every recommendation is triggered by numbers computed
from the analyzed feedback and carries its evidence (counts, trend, keywords, sample quotes)."""
import pandas as pd

from src import insights
from src.config import NOT_COMPLAINT

PLAYBOOK = {
    "Delivery Issues": ("Review delivery operations",
        ["Audit courier / logistics partners and compare their on-time rates.",
         "Add proactive delay notifications and working order tracking.",
         "Set a delivery-time SLA and review penalties for missed deliveries."], "Operations / Logistics"),
    "Product Quality": ("Strengthen quality inspections",
        ["Inspect the affected products before dispatch and review supplier quality.",
         "Review packaging for transit damage.",
         "Create a fast replacement/refund path for defective items."], "Quality / Procurement"),
    "Customer Service": ("Retrain and support the service team",
        ["Run customer-service and de-escalation training for staff.",
         "Set response-time targets (e.g. first reply within 24h) and track them.",
         "Review recorded complaints with team leads weekly."], "Customer Support"),
    "Pricing Problems": ("Review pricing strategy",
        ["Benchmark prices against competitors for the affected products.",
         "Make fees and total cost transparent before checkout.",
         "Test bundles, loyalty discounts or value tiers."], "Pricing / Marketing"),
    "Payment Issues": ("Fix payment and refund handling",
        ["Check payment-gateway failure and double-charge logs.",
         "Speed up refund processing and tell customers the timeline.",
         "Offer additional payment methods."], "Finance / Payments"),
    "Technical Problems": ("Prioritise app / website stability",
        ["Reproduce the reported crashes and errors, and fix the most frequent first.",
         "Add error monitoring and load testing before releases.",
         "Check login / OTP flows."], "Engineering / IT"),
    "User Experience": ("Simplify the customer journey",
        ["Run a usability review of the ordering flow and reduce the number of steps.",
         "Improve navigation, search and layout.",
         "Check physical-space issues (crowding, waiting time) if they are mentioned."], "Product / UX"),
    "Other": ("Manually review unclassified complaints",
        ["Read a sample of these complaints; new categories may be hiding here.",
         "Consider adding a follow-up question to your feedback form."], "Customer Insights"),
}
PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _trend_text(row):
    if pd.isna(row.get("change_pct")):
        return "no earlier period to compare with" if row.get("previous", 0) == 0 and row.get("recent", 0) == 0 else "new in the last 4 weeks"
    return f"{row['change_pct']:+.0f}% vs the previous 4 weeks ({int(row['previous'])} -> {int(row['recent'])})"


def generate_recommendations(df: pd.DataFrame, max_examples=2) -> list:
    recs = []
    issues = insights.critical_issues(df)
    neg = insights.negatives(df)
    dated = insights.has_dates(df)

    for _, row in issues.iterrows():
        cat = row["category"]
        if row["count"] < 3 or cat not in PLAYBOOK:
            continue
        title, actions, owner = PLAYBOOK[cat]
        subset = neg[neg["complaint_category"] == cat]
        kws = insights.top_keywords(subset["clean_text"], n=5)["term"].tolist()
        examples = [t[:220] for t in subset.sort_values("neg_score", ascending=False)["review_text"].head(max_examples)]
        top_prod = ""
        if insights.has_products(df):
            vc = subset["product"].value_counts()
            if len(vc) and vc.iloc[0] / len(subset) >= 0.3:
                top_prod = f" Most affected: {vc.index[0]} ({100*vc.iloc[0]/len(subset):.0f}% of these complaints)."
        evidence = f"{int(row['count'])} complaints ({row['share_pct']:.0f}% of all negative feedback)."
        if dated:
            evidence += f" Trend: {_trend_text(row)}."
        evidence += top_prod
        recs.append({"category": cat, "priority": row["severity"], "title": title, "actions": actions,
                     "owner": owner, "evidence": evidence, "keywords": kws, "examples": examples,
                     "count": int(row["count"])})

    # sudden spikes in the most recent weeks
    if dated:
        spikes = insights.all_spikes(df)
        if not spikes.empty:
            last_week = df["review_date"].max() - pd.Timedelta(weeks=2)
            for _, s in spikes[spikes["week_start"] >= last_week].iterrows():
                recs.append({"category": s["category"], "priority": "High",
                             "title": f"Investigate the complaint spike in the week of {s['week_start']:%d %b %Y}",
                             "actions": ["Find out what changed that week (promotion, supplier, release, staffing, weather).",
                                         "Contact affected customers and fix the root cause quickly."],
                             "owner": "Management", "evidence": f"{s['complaints']} complaints vs a normal ~{s['baseline_avg']} per week ({s['increase_pct']:+.0f}%).",
                             "keywords": [], "examples": [], "count": int(s["complaints"])})

    # worst product
    if insights.has_products(df):
        pp = insights.product_performance(df)
        pp = pp[pp["reviews"] >= 20]
        overall_neg = insights.compute_kpis(df)["negative_pct"]
        if not pp.empty and pp.iloc[0]["negative_pct"] >= overall_neg + 5:
            w = pp.iloc[0]
            recs.append({"category": "Product", "priority": "Medium",
                         "title": f"Review '{w['product']}' (highest dissatisfaction)",
                         "actions": [f"Focus first on '{w['top_complaint']}' complaints for this product.",
                                     "Decide whether to fix, reposition or pause this product."],
                         "owner": "Product Management",
                         "evidence": f"{w['negative_pct']:.0f}% negative vs {overall_neg:.0f}% overall across {int(w['reviews'])} reviews.",
                         "keywords": [], "examples": [], "count": int(w["reviews"])})

    k = insights.compute_kpis(df)
    if k["net_sentiment"] < 0:
        recs.append({"category": "Overall", "priority": "High", "title": "Customer sentiment is net negative",
                     "actions": ["Treat the top complaint categories as an urgent action plan."],
                     "owner": "Management", "keywords": [], "examples": [], "count": k["total"],
                     "evidence": f"{k['negative_pct']}% negative vs {k['positive_pct']}% positive."})

    recs.sort(key=lambda r: (PRIORITY_ORDER[r["priority"]], -r["count"]))
    return recs


def recommendations_to_df(recs) -> pd.DataFrame:
    return pd.DataFrame([{"priority": r["priority"], "area": r["category"], "recommendation": r["title"],
                          "owner": r["owner"], "evidence": r["evidence"],
                          "actions": " | ".join(r["actions"]), "key_terms": ", ".join(r["keywords"])} for r in recs])

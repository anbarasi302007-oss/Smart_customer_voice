"""Downloadable reports."""
from datetime import datetime

import pandas as pd

from src import insights
from src.recommendations import generate_recommendations, recommendations_to_df


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def complaint_report(df) -> pd.DataFrame:
    cols = [c for c in ["review_id", "review_date", "product", "rating", "complaint_category", "neg_score", "review_text"] if c in df]
    return insights.negatives(df)[cols].sort_values("neg_score", ascending=False)


def build_summary(df, source_name="dataset", is_synthetic=False) -> str:
    k = insights.compute_kpis(df)
    issues = insights.critical_issues(df)
    recs = generate_recommendations(df)
    kw = insights.top_keywords(insights.negatives(df)["clean_text"], n=8)["term"].tolist()
    L = [f"# Customer Voice Analysis Summary", f"Source: {source_name}   |   Generated: {datetime.now():%Y-%m-%d %H:%M}"]
    if is_synthetic:
        L.append("\n> WARNING: this analysis uses SYNTHETIC demo data, not real customer feedback.")
    L += ["\n## Key numbers",
          f"- Feedback records analysed: {k['total']}",
          f"- Positive {k['positive_pct']}% | Neutral {k['neutral_pct']}% | Negative {k['negative_pct']}%",
          f"- Net sentiment score (positive% - negative%): {k['net_sentiment']}"]
    if k["avg_rating"] is not None:
        L.append(f"- Average star rating: {k['avg_rating']}")
    L += ["\n## Top complaint areas"]
    for _, r in issues.head(5).iterrows():
        L.append(f"- {r['category']}: {r['count']} complaints ({r['share_pct']}% of negatives), severity {r['severity']}")
    if kw:
        L.append(f"\nMost common negative terms: {', '.join(kw)}")
    if insights.has_dates(df):
        sp = insights.all_spikes(df)
        if not sp.empty:
            L.append("\n## Complaint spikes detected")
            for _, s in sp.head(5).iterrows():
                L.append(f"- Week of {s['week_start']:%d %b %Y}: {s['category']} - {s['complaints']} complaints (normal ~{s['baseline_avg']})")
    L.append("\n## Recommendations")
    for r in recs[:8]:
        L.append(f"\n**[{r['priority']}] {r['title']}** (owner: {r['owner']})\n- Evidence: {r['evidence']}")
        L += [f"- Action: {a}" for a in r["actions"]]
    L += ["\n## Limitations",
          "- Sentiment and category labels are machine predictions and will sometimes be wrong; read the sample comments before acting.",
          "- Complaint categories were trained on keyword-based (weak) labels, not human annotation.",
          "- Small groups (few complaints) give unstable percentages; treat them as signals, not proof."]
    return "\n".join(L)

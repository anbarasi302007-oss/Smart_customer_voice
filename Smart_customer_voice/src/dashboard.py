"""All Streamlit page components. This file only DISPLAYS results; analysis lives in the other src/ files."""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, database, insights, pipeline, preprocessing, recommendations, reports

COLORS = {"Positive": "#16A34A", "Neutral": "#F59E0B", "Negative": "#DC2626"}
PRIORITY_COLORS = {"High": "#DC2626", "Medium": "#F59E0B", "Low": "#64748B"}
PAGES = ["Overview", "Problems", "Trends", "Recommendations", "Reports", "Upload & Analyze", "Feedback History", "Model Performance"]

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.kpi {background:#ffffff; border:1px solid #E5E7EB; border-radius:12px; padding:14px 16px; box-shadow:0 1px 3px rgba(0,0,0,.06);}
.kpi-label {color:#64748B; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em;}
.kpi-value {color:#0F172A; font-size:1.9rem; font-weight:700; line-height:1.25;}
.kpi-sub {color:#64748B; font-size:.78rem;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; color:white; font-size:.75rem; font-weight:700;}
.banner {background:#FEF3C7; border:1px solid #F59E0B; color:#78350F; padding:8px 14px; border-radius:8px; font-size:.9rem; margin-bottom:10px;}
</style>
"""


# ---------- small helpers ----------
def chart(fig):
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), font=dict(family="Inter, Arial, sans-serif"))
    st.plotly_chart(fig, width="stretch")


def table(df):
    st.dataframe(df, width="stretch", hide_index=True)


def kpi(label, value, sub="", color="#4F46E5"):
    st.markdown(f'<div class="kpi" style="border-left:6px solid {color}"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>', unsafe_allow_html=True)


def need_dates(df):
    if not insights.has_dates(df):
        st.info("This dataset has no usable date column, so time-based analysis is unavailable.")
        return False
    return True


# ---------- pages ----------
def page_overview(df, info):
    st.title("Customer Voice Overview")
    k = insights.compute_kpis(df)
    c = st.columns(6)
    with c[0]: kpi("Total feedback", f"{k['total']:,}")
    with c[1]: kpi("Positive", f"{k['positive_pct']}%", color=COLORS["Positive"])
    with c[2]: kpi("Neutral", f"{k['neutral_pct']}%", color=COLORS["Neutral"])
    with c[3]: kpi("Negative", f"{k['negative_pct']}%", color=COLORS["Negative"])
    with c[4]: kpi("Net sentiment", f"{k['net_sentiment']:+}", "positive % - negative %")
    with c[5]: kpi("Avg rating", "n/a" if k["avg_rating"] is None else f"{k['avg_rating']} / 5", "from uploaded stars")

    if insights.has_dates(df):
        sp = insights.all_spikes(df)
        recent = sp[sp["week_start"] >= df["review_date"].max() - pd.Timedelta(weeks=2)] if not sp.empty else sp
        for _, s in recent.iterrows():
            st.warning(f"Complaint spike: {s['category']} - {s['complaints']} complaints in the week of "
                       f"{s['week_start']:%d %b %Y} (normal is about {s['baseline_avg']}).")
    st.write("")
    a, b = st.columns(2)
    with a:
        sd = insights.sentiment_distribution(df)
        chart(px.pie(sd, names="sentiment", values="count", hole=0.55, color="sentiment",
                     color_discrete_map=COLORS, title="Sentiment distribution"))
    with b:
        cc = insights.complaint_counts(df)
        cc = cc[cc["category"] != config.NOT_COMPLAINT]
        fig = px.bar(cc.sort_values("count"), x="count", y="category", orientation="h", title="Complaints by category",
                     color_discrete_sequence=["#4F46E5"], text="count")
        chart(fig)
    a, b = st.columns(2)
    with a:
        kw = insights.top_keywords(insights.negatives(df)["clean_text"], n=12)
        if not kw.empty:
            chart(px.bar(kw.sort_values("count"), x="count", y="term", orientation="h",
                         title="Most common words in negative feedback", color_discrete_sequence=[COLORS["Negative"]]))
    with b:
        if insights.has_products(df):
            pp = insights.product_performance(df)
            chart(px.bar(pp.sort_values("negative_pct"), x="negative_pct", y="product", orientation="h",
                         title="Negative feedback % by product", color_discrete_sequence=[COLORS["Negative"]]))
        elif insights.has_dates(df):
            t = insights.trend_table(df, "M")
            chart(px.line(t, x="period", y=["Positive", "Negative"], title="Monthly feedback",
                          color_discrete_map=COLORS))
    st.subheader("Most negative feedback")
    table(insights.most_negative_feedback(df, 8))


def page_problems(df, info):
    st.title("Customer Problems")
    issues = insights.critical_issues(df)
    if issues.empty:
        st.success("No complaints were detected in this dataset.")
        return
    st.subheader("Critical issues")
    show = issues.rename(columns={"count": "complaints", "share_pct": "% of negatives", "recent": "last 4 wks",
                                  "previous": "prev 4 wks", "change_pct": "change %", "avg_neg_score": "avg negativity"})
    table(show)
    st.caption("Severity: High = 25%+ of negatives, or a strong recent rise. Medium = 10%+ or a moderate rise. 'Other' never ranks High.")
    a, b = st.columns(2)
    with a:
        st.subheader("Recurring problems")
        rp = insights.recurring_problems(df)
        if rp.empty:
            st.info("Needs a date column.")
        else:
            chart(px.bar(rp.sort_values("weeks_active_pct"), x="weeks_active_pct", y="category", orientation="h",
                         title="% of weeks each problem appears (2+ complaints)", color_discrete_sequence=["#7C3AED"]))
    with b:
        st.subheader("Negative keywords")
        cats = ["All complaints"] + [c for c in issues["category"]]
        pick = st.selectbox("Category", cats)
        neg = insights.negatives(df)
        if pick != "All complaints":
            neg = neg[neg["complaint_category"] == pick]
        mode = st.radio("Show", ["Single words", "Phrases"], horizontal=True)
        kw = insights.top_keywords(neg["clean_text"], 15, (1, 1) if mode == "Single words" else (2, 2))
        if kw.empty:
            st.info("Not enough text to extract keywords.")
        else:
            chart(px.bar(kw.sort_values("count"), x="count", y="term", orientation="h", color_discrete_sequence=[COLORS["Negative"]]))
    if insights.has_products(df):
        st.subheader("Product-wise performance")
        table(insights.product_performance(df))


def page_trends(df, info):
    st.title("Feedback Trends")
    if not need_dates(df):
        return
    freq = "W" if st.radio("Group by", ["Weekly", "Monthly"], horizontal=True) == "Weekly" else "M"
    t = insights.trend_table(df, freq)
    fig = go.Figure()
    for s in ["Positive", "Neutral", "Negative"]:
        fig.add_trace(go.Scatter(x=t["period"], y=t[s], name=s, mode="lines+markers", line=dict(color=COLORS[s])))
    fig.update_layout(title="Feedback volume by sentiment")
    if freq == "W":
        sp = insights.detect_spikes(df)
        if not sp.empty:
            m = t.merge(sp, left_on="period", right_on="week_start")
            fig.add_trace(go.Scatter(x=m["period"], y=m["Negative"], mode="markers", name="Spike",
                                     marker=dict(size=14, symbol="star", color="#000000")))
    chart(fig)
    chart(px.line(t, x="period", y="negative_rate", title="Negative feedback rate (%)", color_discrete_sequence=[COLORS["Negative"]]))

    d = df[(df["sentiment"] == "Negative") & df["review_date"].notna() & (df["complaint_category"] != config.NOT_COMPLAINT)].copy()
    d["period"] = d["review_date"].dt.to_period("W-SUN" if freq == "W" else "M").dt.start_time
    cat = d.groupby(["period", "complaint_category"]).size().reset_index(name="complaints")
    chart(px.area(cat, x="period", y="complaints", color="complaint_category", title="Complaints by category over time"))

    st.subheader("Detected complaint spikes")
    sp = insights.all_spikes(df)
    if sp.empty:
        st.success("No unusual spikes detected.")
    else:
        table(sp.assign(week_start=sp["week_start"].dt.strftime("%Y-%m-%d")))
        st.caption("A spike = a week with far more complaints than the average of the previous 4 weeks.")


def page_recommendations(df, info):
    st.title("Business Recommendations")
    st.caption("Each recommendation is triggered by numbers from the analyzed feedback. Evidence is shown with each one.")
    recs = recommendations.generate_recommendations(df)
    if not recs:
        st.success("Nothing urgent was found in this dataset.")
        return
    for r in recs:
        with st.container(border=True):
            st.markdown(f'<span class="badge" style="background:{PRIORITY_COLORS[r["priority"]]}">{r["priority"]} priority</span> '
                        f'&nbsp; **{r["title"]}**', unsafe_allow_html=True)
            st.markdown(f"**Why:** {r['evidence']}")
            if r["keywords"]:
                st.markdown("**Common terms:** " + ", ".join(r["keywords"]))
            st.markdown("**Suggested actions** (owner: " + r["owner"] + ")")
            for a in r["actions"]:
                st.markdown(f"- {a}")
            if r["examples"]:
                with st.expander("What customers said"):
                    for e in r["examples"]:
                        st.markdown(f"> {e}")


def page_reports(df, info):
    st.title("Reports")
    name, synth = info["filename"], bool(info["is_synthetic"])
    summary = reports.build_summary(df, name, synth)
    st.markdown(summary)
    st.divider()
    recs_df = recommendations.recommendations_to_df(recommendations.generate_recommendations(df))
    c = st.columns(4)
    c[0].download_button("Summary (.md)", summary.encode("utf-8"), "business_summary.md", "text/markdown")
    c[1].download_button("All analyzed feedback (.csv)", reports.df_to_csv_bytes(df), "analyzed_feedback.csv", "text/csv")
    c[2].download_button("Complaint analysis (.csv)", reports.df_to_csv_bytes(reports.complaint_report(df)), "complaints.csv", "text/csv")
    c[3].download_button("Recommendations (.csv)", reports.df_to_csv_bytes(recs_df), "recommendations.csv", "text/csv")


def page_upload():
    st.title("Upload & Analyze")
    st.write("Upload a CSV or Excel file. It needs one text column (e.g. `review_text`, `review`, `feedback`, `comment`). "
             "Optional columns: `rating`, `review_date`, `product`.")
    file = st.file_uploader("Feedback file", type=["csv", "xlsx", "xls"])
    synth = st.checkbox("This file is synthetic / test data")
    if file is not None:
        try:
            raw = preprocessing.load_file(file)
            std = preprocessing.standardize_columns(raw)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            return
        st.success(f"Read {len(raw):,} rows. Detected columns: text ✔ | rating {'✔' if std['rating'].notna().any() else '✘'} | "
                   f"date {'✔' if std['review_date'].notna().any() else '✘'} | product {'✔' if std['product'].notna().any() else '✘'}")
        st.dataframe(raw.head(5), width="stretch", hide_index=True)
        if st.button("Analyze feedback", type="primary"):
            try:
                with st.spinner("Cleaning text, predicting sentiment and complaint categories..."):
                    _, rep, uid = pipeline.run_pipeline(raw, file.name, synth)
            except Exception as e:
                st.error(f"Analysis failed: {e}")
                return
            st.session_state["target_upload"] = uid
            st.session_state["last_report"] = rep
            st.rerun()
    rep = st.session_state.get("last_report")
    if rep:
        st.subheader("Last cleaning report")
        st.json(rep, expanded=False)
        st.success("Analysis saved. Open **Overview** from the sidebar to see results.")
    st.divider()
    if config.SAMPLE_FILE.exists() and st.button("Load the synthetic demo dataset"):
        with st.spinner("Analyzing demo data..."):
            _, _, uid = pipeline.run_pipeline(preprocessing.load_file(config.SAMPLE_FILE), "sample_feedback.csv (SYNTHETIC)", True)
        st.session_state["target_upload"] = uid
        st.rerun()


def page_history(df, info):
    st.title("Feedback History")
    st.dataframe(database.list_uploads(), width="stretch", hide_index=True)
    c = st.columns(3)
    sent = c[0].multiselect("Sentiment", config.SENTIMENTS)
    cats = c[1].multiselect("Complaint category", sorted(df["complaint_category"].unique()))
    q = c[2].text_input("Search text")
    v = df
    if sent: v = v[v["sentiment"].isin(sent)]
    if cats: v = v[v["complaint_category"].isin(cats)]
    if q: v = v[v["review_text"].str.contains(q, case=False, na=False)]
    st.caption(f"{len(v):,} of {len(df):,} records")
    table(v[["review_date", "product", "rating", "sentiment", "sentiment_confidence", "complaint_category", "review_text"]].head(500))
    if st.button("Delete this dataset"):
        database.delete_upload(int(info["id"]))
        st.rerun()


def page_models():
    st.title("Model Performance")
    if not config.METRICS_PATH.exists():
        st.warning("No metrics found. Run `python -m src.model_training` first.")
        return
    m = json.loads(config.METRICS_PATH.read_text())
    if m.get("is_synthetic"):
        st.markdown('<div class="banner">Models were trained on SYNTHETIC data. Scores below are optimistic and must not be '
                    'quoted as real-world accuracy. Retrain on real reviews first.</div>', unsafe_allow_html=True)
    for key, title in [("sentiment", "Sentiment model"), ("complaint", "Complaint-category model")]:
        t = m[key]
        st.subheader(title)
        st.write(f"Selected: **{t['best_model']}** (chosen by cross-validated macro-F1 on training data; test set used once). "
                 f"Train rows {t['train_size']}, test rows {t['test_size']}.")
        st.info("Why: " + t["why"])
        res = pd.DataFrame(t["results"])[["model", "cv_f1_macro", "accuracy", "precision_macro", "recall_macro", "f1_macro"]].round(3)
        table(res)
        cm = pd.DataFrame(t["final_test_metrics"]["confusion_matrix"], index=t["labels"], columns=t["labels"])
        chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual"),
                        title="Confusion matrix (test set, selected model)"))
    st.subheader("Limitations")
    for l in m["limitations"]:
        st.markdown(f"- {l}")


# ---------- main ----------
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown("## 🎙️ Customer Voice\nIntelligence System")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.sidebar.divider()

    if page == "Model Performance":
        return page_models()
    if page == "Upload & Analyze":
        return page_upload()

    uploads = database.list_uploads()
    if uploads.empty:
        st.title("Welcome")
        st.info("No data yet. Go to **Upload & Analyze** and upload a file, or load the synthetic demo dataset.")
        return
    labels = {f"#{r.id} · {r.filename} ({r.n_records:,} rows)": r.id for r in uploads.itertuples()}
    target = st.session_state.pop("target_upload", None)
    idx = list(labels.values()).index(target) if target in labels.values() else 0
    choice = st.sidebar.selectbox("Active dataset", list(labels), index=idx)
    uid = labels[choice]
    info = uploads[uploads["id"] == uid].iloc[0]

    @st.cache_data(show_spinner=False)
    def _load(upload_id):
        return database.load_feedback(upload_id)
    df = _load(uid)

    if info["is_synthetic"]:
        st.markdown('<div class="banner">Demo mode: this dataset is <b>synthetic</b>, not real customer feedback.</div>', unsafe_allow_html=True)
    {"Overview": page_overview, "Problems": page_problems, "Trends": page_trends,
     "Recommendations": page_recommendations, "Reports": page_reports, "Feedback History": page_history}[page](df, info)
    st.sidebar.caption("Predictions are estimates and can be wrong. Read sample comments before acting.")

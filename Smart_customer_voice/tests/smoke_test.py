"""Quick end-to-end check:  python -m tests.smoke_test"""
from src import config, insights, pipeline, predict, preprocessing, recommendations, reports

assert predict.models_ready(), "Train the models first: python -m src.model_training"
raw = preprocessing.load_file(config.SAMPLE_FILE).head(800)
df, rep, _ = pipeline.run_pipeline(raw, "smoke_test", True, save=False)
assert {"sentiment", "complaint_category", "neg_score"} <= set(df.columns)
assert insights.compute_kpis(df)["total"] == len(df)
assert len(recommendations.generate_recommendations(df)) > 0
assert "Recommendations" in reports.build_summary(df)

# messy input: duplicates, blanks, odd columns, no dates
messy = preprocessing.pd.DataFrame({"Comment": ["Great!!!", "Great!!!", None, "", "Delivery was LATE and the box was damaged :("]})
d2, r2, _ = pipeline.run_pipeline(messy, "messy", save=False)
assert r2["duplicates_removed"] == 1 and len(d2) == 2, r2
print("All smoke tests passed.", rep)

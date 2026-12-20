"""One function that runs the whole flow: clean -> predict -> (optionally) save."""
from src import database, predict, preprocessing


def run_pipeline(raw_df, filename=None, is_synthetic=False, save=True):
    clean_df, report = preprocessing.clean_dataframe(raw_df)
    analyzed = predict.analyze_dataframe(clean_df)
    upload_id = None
    if save:
        upload_id = database.save_upload(analyzed, filename or "uploaded_data", is_synthetic)
    return analyzed, report, upload_id

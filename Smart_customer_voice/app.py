"""Smart Customer Voice Intelligence System - Streamlit entry point.
Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Customer Voice Intelligence", page_icon="🎙️", layout="wide")

from src import database, predict  # noqa: E402

database.init_db()
if not predict.models_ready():
    st.error("Trained models were not found in the `models/` folder.")
    st.code("python -m src.generate_data\npython -m src.model_training", language="bash")
    st.stop()

from src import dashboard  # noqa: E402

dashboard.main()

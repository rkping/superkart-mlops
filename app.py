"""Streamlit entry point shared by Community Cloud and Hugging Face Spaces."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title="SuperKart | Revenue estimator", page_icon="🛒")


@st.cache_resource
def load():
    return joblib.load(BASE / "models/sales.joblib"), json.loads((BASE / "models/inputs.json").read_text())


model, contract = load()
st.title("SuperKart revenue estimator")
st.write("Estimate total sales revenue for one product at one of the four observed stores.")
with st.form("estimate"):
    left, right = st.columns(2)
    row = {}
    for column, label, container in [
        ("Store_Id", "Store", left), ("Product_Type", "Product category", right),
        ("Product_Sugar_Content", "Sugar content", left)
    ]:
        row[column] = container.selectbox(label, contract["categories"][column])
    for column, label, container in [
        ("Product_MRP", "Maximum retail price", right), ("Product_Weight", "Product weight", left),
        ("Product_Allocated_Area", "Share of store display area", right)
    ]:
        domain = contract["numeric"][column]
        row[column] = container.number_input(label, domain["min"], domain["max"], domain["50%"],
                                             format="%.3f" if column == "Product_Allocated_Area" else "%.2f",
                                             step=0.001 if column == "Product_Allocated_Area" else 0.01)
    submitted = st.form_submit_button("Estimate revenue", type="primary")
if submitted:
    frame = pd.DataFrame([row])
    st.metric("Estimated product–store revenue", f"{model.predict(frame)[0]:,.2f}")
st.caption("Revenue uses the source dataset’s units. Its sales period and currency are unspecified.")

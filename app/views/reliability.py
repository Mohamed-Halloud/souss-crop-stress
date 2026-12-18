"""How often the warnings were right, and the limits of the system."""
import pandas as pd
import streamlit as st

from ui import api, data_header, footer, level_tag

week, model, _ = data_header()
models = {m["id"]: m for m in api("/models")}
st.subheader("How often stress really followed each level", anchor=False)
st.write(f"Checked on 2024 and 2025, two seasons the models never saw, with the {models[model]['name']}. "
         "Only parcels that were not dry yet are counted, because those are the useful warnings.")
checks = api("/reliability", model=model)
for col, c in zip(st.columns(3, gap="large"), checks):
    col.html(level_tag(c["level"]))
    col.metric("Stress followed", f"{c['stress_followed']:.0%}", help=f"{c['cases']} weekly cases")
    col.caption(f"{c['cases']} weekly cases")

st.subheader("Models", anchor=False)
st.write("PR-AUC and ROC-AUC go from 0 to 1, higher is better. PR-AUC for a random guess is 0.21.")
st.dataframe(pd.DataFrame([{"Model": m["name"], "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"]}
                           for m in models.values()]), hide_index=True, width="stretch")
st.subheader("Good to know", anchor=False)
st.markdown("""
- The system sees the leaves from space, not the soil. Stress means that the leaves hold clearly less water
  than normal for this parcel and season. It was not checked with field measurements.
- On parcels it never saw, the 1D CNN scores lower (ROC-AUC 0.79 instead of 0.84).
- Many parcels are dry since 2024, compared with the 2017 to 2022 seasons that define "normal".
- It does not say how much to irrigate.
""")

footer()

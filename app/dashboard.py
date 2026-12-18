"""Dashboard of the early warning system (Streamlit + Folium). It only talks to the API.

Start both with: python app/run_app.py
Or by hand:      python -m streamlit run app/dashboard.py   (the API must be running)
"""
import streamlit as st

from ui import CSS, LOGO

st.set_page_config(page_title="Souss water stress watch", page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO), size="large")
st.html(CSS)
st.navigation([
    st.Page("views/home.py", title="Water stress", default=True),
    st.Page("views/parcels.py", title="Parcels", url_path="parcels"),
    st.Page("views/alert_log.py", title="Alerts", url_path="alerts"),
    st.Page("views/reliability.py", title="How reliable is it?", url_path="reliability"),
], position="top").run()

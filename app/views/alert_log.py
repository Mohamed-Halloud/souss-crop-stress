"""Calendar and list of the alerts, after the frequency limit."""
import altair as alt
import pandas as pd
import streamlit as st

from ui import INK, LEVEL_ICON, LEVEL_TEXT, REASON, api, chart_style, data_header, day, footer


def alert_calendar(entries):
    """One row per parcel, one cell per week; a dark dot marks the alerts left after the frequency limit."""
    d = pd.DataFrame(entries)
    d["Level"] = d["level"].map(LEVEL_TEXT)
    d["Alert"] = d["reason"].map(REASON).fillna("None")
    d["week"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    last = d[d["week"] == d["week"].max()].sort_values(["risk", "parcel_id"], ascending=[False, True])
    order = last["parcel_id"].tolist()
    shown = sorted(d["week"].unique())[::4]
    x = alt.X("week:O", title=None, axis=alt.Axis(
        values=shown, labelAngle=0, labelExpr="timeFormat(toDate(datum.value), '%d %b')", ticks=False, domain=False))
    y = alt.Y("parcel_id:O", title="Parcel", sort=order, axis=alt.Axis(ticks=False, domain=False))
    tips = [alt.Tooltip("parcel_id:O", title="Parcel"), alt.Tooltip("date:T", title="Week", format="%d %b %Y"),
            "Level:N", alt.Tooltip("risk:Q", title="Risk", format=".0%"), "Alert:N"]
    cells = alt.Chart(d).mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        x=x, y=y, tooltip=tips,
        color=alt.Color("Level:N", scale=alt.Scale(domain=list(LEVEL_TEXT.values()),
                                                   range=["#CDEED2", "#F8BE6C", "#DC5A54"])))
    dots = alt.Chart(d[d["sent"]]).mark_point(filled=True, size=46, color=INK, opacity=1, stroke="white",
                                              strokeWidth=1.5).encode(x=x, y=y, tooltip=tips)
    return chart_style(cells + dots, alt.Step(21))


week, model, _ = data_header()
rules = api("/rules")
log = api("/alerts", week=week, model=model, weeks_back=26)
st.subheader(f"{log['alerts_sent']} alerts instead of {log['weekly_warnings']}, since {day(log['entries'][0]['date'])}", anchor=False)
st.write(f"An alert is raised when a parcel gets worse, or as a reminder after {rules['reminder_weeks']} weeks "
         "at the same level. Dark dots show the alerts. The other weeks stay silent.")
st.altair_chart(alert_calendar(log["entries"]), width="stretch", theme=None)

sent = pd.DataFrame([e for e in log["entries"] if e["sent"]])
st.subheader("List of alerts", anchor=False)
if sent.empty:
    st.write("No alert in this period.")
else:
    sent = sent.sort_values(["date", "risk"], ascending=False)
    st.dataframe(pd.DataFrame({
        "Week": pd.to_datetime(sent["date"]), "Parcel": sent["parcel_id"],
        "Level": sent["level"].map(lambda v: f"{LEVEL_ICON[v]} {LEVEL_TEXT[v]}"),
        "Risk": sent["risk"] * 100, "Why": sent["reason"].map(REASON)}),
        hide_index=True, width="stretch", column_config={
            "Week": st.column_config.DateColumn(format="D MMM YYYY"),
            "Risk": st.column_config.NumberColumn(format="%.0f%%")})

footer()

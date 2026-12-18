"""Map of the parcels, details and history of the chosen one."""
import altair as alt
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from ui import (INK, LEVEL_COLOR, LEVEL_ICON, LEVEL_TEXT, MUTED, NAVY, api, chart_style, data_header, footer,
                level_tag, new_risks)

SATELLITE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def index_chart(series, value, normal, label, stress_line=None):
    """One index against its normal value for the season, with a shared hover line."""
    d = pd.DataFrame(series)
    d["date"] = pd.to_datetime(d["date"])
    names = {value: "This parcel", normal: "Normal for the season"}
    colors = [NAVY, "#8FA6AD"]
    if stress_line:
        names[stress_line] = "Stress line"
        colors.append(LEVEL_COLOR["red"])
    long = d.melt("date", list(names), var_name="line", value_name="value").dropna()
    long["line"] = long["line"].map(names)
    order = list(names.values())
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", grid=False, tickCount=8, labelOverlap=True))
    lines = alt.Chart(long).mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round").encode(
        x=x, y=alt.Y("value:Q", title=label, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=5, format=".2f")),
        color=alt.Color("line:N", scale=alt.Scale(domain=order, range=colors), sort=order),
        strokeDash=alt.StrokeDash("line:N", sort=order,
                                  scale=alt.Scale(domain=order, range=[[1, 0], [1, 0], [6, 4]][:len(order)])))
    tips = [alt.Tooltip("date:T", title="Week", format="%d %b %Y")]
    tips += [alt.Tooltip(f"{c}:Q", title=n, format=".2f") for c, n in names.items()]
    near = alt.selection_point(nearest=True, on="pointerover", fields=["date"], empty=False)
    hover = alt.Chart(d).mark_rule(color=MUTED).encode(
        x="date:T", opacity=alt.condition(near, alt.value(0.6), alt.value(0)), tooltip=tips).add_params(near)
    return chart_style(lines + hover, 250)


def risk_chart(risk, rules):
    d = pd.DataFrame(risk)
    d["date"] = pd.to_datetime(d["date"])
    d["Level"] = d["level"].map(LEVEL_TEXT)
    limits = pd.DataFrame({"y": [rules["orange_from"], rules["red_from"]], "name": [f"Watch from {rules['orange_from']:.0%}", f"High risk from {rules['red_from']:.0%}"]})
    y = alt.Y("risk:Q", title="Risk of stress in the next 3 weeks", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", tickCount=5))
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y", grid=False, tickCount=8, labelOverlap=True))
    line = alt.Chart(d).mark_line(strokeWidth=2, color="#8FA6AD").encode(x=x, y=y)
    dots = alt.Chart(d).mark_point(filled=True, size=62, opacity=1, stroke="white", strokeWidth=1.2).encode(
        x=x, y=y,
        color=alt.Color("Level:N", scale=alt.Scale(domain=list(LEVEL_TEXT.values()), range=list(LEVEL_COLOR.values()))),
        shape=alt.Shape("Level:N", scale=alt.Scale(domain=list(LEVEL_TEXT.values()),
                                                   range=["circle", "diamond", "triangle-up"])),
        tooltip=[alt.Tooltip("date:T", title="Week", format="%d %b %Y"),
                 alt.Tooltip("risk:Q", title="Risk", format=".0%"), "Level:N"])
    rule = alt.Chart(limits).mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=MUTED).encode(y="y:Q")
    text = alt.Chart(limits).mark_text(align="left", dx=8, color=MUTED, fontSize=12).encode(
        x=alt.value("width"), y="y:Q", text="name:N")
    return chart_style(rule + line + dots + text, 250)


def choose_from_map():
    feature = (st.session_state.get("map") or {}).get("last_active_drawing") or {}
    clicked = feature.get("properties", {}).get("parcel_id")
    if clicked:
        st.session_state["parcel_box"] = clicked


week, model, status = data_header()
models = {m["id"]: m for m in api("/models")}
rules = api("/rules")
if "parcel_box" not in st.session_state:
    asked = st.query_params.get("parcel", "")          # link from the trees of the home page
    first = (new_risks(status.values()) or sorted(status.values(), key=lambda p: -p["risk"]))[0]["parcel_id"]
    st.session_state["parcel_box"] = (int(asked) if asked.isdigit() and int(asked) in status
                                      else st.session_state.get("parcel", first))

col_map, col_parcel = st.columns([7, 5], gap="large")
with col_map:
    geo = api("/parcels", week=week, model=model)
    points = [xy for f in geo["features"] for ring in f["geometry"]["coordinates"] for xy in ring]
    lons, lats = [p[0] for p in points], [p[1] for p in points]
    base = folium.Map(tiles=None, zoom_control=True, scrollWheelZoom=False, zoomSnap=0.25)
    folium.TileLayer(SATELLITE, attr="Imagery: Esri, Maxar, Earthstar Geographics", max_zoom=18).add_to(base)
    base.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(12, 12))
    layer = folium.FeatureGroup(name="Parcels")
    for f in geo["features"]:
        p = f["properties"]
        chosen = p["parcel_id"] == st.session_state["parcel_box"]
        style = {"fillColor": LEVEL_COLOR[p["level"]], "fillOpacity": 0.75 if chosen else 0.45,
                 "color": LEVEL_COLOR[p["level"]], "weight": 1.5}
        if chosen:      # white halo under the chosen parcel
            folium.GeoJson(f, style_function=lambda _: {"color": "#FFFFFF", "weight": 7, "fill": False}).add_to(layer)
        folium.GeoJson(
            f, style_function=lambda _, s=style: s,
            tooltip=folium.Tooltip(
                f"<b>Parcel {p['parcel_id']}</b><br>{LEVEL_ICON[p['level']]} {p['level_text']}, risk {p['risk']:.0%}"
                f"<br>{p['headline']}", style="font: 14px sans-serif; color: {INK};"),
        ).add_to(layer)
        if p["level"] != "green":       # a symbol too, for readers who cannot tell the colors apart
            ring = f["geometry"]["coordinates"][0]
            centre = [sum(xy[1] for xy in ring) / len(ring), sum(xy[0] for xy in ring) / len(ring)]
            symbol = (f'<div style="font: 13px sans-serif; color: #fff; text-align: center; '
                      f'text-shadow: 0 0 3px #000;">{LEVEL_ICON[p["level"]]}</div>')
            folium.Marker(centre, interactive=False, icon=folium.DivIcon(
                html=symbol, icon_size=(16, 16), icon_anchor=(8, 8), class_name="level-symbol")).add_to(layer)
    st_folium(base, feature_group_to_add=layer, key="map", height=520, use_container_width=True,
              returned_objects=["last_active_drawing"], on_change=choose_from_map)
    st.caption("Click a parcel to see its details.")

with col_parcel:
    parcel_id = st.selectbox("Parcel", sorted(status), key="parcel_box",
                             format_func=lambda i: f"Parcel {i}, {status[i]['area_ha']:.0f} ha")
    st.session_state["parcel"] = parcel_id
    p = status[parcel_id]
    st.html(f"""{level_tag(p['level'])}<p class="verdict">{p['headline']}</p>
        <div>{p['explanation']}</div>
        <div class="meter" role="img" aria-label="Risk {p['risk']:.0%}">
          <u style="left:{min(max(p['risk'], .02), .98):.0%};background:{LEVEL_COLOR[p['level']]}"></u></div>
        <div class="scale"><span>0%</span><span>Risk {p['risk']:.0%}</span><span>100%</span></div>""")
    st.markdown(f"**Confidence: {p['confidence']}.** {p['confidence_text']}")
    agree = pd.DataFrame([{"Model": models[m]["name"], "Risk": float(f"{r:.0%}"[:-1])} for m, r in p["model_risks"].items()])
    st.dataframe(agree, hide_index=True, width="stretch", column_config={
        "Risk": st.column_config.ProgressColumn("Risk of stress", format="%.0f%%", min_value=0, max_value=100)})
    if p["outcome"] is None:
        st.caption("The next 3 weeks are not observed yet, so this forecast cannot be checked today.")
    else:
        st.caption("What happened next: the parcel "
                   + ("was under stress" if p["outcome"] else "was not under stress") + " in the 3 weeks after.")

st.subheader(f"Parcel {parcel_id} over time", anchor=False)
span = st.segmented_control("Period", {26: "6 months", 52: "1 year", 104: "2 years", 450: "All years"},
                            format_func={26: "6 months", 52: "1 year", 104: "2 years", 450: "All years"}.get,
                            default=104, label_visibility="collapsed") or 104
past = api(f"/parcels/{parcel_id}/history", week=week, model=model, weeks_back=span)
one, two = st.columns(2, gap="large")
with one:
    st.markdown("**How green the trees are** (NDVI)")
    st.altair_chart(index_chart(past["series"], "ndvi", "ndvi_normal", "NDVI"), width="stretch", theme=None)
with two:
    st.markdown("**How much water the leaves hold** (NDMI)")
    st.altair_chart(index_chart(past["series"], "ndmi", "ndmi_normal", "NDMI", "ndmi_stress_line"),
                    width="stretch", theme=None)
st.markdown("**Risk given by the model, week by week**")
st.altair_chart(risk_chart(past["risk"][-span:], rules), width="stretch", theme=None)
with st.expander("See the numbers"):
    st.dataframe(pd.DataFrame(past["series"]).iloc[::-1], hide_index=True, width="stretch")

footer()

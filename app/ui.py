"""Shared parts of the dashboard pages: API access, colors, charts, header and footer."""
import base64
import os
from datetime import date
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
ASSETS = Path(__file__).resolve().parent / "assets"
LOGO = ASSETS / "logo.png"
PHOTO = ASSETS / "orange_tree.webp"

# colors of the logo
NAVY, GREEN, OLIVE = "#0C486C", "#246C54", "#607848"
INK, MUTED, GRID = "#0F2F40", "#50697A", "#E1EAEE"
LEVELS = ("red", "orange", "green")
LEVEL_COLOR = {"green": "#007F45", "orange": "#F59A1B", "red": "#D4322C"}
LEVEL_TEXT = {"green": "Low risk", "orange": "Watch", "red": "High risk"}
LEVEL_ICON = {"green": "●", "orange": "◆", "red": "▲"}      # shape as well as color
REASON = {"new": "New warning", "worse": "Got worse", "reminder": "Reminder"}

CSS = """
<style>
  [data-testid="stMain"] { overflow-x: clip; }
  .block-container { padding-top: 5.2rem; padding-bottom: 0; max-width: 1280px;
                     padding-left: 1.25rem; padding-right: 1.25rem; }
  [data-testid="stHeader"] { background: #fff; border-bottom: 1px solid #CFDFE6; height: 4.4rem; }
  [data-testid="stHeaderLogo"] { height: 3.4rem; }
  [data-testid="stTopNavLink"] span { font-size: 1rem; }

  .band { width: 100vw; margin-left: calc(50% - 50vw); }
  .inner { max-width: 1280px; margin: 0 auto; padding: 0 1.25rem; box-sizing: border-box; }
  h1.lead { font-size: 2rem; padding: 0; line-height: 1.18; font-weight: 650; letter-spacing: -0.01em;
            max-width: 34ch; margin: 0; text-wrap: balance; }
  .split { display: flex; gap: 2px; margin: 0 0 .55rem; }
  .split span { height: 10px; border-radius: 2px; }
  .keys { display: flex; flex-wrap: wrap; gap: .25rem 1.4rem; font-size: .95rem; }
  .keys b { font-weight: 650; }
  .keys i, .level i { font-style: normal; }
  .level { display: inline-flex; align-items: center; gap: .45rem; font-weight: 650; }
  .verdict { font-size: 1.45rem; line-height: 1.2; font-weight: 650; margin: .35rem 0 .5rem; text-wrap: balance; }
  .meter { position: relative; height: 10px; border-radius: 5px; margin: .9rem 0 .3rem;
           background: linear-gradient(90deg, #cde6d9 0 30%, #fde3bd 30% 60%, #f6cfcd 60% 100%); }
  .meter u { position: absolute; top: -4px; width: 18px; height: 18px; border-radius: 50%; box-sizing: border-box;
             border: 3px solid #fff; transform: translateX(-50%); box-shadow: 0 0 0 1px #0F2F4055; }
  .scale { display: flex; justify-content: space-between; font-size: .85rem; color: #50697A; }

  .foot { background: #08324B; color: #D8E6EC; margin-top: 3rem; padding: 2.2rem 0; font-size: .92rem; }
  .foot .inner { display: flex; gap: 1.4rem; align-items: center; flex-wrap: wrap; }
  .foot img { width: 64px; height: 64px; }
  .foot p { margin: 0; max-width: 70ch; line-height: 1.5; }
</style>
"""


@st.cache_data(show_spinner=False)
def image_uri(path):
    return f"data:image/{path.suffix[1:]};base64," + base64.b64encode(path.read_bytes()).decode()


# ------------------------------ data ------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch(path, **params):
    r = httpx.get(API_URL + path, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def api(path, **params):
    """Answer of the API, or a page that says how to start it."""
    try:
        return fetch(path, **params)
    except httpx.HTTPError as error:
        st.subheader("The prediction service is not answering", anchor=False)
        st.write(f"The dashboard could not get an answer from {API_URL}. "
                 "Start both parts with this command, then reload the page:")
        st.code("python app/run_app.py", language="bash")
        st.caption(f"Details: {error}")
        st.stop()


def day(value):
    return f"{pd.Timestamp(value):%d %B %Y}".lstrip("0")


def count(n, one, many):
    return f"{n} {one if n == 1 else many}"


# ------------------------------ page parts ------------------------------
def level_tag(level):
    return (f'<span class="level"><i style="color:{LEVEL_COLOR[level]}">{LEVEL_ICON[level]}</i>'
            f"{LEVEL_TEXT[level]}</span>")


def summary(status):
    """Bar with the number of parcels at each level."""
    n = {lv: sum(p["level"] == lv for p in status) for lv in LEVELS}
    dry = sum(p["stressed_now"] for p in status)
    bar = "".join(f'<span style="flex:{n[lv]};background:{LEVEL_COLOR[lv]}"></span>' for lv in LEVELS if n[lv])
    keys = "".join(f'<span><i style="color:{LEVEL_COLOR[lv]}">{LEVEL_ICON[lv]}</i> <b>{n[lv]}</b> '
                   f"{LEVEL_TEXT[lv].lower()}</span>" for lv in LEVELS)
    return f'<div class="split">{bar}</div><div class="keys">{keys}<span><b>{dry}</b> already dry</span></div>'


def new_risks(status):
    """Parcels not in stress yet, at orange or red, the highest risk first."""
    return sorted((p for p in status if p["level"] != "green" and not p["stressed_now"]), key=lambda p: -p["risk"])


def lead_sentence(status, week):
    new = new_risks(status)
    if not new:
        return "No new water stress expected in the next 3 weeks"
    return (f"{count(len(new), 'parcel', 'parcels')} could become dry by "
            f"{day(pd.Timestamp(week) + pd.Timedelta(weeks=3))}")


def data_header():
    """Week and model choice (kept from page to page), then the main message. Returns (week, model, status)."""
    weeks = [date.fromisoformat(w) for w in api("/weeks")["weeks"]][::-1]
    models = {m["id"]: m for m in api("/models")}
    default = next(m for m in models if models[m]["default"])
    week0, model0 = st.session_state.get("week", weeks[0]), st.session_state.get("model", default)

    left, pick_week, pick_model = st.columns([5, 2, 2], vertical_alignment="bottom", gap="medium")
    week = pick_week.selectbox("Week", weeks, index=weeks.index(week0) if week0 in weeks else 0, format_func=day,
                               help="The newest week is a real forecast. Older weeks show what the system would have said.")
    model = pick_model.selectbox("Model", list(models), index=list(models).index(model0 if model0 in models else default),
                                 format_func=lambda m: models[m]["name"],
                                 help="The 1D CNN has the best test score, so it is the default.")
    st.session_state["week"], st.session_state["model"] = week, model
    status = api("/predictions", week=week, model=model)
    left.html(f'<h1 class="lead">{lead_sentence(status, week)}</h1>')
    st.html(summary(status))
    return week, model, {p["parcel_id"]: p for p in status}


def footer():
    st.html(f"""<div class="band foot"><div class="inner"><img src="{image_uri(LOGO)}" alt="Project logo">
      <p>Souss water stress watch, a student project on 24 orchards near Sebt El Guerdane, Morocco.<br>
      Data: Copernicus Sentinel-2 and ERA5-Land. The label of stress comes from satellite images and was not
      checked in the field.</p></div></div>""")


# ------------------------------ charts ------------------------------
def chart_style(chart, height):
    return (chart.properties(height=height, background="transparent")
            .configure(font="Atkinson Hyperlegible Next, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=INK, labelFontSize=13, orient="top", title=None, symbolStrokeWidth=3))


def season_chart(seasons, field, color, fmt, title):
    """One bar per season, with its value on top."""
    d = pd.DataFrame(seasons)
    x = alt.X("season:O", title=None, axis=alt.Axis(labelAngle=0, ticks=False, labelExpr="slice(datum.label, 2)"))
    y = alt.Y(f"{field}:Q", title=None, axis=None)
    tip = ["season:O", alt.Tooltip(f"{field}:Q", title=title, format=fmt)]
    bars = alt.Chart(d).mark_bar(color=color, size=24, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=x, y=y, tooltip=tip)
    text = alt.Chart(d).mark_text(dy=-9, color=INK, fontSize=13).encode(x=x, y=y, text=alt.Text(f"{field}:Q", format=fmt))
    return chart_style(bars + text, 190)

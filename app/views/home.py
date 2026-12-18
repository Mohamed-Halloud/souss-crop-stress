"""Home page: what water stress is, why it happens in the Souss, then the state of the 24 parcels."""
import base64

import streamlit as st

from ui import (GREEN, LEVEL_COLOR, LEVEL_ICON, LEVEL_TEXT, LOGO, NAVY, OLIVE, PHOTO, api, day, footer, image_uri,
                lead_sentence, season_chart, summary)

CSS = """
<style>
  .block-container { padding-top: 4.4rem; }
  /* the photo stays still behind the page, under a white veil that keeps the text readable */
  [data-testid="stApp"] { background: linear-gradient(#ffffffd9, #ffffffd9), var(--photo) center / cover; }
  [data-testid="stMain"] [data-testid="stCaptionContainer"] { color: #3B5262; opacity: 1; }
  /* same photo, clearer, in the top band; the mask cuts its foot along the field rows */
  .hero { background: linear-gradient(90deg, #0C486CF2 35%, #0C486C80), var(--photo) center 35% / cover; color: #fff;
          mask: linear-gradient(#000 0 0) top / 100% calc(100% - 109px) no-repeat,
                var(--foot) bottom / 100% 110px no-repeat; }
  .hero .inner { display: grid; grid-template-columns: 1fr 190px; gap: 3rem; align-items: center;
                 padding-top: 3.6rem; padding-bottom: 1.4rem; }
  .hero h1 { color: #fff; font-size: clamp(2.1rem, 4.6vw, 3.5rem); line-height: 1.08; font-weight: 680;
             letter-spacing: -0.02em; max-width: 17ch; margin: 0 0 1.1rem; padding: 0; text-wrap: balance; }
  .hero p { font-size: 1.15rem; line-height: 1.55; max-width: 56ch; margin: 0 0 1.6rem; color: #DCE9EF; }
  .hero .inner img { width: 180px; height: 180px; }
  .hero .fields { display: block; width: 100%; height: 110px; }
  .foot { margin-top: -1rem; }
  a.go { display: inline-block; background: #fff; color: #0C486C !important; font-weight: 650;
         padding: .7rem 1.3rem; border-radius: 8px; text-decoration: none !important; }
  a.go.dark { background: #0C486C; color: #fff !important; }
  a.go:focus-visible, .grove a:focus-visible { outline: 3px solid #F59A1B; outline-offset: 3px; }

  .sec { margin-top: 3.2rem; }
  .sec h2 { font-size: 1.9rem; line-height: 1.2; font-weight: 660; letter-spacing: -0.01em; margin: 0 0 .7rem;
            padding: 0; text-wrap: balance; }
  .sec h3 { font-size: 1.15rem; font-weight: 660; margin: 0 0 .3rem; padding: 0; }
  .sec p { font-size: 1.05rem; line-height: 1.6; margin: 0 0 .9rem; max-width: 66ch; }
  .what { display: grid; grid-template-columns: 5fr 6fr; gap: 3.5rem; align-items: start; }
  .pair { display: grid; grid-template-columns: 1fr 1fr; background: #EDF4F7; border-radius: 14px; overflow: hidden; }
  .pair figure { margin: 0; padding: 1.2rem 1rem 1.3rem; text-align: center; }
  .pair figure + figure { background: #F6EFE2; }
  .pair img { width: 100%; max-width: 230px; height: auto; }
  .pair figcaption { font-size: .98rem; line-height: 1.4; color: #0F2F40; }
  .pair figcaption b { display: block; font-size: 1.08rem; }

  .causes { display: grid; grid-template-columns: 1fr 1fr; gap: 1.7rem 3.5rem; margin-top: 1.5rem; }
  .causes > div { display: grid; grid-template-columns: 46px 1fr; gap: 1.1rem; }
  .causes img { width: 46px; height: 46px; }
  .causes p { font-size: 1rem; margin: 0; }

  .state { background: #E4F0E8CC; margin-top: 3.4rem; padding: 3rem 0 2.6rem; }
  .state .sec { margin-top: 0; }
  .state .bar { max-width: 620px; margin: 1.2rem 0 1.6rem; }
  .grove { display: grid; grid-template-columns: repeat(12, 1fr); gap: 1rem .3rem; margin-bottom: 1.8rem; }
  .grove a { text-align: center; text-decoration: none !important; color: #0F2F40 !important; border-radius: 8px;
             padding: .3rem 0; font-size: .95rem; }
  .grove a:hover { background: #fff; }
  .grove img { width: 100%; max-width: 74px; height: auto; display: block; margin: 0 auto .15rem; }
  @media (max-width: 800px) {
    .hero { background: linear-gradient(#0C486CE0, #0C486CE0), var(--photo) center / cover;
            mask-size: 100% calc(100% - 59px), 100% 60px; }
    .hero .inner { grid-template-columns: 1fr; gap: 1.4rem; padding-top: 2rem; }
    .hero .inner img { order: -1; width: 120px; height: 120px; }
    .hero .fields { height: 60px; }
    .what, .causes { grid-template-columns: 1fr; gap: 1.7rem; }
    .grove { grid-template-columns: repeat(4, 1fr); }
  }
</style>
"""

# leaves of the tree: x, y, angle. A tree at risk keeps only the first ones, so the shape speaks as well as the color
LEAVES = [(50, 16, 90), (30, 30, 35), (70, 30, -35), (22, 48, 10), (78, 48, -10), (40, 40, 60), (60, 40, -60),
          (50, 30, 90), (34, 58, -20), (66, 58, 20), (38, 22, 55), (62, 22, -55), (28, 39, 25), (72, 39, -25)]
LEAF_COUNT = {"green": 14, "orange": 10, "red": 7}


def svg_uri(view, body, extra=""):
    w, h = view.split()[2:]
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}" width="{w}" height="{h}" {extra}>{body}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def drawing(view, body, alt="", css="", extra=""):
    """SVG drawing as an image, because st.html removes inline SVG."""
    return f'<img class="{css}" src="{svg_uri(view, body, extra)}" alt="{alt}">'


def tree(color, leaves=14, extra=""):
    crown = "".join(f'<ellipse cx="{x}" cy="{y}" rx="10" ry="5.5" transform="rotate({a} {x} {y})" fill="{color}"/>'
                    for x, y, a in LEAVES[:leaves])
    trunk = (f'<path d="M50 92 V46 M50 70 L32 54 M50 62 L68 50 M50 50 L40 36 M50 50 L60 36" stroke="{color}" '
             'stroke-width="4" stroke-linecap="round" fill="none"/>')
    return trunk + crown + f'<path d="M14 94 Q50 84 86 94" stroke="{OLIVE}" stroke-width="3" fill="none"/>' + extra


def arrow(x, y, dx, dy, color):
    """Arrow from (x, y), straight along (dx, dy)."""
    x2, y2 = x + dx, y + dy
    size = max(abs(dx), abs(dy))
    ux, uy = dx / size * 5, dy / size * 5
    return (f'<path d="M{x} {y} L{x2} {y2} M{x2 - ux - uy} {y2 - uy + ux} L{x2} {y2} L{x2 - ux + uy} {y2 - uy - ux}" '
            f'stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="none"/>')


def balance(color, leaves, drinks, label):
    """Tree with the water it drinks (blue, from the soil) and the water it loses (orange, to the air)."""
    out = arrow(16, 22, 0, -18, "#C96F00") + arrow(84, 22, 0, -18, "#C96F00") + arrow(50, 2, 0, -18, "#C96F00")
    into = "".join(arrow(x, 120, 0, -18, NAVY) for x in drinks)
    return drawing("0 -22 100 148", tree(color, leaves, out + into), label)


def icon(body):
    return drawing("0 0 48 48", body, extra=f'fill="none" stroke="{NAVY}" stroke-width="3" '
                                            'stroke-linecap="round" stroke-linejoin="round"')


CAUSES = [
    ("Too little rain", "The Souss is semi-arid. Most of the rain falls between autumn and spring, and one dry winter "
                        "can leave the soil dry before summer.",
     icon('<path d="M14 26a8 8 0 0 1 1-16 11 11 0 0 1 20 3 7 7 0 0 1 0 13Z"/><path d="M15 33l-2 6M25 33l-2 6M35 33l-2 6" stroke="#246C54"/>')),
    ("Heat and dry wind", "Hot, dry air pulls water out of the leaves. During the chergui, the hot wind from the "
                          "Sahara, a tree can need far more water than on a normal day.",
     icon('<circle cx="24" cy="18" r="7"/><path d="M24 4v2M10 18H8M40 18h-2M14 8l1 1M34 8l-1 1"/>'
          '<path d="M6 34h26a4 4 0 1 0-4-4M10 42h22" stroke="#246C54"/>')),
    ("Less groundwater", "Most orchards drink from wells. For decades more water was pumped than the rain puts back, "
                         "so the water table goes down and pumping gets harder.",
     icon('<path d="M4 12h40" stroke="#246C54"/><path d="M24 4v30M18 28l6 6 6-6"/><path d="M6 42q5-4 9 0t9 0 9 0 9 0"/>')),
    ("Irrigation that does not match the need", "Water given too late, in too small amounts, or on sandy or salty soil "
                                                "does not reach the roots when the tree needs it.",
     icon('<path d="M4 12h40M14 12v5M34 12v5"/><path d="M14 24c-4 6-4 9 0 9s4-3 0-9Z"/>'
          '<path d="M34 24c-4 6-4 9 0 9s4-3 0-9Z"/><path d="M6 43h36" stroke="#246C54"/>')),
]

# field rows at the foot of the logo, stretched to the width of the page
FIELDS = drawing("0 0 1200 110", f'<path d="M0 62 Q420 -22 1200 48 V110 H0Z" fill="{GREEN}"/>'
                 '<path d="M0 88 Q480 8 1200 68" stroke="#fff" stroke-width="5" fill="none"/>',
                 css="fields", extra='preserveAspectRatio="none"')
FOOT = svg_uri("0 0 1200 110", '<path d="M0 0 H1200 V92 Q560 34 0 110Z"/>', 'preserveAspectRatio="none"')

week = api("/weeks")["weeks"][-1]
status = api("/predictions", week=week)

st.html(f'<style>:root {{ --photo: url("{image_uri(PHOTO)}"); --foot: url("{FOOT}"); }}</style>')
st.html(CSS)
st.html(f"""
<div class="band hero">
  <div class="inner">
    <div>
      <h1>Water stress starts when a tree loses more than it drinks</h1>
      <p>We follow 24 orchards of the Souss plain from space and warn when the next 3 weeks look dry.
         Read what water stress is and where it comes from, then see the state of each parcel.</p>
      <a class="go" href="parcels" target="_self">See the parcels</a>
    </div>
    <img src="{image_uri(LOGO)}" alt="Project logo: a fruit tree, a satellite and a drop of water">
  </div>
  {FIELDS}
</div>""")

st.html(f"""
<div class="sec what">
  <div>
    <h2>What is water stress?</h2>
    <p>A tree drinks through its roots and loses water through its leaves. When the soil cannot give enough,
       the tree closes the pores of its leaves to save water. It then grows less, and the fruit stays small
       or falls.</p>
    <p>Leaves with less water reflect sunlight in another way. The Sentinel-2 satellites measure this every few
       days. We say that a parcel is under stress when its leaves hold clearly less water than is normal for
       this parcel at this time of the year.</p>
  </div>
  <div class="pair">
    <figure>{balance(GREEN, 14, (32, 50, 68), "Tree that drinks as much as it loses")}
      <figcaption><b>Enough water</b>The roots replace what the leaves lose.</figcaption></figure>
    <figure>{balance("#8A6A2F", 7, (50,), "Tree that drinks less than it loses")}
      <figcaption><b>Water stress</b>The leaves lose more than the roots can find.</figcaption></figure>
  </div>
</div>""")

st.html('<div class="sec"><h2>Where it comes from in the Souss</h2><div class="causes">'
        + "".join(f"<div>{svg}<div><h3>{title}</h3><p>{text}</p></div></div>" for title, text, svg in CAUSES)
        + "</div></div>")

seasons = api("/seasons")
st.html('<div class="sec"><h2>What we measured on the 24 parcels</h2>'
        "<p>Each season runs from September to August. Stress can stay high after a wetter winter, so rain alone "
        "does not explain it.</p></div>")
rain, stress = st.columns(2, gap="large")
with rain:
    st.markdown("**Rain per season, in mm**")
    st.altair_chart(season_chart(seasons, "rain_mm", NAVY, ".0f", "Rain (mm)"), width="stretch", theme=None)
with stress:
    st.markdown("**Share of weeks under stress**")
    st.altair_chart(season_chart(seasons, "stress_share", GREEN, ".0%", "Weeks under stress"),
                    width="stretch", theme=None)
st.caption("Rain: ERA5-Land, a weather model, not a rain gauge. Stress: Sentinel-2, compared with the normal of "
           "2017 to 2022 for each parcel.")

trees = "".join(
    f'<a href="parcels?parcel={p["parcel_id"]}" target="_self" title="{p["headline"]}" '
    f'aria-label="Parcel {p["parcel_id"]}, {LEVEL_TEXT[p["level"]]}">'
    f'{drawing("0 0 100 100", tree(LEVEL_COLOR[p["level"]], LEAF_COUNT[p["level"]]))}'
    f'<span style="color:{LEVEL_COLOR[p["level"]]}">{LEVEL_ICON[p["level"]]}</span> {p["parcel_id"]}</a>'
    for p in sorted(status, key=lambda p: p["parcel_id"]))
st.html(f"""
<div class="band state"><div class="inner"><div class="sec">
  <h2>{lead_sentence(status, week)}</h2>
  <p>State of the 24 parcels in the week of {day(week)}, the newest images we have. Each tree is one parcel.
     Choose one to open it on the map.</p>
  <div class="bar">{summary(status)}</div>
  <div class="grove">{trees}</div>
  <a class="go dark" href="parcels" target="_self">See the parcels on the map</a>
</div></div></div>""")

footer()

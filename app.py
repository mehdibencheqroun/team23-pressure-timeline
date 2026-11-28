"""Pressure timeline - Team 23 (GT CS 4605/7470, Fall 2026).

Upload a phyphox pressure recording and see what the phone did: when it was
still, when it went up or down, by how much, and which of our reference
buildings its pressure matches.

Run locally:   streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import app_core as core
import phyphox_io as pio
import team23_pipeline as tp

HERE = Path(__file__).parent
st.set_page_config(page_title="Pressure timeline · Team 23", page_icon="📈", layout="centered")


# --------------------------------------------------------------------------- cached resources
@st.cache_data(show_spinner=False)
def load_fingerprints() -> pd.DataFrame | None:
    try:
        return pd.read_csv(HERE / "building_fingerprints.csv", index_col=0)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_samples() -> pd.DataFrame:
    try:
        return pd.read_csv(HERE / "samples" / "index.csv")
    except Exception:
        return pd.DataFrame(columns=["file", "label", "truth"])


@st.cache_data(ttl=900, show_spinner=False)
def _iem_cached(start_iso: str, end_iso: str) -> pd.DataFrame:
    return pio.fetch_iem(pd.Timestamp(start_iso), pd.Timestamp(end_iso))


def fetch_atl(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """IEM fetch, cached for 15 minutes per whole-hour window so reruns do not hit the archive again."""
    return _iem_cached(start.floor("h").isoformat(), end.ceil("h").isoformat())


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    floor_height = st.number_input(
        "Height of one floor (m)", min_value=2.5, max_value=8.0, value=4.0, step=0.1, format="%.1f",
        help="Floors are counted as height change ÷ this value. 4 m is our default guess; lobbies are often taller.")
    phone_offset = st.number_input(
        "This phone's offset (hPa)", value=0.0, step=0.01, format="%.2f",
        help="Our building database was recorded on one iPhone. Every phone reads a constant amount higher or "
             "lower. Enter this phone's reading minus the reference phone's, measured side by side. "
             "Only the building match needs it.")
    manual_mslp = st.number_input(
        "ATL sea-level pressure (hPa), optional", value=None, min_value=950.0, max_value=1060.0, step=0.1,
        format="%.1f", placeholder="fetched automatically",
        help="Only needed if the automatic download fails (for example with no internet). "
             "Use the sea-level pressure from the latest ATL airport METAR.")
    st.divider()
    st.caption(f"Team 23 · Mehdi Bencheqroun and Nho Bao (Brian) Dinh · CS 4605/7470 · app {core.APP_VERSION}")

# --------------------------------------------------------------------------- header and input
st.title("Pressure timeline")
st.write("Upload a pressure recording from the **phyphox** app and see what your phone did: "
         "when it stayed at one height, when it went up or down, and by how much.")

with st.expander("How to record and export from phyphox"):
    st.markdown(
        "1. Open **phyphox** and choose **Pressure**.\n"
        "2. Press ▶ and carry the phone as usual. Stand still for about 10 seconds before and after each "
        "staircase or elevator.\n"
        "3. Press ⏸, then **⋮ → Export Data → CSV (Comma, decimal point)**.\n"
        "4. Save the .zip (for example to Files) and upload it here. The single *Raw Data.csv* also works, "
        "but then the app does not know when you recorded.")

uploaded = st.file_uploader("phyphox export (.zip or .csv)", type=["zip", "csv"])
samples = load_samples()
choice = None
if len(samples):
    choice = st.selectbox("…or try one of our own recordings", samples.label, index=None,
                          placeholder="Choose a sample recording")

name = raw = truth = None
if uploaded is not None:
    name, raw = uploaded.name, uploaded.getvalue()
elif choice:
    row = samples[samples.label == choice].iloc[0]
    try:
        name, raw, truth = row.file, (HERE / "samples" / row.file).read_bytes(), row.truth
    except OSError:
        st.error("That sample file is missing from the app folder.")

if raw is None:
    st.info("Waiting for a recording. Nothing you upload is stored: it is analysed in memory and discarded.")
    st.stop()

# --------------------------------------------------------------------------- read
try:
    rec = pio.read_upload(name, raw)
except pio.UploadError as e:
    st.error(f"**Can't use this file.** {e}")
    st.stop()
except Exception as e:  # anything we did not foresee: say so plainly, keep the app alive
    st.error("**Can't read this file.** It does not look like a phyphox pressure export. "
             "In phyphox, choose ⋮ → Export Data → CSV (Comma, decimal point) and upload the .zip.")
    with st.expander("Technical details"):
        st.code(f"{type(e).__name__}: {e}")
    st.stop()

manual_start = None
if rec.start_time is None:
    with st.expander("This file has no clock time. Add it to match buildings", expanded=True):
        st.caption("A phyphox .zip carries its start time; a single CSV does not. Without it the timeline still "
                   "works, but the weather correction and building match are skipped.")
        c1, c2 = st.columns(2)
        day = c1.date_input("Date of the recording", value=None)
        tod = c2.time_input("Start time (Atlanta time)", value=None, step=60)
        if day and tod:
            manual_start = pd.Timestamp.combine(day, tod).tz_localize(core.LOCAL_TZ).tz_convert("UTC")

# --------------------------------------------------------------------------- analyse
try:
    with st.spinner("Analysing…"):
        a = core.analyse_recording(rec, load_fingerprints(), floor_height_m=floor_height,
                                   phone_offset_hPa=phone_offset, manual_start=manual_start,
                                   manual_mslp=manual_mslp, fetch=fetch_atl)
except Exception as e:
    st.error("**Something went wrong while analysing this recording.** The file was read correctly, "
             "so this is a bug on our side. Please send us the file.")
    with st.expander("Technical details"):
        st.code(f"{type(e).__name__}: {e}")
    st.stop()

# --------------------------------------------------------------------------- results
ins = a.insights
moves = [s for s in a.segments if s["type"] != "still"]
st.subheader("What happened")
st.markdown(f"**{core.headline(a)}**")
if truth:
    st.caption(f"Sample recording. {truth}.")

floors_up = sum(s["floors"] for s in moves if s["type"] == "up")
floors_down = sum(s["floors"] for s in moves if s["type"] == "down")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Length", core.clock(ins["duration_s"]))
m2.metric("At one height", core.clock(core.still_seconds(a)))
m3.metric("Went up", f"{ins['climbed_m']:.1f} m")
m4.metric("Went down", f"{ins['descended_m']:.1f} m")
if floors_up:
    m3.caption(f"about {core.plural(floors_up, 'floor')}")
if floors_down:
    m4.caption(f"about {core.plural(floors_down, 'floor')}")

view = st.radio("Plot", ["Pressure (hPa)", "Height change (m)"], horizontal=True, label_visibility="collapsed")
fig = core.make_figure(a, "pressure" if view.startswith("Pressure") else "height", dark=is_dark())
st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
st.caption("Pressure falls as you go up (about 1 hPa per 8.4 m), so a falling line means climbing."
           if view.startswith("Pressure") else
           "Height is worked out from pressure alone, so slow weather changes show up as slow height changes.")

st.subheader("Timeline")
st.table(core.timeline_table(a).set_index("Time"))

st.subheader("Where")
bs = core.building_summary(a)
if a.atl.ok and len(bs):
    st.table(bs.set_index("Building"))
    st.caption("A match means your weather-corrected pressure equals that of our reference spot in that "
               "building, so you were at the same altitude. Another building at the same altitude would look "
               "the same. Confidence: 0 = the runner-up is just as close, 1 = nothing else is close.")
elif a.atl.ok:
    st.write("No building database is loaded, so buildings are not matched.")
else:
    st.write("Buildings are not matched for this recording.")
(st.caption if a.atl.ok else st.warning)(a.atl.message)

for note in rec.notes:
    st.warning(note)

st.subheader("Download")
stem = Path(name).stem
d1, d2 = st.columns(2)
d1.download_button("Result as JSON", core.to_json(a, name), file_name=f"{stem}_timeline.json",
                   mime="application/json", help="Segments, insights and caveats, for the narrative layer.")
d2.download_button("Timeline as CSV", core.timeline_table(a).to_csv(index=False),
                   file_name=f"{stem}_timeline.csv", mime="text/csv")

with st.expander("What this app cannot tell you"):
    st.markdown("\n".join(f"- {c}" for c in core.CAVEATS))
with st.expander("About this recording"):
    when = ("unknown" if a.start_time is None else
            a.start_time.tz_convert(core.LOCAL_TZ).strftime("%-d %b %Y, %H:%M:%S") + " (Atlanta time)")
    st.markdown(f"- File used: `{rec.source}`\n- Started: {when}\n- Readings: {len(rec.t)} "
                f"(one every {pd.Series(rec.t).diff().median():.2f} s)\n- Phone: {rec.device or 'not recorded'}")

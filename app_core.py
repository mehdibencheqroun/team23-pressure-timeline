"""app_core.py - everything the web app does that is not layout.

Runs team23_pipeline.analyse() on an uploaded recording and turns its output
into the things the page shows: readable timeline rows, summary numbers, a
figure and a JSON document. No Streamlit imports here, so it can be tested
(and reused by the notebook or the narrative layer) on its own.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import phyphox_io as pio
import team23_pipeline as tp

APP_VERSION = "0.1 (16 Nov 2026)"
LOCAL_TZ = "America/New_York"
TIE_HPA = 0.1   # two fingerprints this close to the reading cannot be told apart: the median distance
                # of a held-out visit from its own building's fingerprint is 0.11 hPa (notebook, section 5 data)

CAVEATS = [
    "A building match means the weather-corrected pressure equals that of our reference spot in that "
    "building, i.e. you are at the same altitude. A building we have not measured at the same altitude "
    "looks identical: our own Scheller recordings come out as Barnes & Noble.",
    "The database has 5 buildings, one spot each, measured on 21 and 27 October 2026 with one iPhone "
    "(BIOS, Barnes & Noble, ES&T, GLC, Parking Deck W23). GLC and Parking Deck W23 are 0.02 hPa apart "
    "and cannot be told apart.",
    "Another phone reads a constant amount higher or lower (two iPhones we compared differ by 1.38 hPa, "
    "about 11.5 m). Building matches from another phone are wrong unless its offset is entered in Settings. "
    "Movements, heights and floor counts are not affected.",
    "Floor counts are the height change divided by an assumed floor height (4 m unless changed in "
    "Settings). They have not been checked against real floor labels yet.",
    "Stairs or elevator is decided from how fast pressure changes. In 203 labelled trips (2 people, "
    "2 phones, ES&T, the W23 parking deck and 3 homes) every trip below 0.05 hPa/s was stairs and every trip from "
    "0.066 hPa/s was an elevator. In between, fast one-floor stair climbs and a slow elevator overlap, so "
    "the app says it is unsure. Other people, phones and elevators may differ.",
    "Pressure cannot tell walking on one floor from standing still: both show as “still”.",
    "A movement must change pressure by at least 0.2 hPa (about 1.7 m) to be reported.",
]


# --------------------------------------------------------------------------- small formatters
def clock(sec: float, hours: bool = False) -> str:
    """Elapsed seconds as m:ss (or h:mm:ss)."""
    sec = int(round(max(0.0, sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if (hours or h) else f"{m}:{s:02d}"


def spoken(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} h {m} min"
    return f"{m} min {s} s" if m else f"{s} s"


def times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


# --------------------------------------------------------------------------- analysis
@dataclass
class Analysis:
    rec: pio.Recording
    start_time: pd.Timestamp | None       # UTC; from the file, or typed in
    t1: np.ndarray                         # 1-s grid, as analysed
    p1: np.ndarray
    segments: list
    insights: dict
    atl: pio.AtlStatus
    settings: dict


def analyse_recording(rec: pio.Recording, fingerprints: pd.DataFrame | None, floor_height_m: float = 4.0,
                      phone_offset_hPa: float = 0.0, manual_start: pd.Timestamp | None = None,
                      manual_mslp: float | None = None, fetch=pio.fetch_iem) -> Analysis:
    start = rec.start_time if rec.start_time is not None else manual_start
    end = None if start is None else start + pd.Timedelta(seconds=float(rec.t[-1]))
    atl, status = pio.get_atl(start, end, manual_mslp, fetch=fetch)
    res = tp.analyse(rec.t, rec.p, start_time=start, atl=atl, fingerprints=fingerprints,
                     phone_offset_hPa=phone_offset_hPa, floor_height_m=floor_height_m,
                     max_match_hPa=tp.NO_MATCH_HPA, atl_hold_s=pio.ATL_HOLD_S, weather_at="segment")
    t1, p1 = tp.one_hz(rec.t, rec.p)
    settings = {"floor_height_m": floor_height_m, "phone_offset_hPa": phone_offset_hPa,
                "min_movement_hPa": tp.FLOOR_STEP_HPA, "stairs_max_rate_hPa_s": tp.STAIRS_MAX_RATE,
                "elevator_min_rate_hPa_s": tp.ELEVATOR_MIN_RATE,
                "merge_gap_s": tp.MERGE_GAP_S, "no_match_beyond_hPa": tp.NO_MATCH_HPA, "tie_within_hPa": TIE_HPA}
    a = Analysis(rec, start, t1, p1 - phone_offset_hPa, res["segments"], res["insights"], status, settings)
    for s in a.segments:                      # readable extras, also for the JSON
        s["when"] = f"{clock(s['start_s'])}–{clock(s['end_s'])}"
        if start is not None:
            s["start_clock"] = _local_clock(start, s["start_s"])
            s["end_clock"] = _local_clock(start, s["end_s"])
        s["text"] = describe(s)
    return a


def _local_clock(start: pd.Timestamp, sec: float) -> str:
    return (start + pd.Timedelta(seconds=float(sec))).tz_convert(LOCAL_TZ).strftime("%H:%M:%S")


def building_label(s: dict) -> tuple[str, str]:
    """(kind, label) for a still period. kind: 'match', 'tie', 'none' or 'unknown' (no weather data)."""
    near = s.get("nearest_building")
    if near is None:
        return "unknown", ""
    if s.get("building") is None:
        return "none", f"no match in our database (nearest: {near}, {s['building_distance_hPa']:.2f} hPa away)"
    d1, d2, second = s["building_distance_hPa"], s.get("runner_up_distance_hPa"), s.get("runner_up_building")
    if second and d2 is not None and d2 - d1 < TIE_HPA:
        return "tie", f"{near} or {second}"
    return "match", near


def details(s: dict) -> str:
    """What we can say about a segment beyond 'still' / 'went up' / 'went down'."""
    if s["type"] != "still":
        mode = {"stairs": "by stairs", "elevator": "by elevator"}.get(s["mode"], "by stairs or elevator (unsure)")
        return (f"{abs(s['delta_height_m']):.1f} m (about {plural(s['floors'], 'floor')}) {mode}, "
                f"{abs(s['delta_height_m']) / s['duration_s']:.2f} m/s")
    parts = []
    kind, label = building_label(s)
    if kind == "match":
        parts.append(f"pressure matches {label} (confidence {s['confidence']:.2f})")
    elif kind == "tie":
        parts.append(f"pressure matches {label} (too close to tell apart)")
    elif kind == "none":
        parts.append(label)
    f = s.get("floor_relative_to_start", 0)
    if f:
        parts.append(f"{plural(abs(f), 'floor')} {'above' if f > 0 else 'below'} the start")
    if s.get("range_hPa", 0) >= 0.1:
        w = s.get("weather_change_hPa")
        parts.append(f"pressure drifted {s['range_hPa']:.2f} hPa while ATL airport changed {w:+.2f} hPa (weather)"
                     if w is not None and abs(w) >= 0.5 * s["range_hPa"] else
                     f"pressure changed slowly by {s['range_hPa']:.2f} hPa (a ramp, a slow walk or ventilation)")
    return "; ".join(parts)


def describe(s: dict) -> str:
    """One readable phrase for a segment, e.g. 'Went up 9.5 m (about 2 floors) by stairs, 0.12 m/s'."""
    d = details(s)
    if s["type"] == "still":
        return "Still" + (f": {d}" if d else "")
    return f"Went {s['type']} {d}"


# --------------------------------------------------------------------------- what the page shows
def still_seconds(a: "Analysis") -> float:
    """Time spent at one height. The pipeline counts both end samples of every
    still period, which can exceed the recording length by a second or two."""
    return min(a.insights["time_still_s"], a.insights["duration_s"])


def headline(a: Analysis) -> str:
    moves = [s for s in a.segments if s["type"] != "still"]
    ins = a.insights
    if not moves:
        return (f"No floor change in this {spoken(ins['duration_s'])} recording: the phone stayed at the same "
                "height (standing still or walking on one floor).")
    ups = [s for s in moves if s["type"] == "up"]
    downs = [s for s in moves if s["type"] == "down"]
    parts = []
    if ups:
        parts.append(f"went up {times(len(ups))} ({ins['climbed_m']:.1f} m, "
                     f"about {plural(sum(s['floors'] for s in ups), 'floor')})")
    if downs:
        parts.append(f"went down {times(len(downs))} ({ins['descended_m']:.1f} m, "
                     f"about {plural(sum(s['floors'] for s in downs), 'floor')})")
    return (f"In this {spoken(ins['duration_s'])} recording you " + " and ".join(parts) +
            f", and stayed at one height for {spoken(still_seconds(a))}.")


def timeline_table(a: Analysis) -> pd.DataFrame:
    icon = {"still": "●\u00a0Still", "up": "▲\u00a0Up", "down": "▼\u00a0Down"}
    rows = []
    for s in a.segments:
        row = {"Time": s["when"]}
        if a.start_time is not None:
            row["Clock"] = s["start_clock"]
        row["What"] = icon[s["type"]]
        row["Details"] = details(s)
        rows.append(row)
    return pd.DataFrame(rows)


def story_lines(a: Analysis) -> list[str]:
    return [f"{s['when']}  {s['text']}" for s in a.segments]


def building_summary(a: Analysis) -> pd.DataFrame:
    """Time spent still per building label, with the best confidence seen."""
    rows = {}
    for s in a.segments:
        if s["type"] != "still":
            continue
        kind, label = building_label(s)
        if kind == "unknown":
            continue
        key = label if kind != "none" else "Not in our database"
        r = rows.setdefault(key, {"Building": key, "seconds": 0.0, "conf": None, "kind": kind})
        r["seconds"] += s["end_s"] - s["start_s"]
        if kind == "match":
            r["conf"] = max(r["conf"] or 0.0, s["confidence"])
    out = pd.DataFrame(rows.values())
    if out.empty:
        return out
    out["Time there"] = out.seconds.map(clock)
    out["Confidence"] = [f"{r.conf:.2f}" if r.kind == "match" else
                         ("cannot tell these two apart" if r.kind == "tie" else "–") for r in out.itertuples()]
    return out.sort_values("seconds", ascending=False)[["Building", "Time there", "Confidence"]]


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return str(o)


def to_json(a: Analysis, file_name: str) -> str:
    """Everything the narrative layer needs, in one document."""
    rec = a.rec
    doc = {
        "app_version": APP_VERSION,
        "file": file_name,
        "recording": {
            "start_time_utc": a.start_time, "start_time_local": None if a.start_time is None
            else a.start_time.tz_convert(LOCAL_TZ).isoformat(),
            "start_time_source": None if a.start_time is None else ("file" if rec.start_time is not None else "typed in"),
            "duration_s": round(rec.duration_s, 1), "readings": int(len(rec.t)),
            "median_interval_s": round(float(np.median(np.diff(rec.t))), 3),
            "device": rec.device, "source_file": rec.source, "notes": rec.notes},
        "weather": {"used": a.atl.ok, "source": a.atl.source, "reports": a.atl.reports,
                    "latest_report_utc": a.atl.latest_report, "note": a.atl.message},
        "settings": a.settings,
        "headline": headline(a),
        "story": story_lines(a),
        "segments": a.segments,
        "insights": a.insights,
        "caveats": CAVEATS,
    }
    return json.dumps(doc, indent=1, default=_jsonable, ensure_ascii=False)


# --------------------------------------------------------------------------- figure
PALETTE = {  # validated with the dataviz palette checker in both modes (blue/orange, CVD-safe)
    False: {"up": "#2a78d6", "down": "#eb6834", "still": "#898781", "ink": "#0b0b0b", "muted": "#52514e",
            "grid": "#e1e0d9", "axis": "#c3c2b7"},
    True: {"up": "#3987e5", "down": "#d95926", "still": "#898781", "ink": "#f0efec", "muted": "#c3c2b7",
           "grid": "#2c2c2a", "axis": "#383835"},
}


def _height(p):
    return 44330.8 * (1 - (np.asarray(p, float) / 1013.25) ** 0.190263)


def make_figure(a: Analysis, y: str = "pressure", dark: bool = False):
    """Pressure (or height change) against elapsed time; the line is coloured by
    what the phone was doing, and each movement is shaded and labelled."""
    import plotly.graph_objects as go
    c = PALETTE[bool(dark)]
    t, p = a.t1, a.p1
    val = p if y == "pressure" else _height(p) - _height(np.median(p[:3]))
    state = np.zeros(len(t), int)                        # 0 still, 1 up, 2 down
    for s in a.segments:
        if s["type"] != "still":
            state[(t >= s["start_s"]) & (t <= s["end_s"])] = 1 if s["type"] == "up" else 2
    long = t[-1] - t[0] >= 3600
    x = pd.to_datetime(t, unit="s")                      # a date axis gives m:ss ticks that survive zooming
    fmt = "%-H:%M:%S" if long else "%-M:%S"
    unit = "hPa" if y == "pressure" else "m"
    fig = go.Figure()
    for code, name, col in ((0, "Still", c["still"]), (1, "Going up", c["up"]), (2, "Going down", c["down"])):
        on = state == code
        if not on.any():
            continue
        show = on | np.r_[False, on[:-1]]                # include the next sample so the line has no gaps
        fig.add_trace(go.Scatter(x=x, y=np.where(show, val, np.nan), mode="lines", name=name,
                                 line=dict(color=col, width=2), connectgaps=False,
                                 hovertemplate=f"%{{y:.2f}} {unit}<extra>{name}</extra>"))
    moves = [s for s in a.segments if s["type"] != "still"]
    for s in moves:
        x0, x1 = pd.to_datetime(s["start_s"], unit="s"), pd.to_datetime(s["end_s"], unit="s")
        fig.add_vrect(x0=x0, x1=x1, fillcolor=c[s["type"]], opacity=0.10, line_width=0, layer="below")
        if len(moves) <= 12:
            arrow = "▲" if s["type"] == "up" else "▼"
            fig.add_annotation(x=x0 + (x1 - x0) / 2, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                               text=f"{arrow} {abs(s['delta_height_m']):.1f} m", font=dict(size=12, color=c["ink"]))
    # Never zoom in further than twice the smallest movement we report, so that
    # sensor noise on a level walk does not look like a climb.
    min_span = 2 * tp.FLOOR_STEP_HPA if y == "pressure" else 2 * abs(tp.height_change_m(tp.FLOOR_STEP_HPA))
    lo, hi = float(np.nanmin(val)), float(np.nanmax(val))
    span = max(hi - lo, min_span) * 1.08
    y_range = [(lo + hi) / 2 - span / 2, (lo + hi) / 2 + span / 2]
    fig.update_layout(
        height=400, margin=dict(l=64, r=16, t=56, b=56), hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=c["muted"], size=13, family='"Source Sans Pro", "Source Sans 3", system-ui, -apple-system, "Segoe UI", sans-serif'),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0, font=dict(color=c["muted"])),
        xaxis=dict(title="Time since the start of the recording", tickformat=fmt, hoverformat=fmt,
                   gridcolor=c["grid"], linecolor=c["axis"], zeroline=False, automargin=True),
        yaxis=dict(title="Pressure (hPa)" if y == "pressure" else "Height change since the start (m)",
                   gridcolor=c["grid"], linecolor=c["axis"], zeroline=False, automargin=True, range=y_range,
                   tickformat=".2f" if y == "pressure" else ".1f"),
    )
    return fig

"""team23_pipeline.py - turn an uploaded phyphox pressure recording into a timeline.

Shared by the analysis notebook and the web app. Main entry point:
    analyse(t, p, start_time=None, atl=None, fingerprints=None, floor_map=None,
            phone_offset_hPa=0.0, floor_step_hPa=None, floor_height_m=4.0,
            max_match_hPa=None, atl_hold_s=0.0, weather_at="start")
or, for an exported phyphox folder / zip / CSV:
    analyse_file(path, **same_options)

Units: seconds, hPa, metres. Pressure falls by roughly 1 hPa per 8.4 m near
Atlanta's altitude, so a negative pressure change means the phone went up.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FLOOR_STEP_HPA = 0.2          # Muralidharan et al. (2014): minimum pressure change for a floor change
STAIRS_MAX_RATE = 0.05        # hPa/s. Below this: stairs. Set from 203 labelled trips (Nov 2026): every elevator
ELEVATOR_MIN_RATE = 0.066     # trip was >= 0.055 hPa/s, every stair trip <= 0.065. Between the two: unsure, because
                              # fast one-floor stair trips and a slow elevator (building 2) overlap there.
MERGE_GAP_S = 15              # same-direction movements closer than this are one trip (landings, turns)
NO_MATCH_HPA = 0.5            # about one floor (4 m). Leaving one session out, 13 of 15 visits were within 0.17 hPa
                              # of their own building's fingerprint (the other two, both BIOS, were 0.61 and 0.75).
                              # Provisional; only applied when analyse(max_match_hPa=...) is set (the web app does).


# --------------------------------------------------------------------------- loading
def load_phyphox(path):
    """Return (t, p, start_time) from a phyphox export: a folder, a .zip, or a CSV.
    start_time comes from meta/time.csv when present, else None."""
    path = Path(path)
    files = {}
    if path.suffix.lower() == ".zip":
        z = zipfile.ZipFile(path)
        for n in z.namelist():
            files[Path(n).name] = z.read(n)
    elif path.is_dir():
        for f in path.rglob("*.csv"):
            files[f.name] = f.read_bytes()
    else:
        files[path.name] = path.read_bytes()
        for extra in (path.parent / "time.csv", path.parent / "meta" / "time.csv"):
            if extra.exists():
                files["time.csv"] = extra.read_bytes()
    name = next((n for n in ("Barometer.csv", "Raw Data.csv", "Pressure.csv") if n in files),
                next(n for n in files if n != "time.csv" and n != "device.csv"))
    df = pd.read_csv(io.BytesIO(files[name])).iloc[:, :2].dropna()
    t, p = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
    start = None
    if "time.csv" in files:
        ev = pd.read_csv(io.BytesIO(files["time.csv"]))
        first = ev[ev["event"] == "START"].iloc[0]
        start = pd.to_datetime(first["system time"], unit="s", utc=True)
    return t, p, start


def one_hz(t, p):
    grid = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1)
    return grid, np.interp(grid, t, p)


def height_change_m(dp_hpa, p_ref=990.0):
    """Height change for a pressure change, international barometric formula."""
    h = lambda x: 44330.8 * (1 - (x / 1013.25) ** 0.190263)
    return float(h(p_ref + dp_hpa) - h(p_ref))


# --------------------------------------------------------------------------- segmentation
def _median5(p):
    return pd.Series(p).rolling(5, center=True, min_periods=1).median().to_numpy()


def hmm_states(p, rate=0.012, sd_still=0.0015, sd_move=0.008, stay=0.95):
    """3-state hidden Markov model (0 still, 1 up, 2 down) on 1-s pressure
    differences of the median-smoothed signal, decoded with Viterbi."""
    y = _median5(p)
    d = np.diff(y, prepend=y[0])
    mu = np.array([0.0, -rate, rate]); sd = np.array([sd_still, sd_move, sd_move])
    logB = -0.5 * ((d[:, None] - mu) / sd) ** 2 - np.log(sd)
    A = np.full((3, 3), (1 - stay) / 2); np.fill_diagonal(A, stay); logA = np.log(A)
    n = len(d); V = np.log([0.8, 0.1, 0.1]) + logB[0]; ptr = np.zeros((n, 3), int)
    for k in range(1, n):
        s = V[:, None] + logA; ptr[k] = s.argmax(0); V = s.max(0) + logB[k]
    st = np.zeros(n, int); st[-1] = V.argmax()
    for k in range(n - 1, 0, -1):
        st[k - 1] = ptr[k, st[k]]
    return st, y


def _runs(mask):
    out, s = [], None
    for k, m in enumerate(mask):
        if m and s is None: s = k
        if not m and s is not None: out.append((s, k - 1)); s = None
    if s is not None: out.append((s, len(mask) - 1))
    return out


def segment(t, p, min_still_s=5, min_dp=FLOOR_STEP_HPA, merge_gap_s=MERGE_GAP_S):
    """Return a list of segments in time order: still periods and vertical trips.
    t, p must be on a 1-s grid (use one_hz)."""
    st, y = hmm_states(p)
    moving = st > 0
    for a, b in _runs(~moving):                        # short pauses inside a movement
        if b - a + 1 < min_still_s and a > 0 and b < len(y) - 1:
            moving[a:b + 1] = True
    moves = []
    for a, b in _runs(moving):
        pre = y[max(0, a - 3):a] if a > 0 else y[:1]
        post = y[b + 1:b + 4] if b < len(y) - 1 else y[-1:]
        dp = post.mean() - pre.mean()
        if abs(dp) >= min_dp:
            moves.append([a, b, dp])
    merged = []                                        # landings between flights of stairs
    for m in moves:
        if merged and np.sign(m[2]) == np.sign(merged[-1][2]) and t[m[0]] - t[merged[-1][1]] <= merge_gap_s:
            merged[-1][1] = m[1]; merged[-1][2] += m[2]
        else:
            merged.append(m)
    segs, cursor = [], 0
    for a, b, dp in merged:
        if a > cursor:
            segs.append(_still(t, y, cursor, a - 1))
        dur = t[b] - t[a] + 1
        rate = abs(dp) / dur
        segs.append({"type": "up" if dp < 0 else "down", "start_s": float(t[a]) + 0.0, "end_s": float(t[b]),
                     "delta_hPa": round(float(dp), 3), "delta_height_m": round(height_change_m(dp, y[a]), 2),
                     "duration_s": round(float(dur), 1), "rate_hPa_s": round(float(rate), 4),
                     "mode": travel_mode(rate)})
        cursor = b + 1
    if cursor < len(y):
        segs.append(_still(t, y, cursor, len(y) - 1))
    return [s for s in segs if s["type"] != "still" or s["end_s"] - s["start_s"] >= 2]


def travel_mode(rate_hPa_s: float) -> str:
    """'stairs', 'elevator' or 'unsure' from the average rate of pressure change of a trip."""
    if rate_hPa_s < STAIRS_MAX_RATE:
        return "stairs"
    return "elevator" if rate_hPa_s >= ELEVATOR_MIN_RATE else "unsure"


def _still(t, y, a, b):
    """A still period. range_hPa flags slow changes the movement model treats
    as still (a ramp, a very slow walk, or the building's ventilation)."""
    return {"type": "still", "start_s": max(0.0, float(t[a])), "end_s": float(t[b]),
            "mean_hPa": round(float(y[a:b + 1].mean()), 3),
            "range_hPa": round(float(np.ptp(y[a:b + 1])), 3)}


# --------------------------------------------------------------------------- weather and building
def atl_at(atl: pd.DataFrame, when, hold_s: float = 0.0) -> float:
    """ATL mean sea-level pressure (hPa) interpolated to a time; NaN if no
    reports within two hours on both sides. atl needs columns utc, mslp.
    hold_s > 0 lets a time up to hold_s after the latest report use that
    report as is (for a recording uploaded before the next hourly report)."""
    x = (pd.to_datetime(atl["utc"], utc=True)
         - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    ts = pd.Timestamp(when).tz_convert("UTC").timestamp()
    i = int(np.searchsorted(x, ts))
    m = atl["mslp"].to_numpy(float)
    if i == len(x) and len(x) and 0 <= ts - x[-1] <= hold_s: return float(m[-1])
    if i == 0 or i == len(x): return np.nan
    if x[i] - x[i - 1] > 2 * 3600: return np.nan
    return float(m[i - 1] + (m[i] - m[i - 1]) * (ts - x[i - 1]) / (x[i] - x[i - 1]))


def guess_building(corrected_hpa, fingerprints: pd.DataFrame):
    """Nearest building spot by ATL-corrected pressure. fingerprints: index =
    building, columns mean, sd. Confidence = how much nearer the best match is
    than the runner-up (0 = tie, 1 = clear)."""
    d = (fingerprints["mean"] - corrected_hpa).abs().sort_values()
    if len(d) < 2: return d.index[0], None
    conf = float(1 - d.iloc[0] / d.iloc[1]) if d.iloc[1] > 0 else 0.0
    return d.index[0], round(conf, 2)


def match_building(corrected_hpa, fingerprints: pd.DataFrame, max_distance_hPa=None) -> dict:
    """guess_building plus the evidence behind it: distance to the nearest
    fingerprint, the runner-up, and whether the nearest one is close enough to
    count as a match (always True when max_distance_hPa is None).
    A match means "same pressure altitude as our reference spot": a building
    we have not fingerprinted at the same height looks identical."""
    name, conf = guess_building(corrected_hpa, fingerprints)
    d = (fingerprints["mean"] - corrected_hpa).abs().sort_values()
    dist = float(d.iloc[0])
    return {"nearest": name, "confidence": conf, "distance_hPa": round(dist, 3),
            "runner_up": d.index[1] if len(d) > 1 else None,
            "runner_up_distance_hPa": round(float(d.iloc[1]), 3) if len(d) > 1 else None,
            "matched": bool(max_distance_hPa is None or dist <= max_distance_hPa)}


# --------------------------------------------------------------------------- floors
def floors_relative(segs, floor_step_hPa=None, floor_height_m=4.0):
    """Floor of every still period relative to the first one (0 = start floor).
    Uses the building's pressure step per floor if known, else a typical height."""
    f, out = 0, []
    for s in segs:
        if s["type"] in ("up", "down"):
            n = (abs(s["delta_hPa"]) / floor_step_hPa if floor_step_hPa
                 else abs(s["delta_height_m"]) / floor_height_m)
            s["floors"] = max(1, int(round(n)))
            f += s["floors"] if s["type"] == "up" else -s["floors"]
        else:
            s["floor_relative_to_start"] = f
        out.append(s)
    return out


def floors_hmm(segs, floor_map_hPa, sigma=0.07, offset_grid=np.arange(-2.5, 2.51, 0.01),
               offset_prior_sd=None):
    """Absolute floor of each still period from a building floor map (pressure
    of each floor, ATL-corrected, index = floor number). Hidden Markov model over
    the still periods: the phone stays on a floor while still and moves in the
    detected direction between still periods. The unknown pressure offset of
    the phone/day is searched over a grid, so no calibration or entry floor is
    needed; offset_prior_sd adds a prior when the phone is calibrated."""
    still = [s for s in segs if s["type"] == "still"]
    obs = np.array([s["mean_hPa"] for s in still])
    F = len(floor_map_hPa); mp = np.asarray(floor_map_hPa, float)
    dirs, k = [], 0
    for s in segs:
        if s["type"] == "still":
            k += 1
        elif k > 0:
            dirs.append((k - 1, 1 if s["type"] == "up" else -1))
    move = dict(dirs)
    trans = []
    for k in range(len(obs) - 1):
        T = np.full((F, F), -np.inf); d = move.get(k, 0)
        for i in range(F):
            for j in range(F):
                if (d == 0 and i == j) or (d == 1 and j > i) or (d == -1 and j < i):
                    T[i, j] = 0 if d == 0 else -np.log(F)
        trans.append(T)
    best = None
    for b in offset_grid:
        ll = -0.5 * ((obs[:, None] - (mp[None, :] + b)) / sigma) ** 2
        V = ll[0].copy(); ptr = []
        for k, T in enumerate(trans):
            sc = V[:, None] + T; ptr.append(sc.argmax(0)); V = sc.max(0) + ll[k + 1]
        score = V.max() - (0 if offset_prior_sd is None else 0.5 * (b / offset_prior_sd) ** 2)
        if best is None or score > best[0]:
            path = [int(V.argmax())]
            for pk in reversed(ptr): path.append(int(pk[path[-1]]))
            best = (score, path[::-1], b)
    for s, f in zip(still, best[1]):
        s["floor"] = f
    return segs, float(best[2])


# --------------------------------------------------------------------------- main entry points
def analyse(t, p, start_time=None, atl=None, fingerprints=None, floor_map=None,
            phone_offset_hPa=0.0, floor_step_hPa=None, floor_height_m=4.0,
            max_match_hPa=None, atl_hold_s=0.0, weather_at="start"):
    """Timeline + insights for one recording (t in s, p in hPa, any sampling).

    weather_at: "start" corrects every still period with the ATL pressure at
    the start of the recording (the notebook's behaviour; fine for one-minute
    recordings). "segment" uses the ATL pressure at each still period's own
    midpoint, so a long recording is not corrected with a stale value.
    max_match_hPa: a still period further than this from every fingerprint
    gets building=None (the nearest one is still reported as nearest_building).
    None keeps the notebook behaviour: always name the nearest building.
    atl_hold_s: see atl_at."""
    t1, p1 = one_hz(np.asarray(t, float), np.asarray(p, float))
    p1 = p1 - phone_offset_hPa
    segs = floors_relative(segment(t1, p1), floor_step_hPa, floor_height_m)
    corr, have_wx = None, atl is not None and start_time is not None
    at = lambda sec: atl_at(atl, pd.Timestamp(start_time) + pd.Timedelta(seconds=float(sec)), atl_hold_s)
    if have_wx:
        ref = at(t1[0])
        if np.isfinite(ref):
            corr = -(ref - 1000.0)       # same convention as the notebook: p - (ATL - 1000)
    for s in segs:
        if s["type"] != "still":
            continue
        s["building"], s["confidence"] = None, None
        if not have_wx:
            continue
        ref_mid = at((s["start_s"] + s["end_s"]) / 2) if weather_at == "segment" else ref
        if not np.isfinite(ref_mid):
            continue
        corrected = s["mean_hPa"] - (ref_mid - 1000.0)
        s["corrected_hPa"] = round(corrected, 3)
        a, b = at(s["start_s"]), at(s["end_s"])
        if np.isfinite(a) and np.isfinite(b):
            s["weather_change_hPa"] = round(b - a, 3)     # ATL change over this still period
        if fingerprints is not None:
            m = match_building(corrected, fingerprints, max_match_hPa)
            s["building"] = m["nearest"] if m["matched"] else None
            s["confidence"] = m["confidence"] if m["matched"] else None
            s["nearest_building"], s["building_distance_hPa"] = m["nearest"], m["distance_hPa"]
            s["runner_up_building"], s["runner_up_distance_hPa"] = m["runner_up"], m["runner_up_distance_hPa"]
    if floor_map is not None and corr is not None:
        for s in segs:
            if s["type"] == "still": s["mean_hPa"] += corr
        segs, _ = floors_hmm(segs, floor_map)
        for s in segs:
            if s["type"] == "still": s["mean_hPa"] = round(s["mean_hPa"] - corr, 3)
    return {"segments": segs, "insights": insights(segs, t1)}


def analyse_file(path, **kw):
    t, p, start = load_phyphox(path)
    return analyse(t, p, start_time=kw.pop("start_time", start), **kw)


def insights(segs, t):
    moves = [s for s in segs if s["type"] in ("up", "down")]
    still_s = sum(s["end_s"] - s["start_s"] + 1 for s in segs if s["type"] == "still")
    up = sum(s["delta_height_m"] for s in moves if s["type"] == "up")
    down = -sum(s["delta_height_m"] for s in moves if s["type"] == "down")
    lines = []
    for s in segs:
        a, b = f"{max(0.0, s['start_s']):.0f}", f"{s['end_s']:.0f}"
        if s["type"] == "still":
            where = (f" at {s['building']}" if s.get("building") else
                     f" (no building in our database matches; nearest is {s['nearest_building']}, "
                     f"{s['building_distance_hPa']:.2f} hPa away)" if s.get("nearest_building") else "")
            fl = (f", floor {s['floor']}" if "floor" in s else
                  f", {s['floor_relative_to_start']:+d} floor(s) from the start" if s.get("floor_relative_to_start") else "")
            slow = ""
            if s.get("range_hPa", 0) >= 0.1:
                w = s.get("weather_change_hPa")
                slow = (f" (pressure drifted by {s['range_hPa']:.2f} hPa while ATL airport changed by {w:+.2f} hPa: weather)"
                        if w is not None and abs(w) >= 0.5 * s["range_hPa"] else
                        f" (pressure changed slowly by {s['range_hPa']:.2f} hPa: ramp, slow walk or ventilation?)")
            lines.append(f"{a}-{b} s: still{where}{fl}{slow}")
        else:
            lines.append(f"{a}-{b} s: went {s['type']} {abs(s['delta_height_m']):.1f} m "
                         f"(~{s['floors']} floor(s), {s['mode']}, {abs(s['delta_height_m']) / s['duration_s']:.2f} m/s)")
    return {"duration_s": float(t[-1] - t[0]), "time_still_s": float(still_s),
            "floor_changes": len(moves), "climbed_m": round(up, 1), "descended_m": round(down, 1),
            "net_floors": sum(s["floors"] if s["type"] == "up" else -s["floors"] for s in moves),
            "timeline": lines}

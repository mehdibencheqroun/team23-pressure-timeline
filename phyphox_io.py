"""phyphox_io.py - read an uploaded phyphox export and fetch ATL weather.

Kept separate from team23_pipeline.py so the pipeline stays the single place
for the analysis and this file stays the single place for "messy input".

    rec = read_upload("Pressure 2026-10-26.zip", raw_bytes)   # -> Recording
    atl, status = get_atl(rec.start_time, rec.end_time)        # -> DataFrame | None, AtlStatus
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MAX_UPLOAD_MB = 50
MIN_DURATION_S = 10           # shorter than this cannot contain a still period and a movement
PRESSURE_RANGE_HPA = (300.0, 1100.0)   # Everest summit to a strong high at sea level
PREFERRED_NAMES = ("Barometer.csv", "Raw Data.csv", "Pressure.csv")
ATL_CACHE = Path(__file__).parent / "data" / "atl_cache.csv"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
ATL_HOLD_S = 90 * 60          # use the latest hourly report as is for up to 90 min after it


class UploadError(Exception):
    """A problem with the uploaded file that the user can fix. The message is shown as is."""


@dataclass
class Recording:
    t: np.ndarray                       # seconds since the phyphox START
    p: np.ndarray                       # hPa
    start_time: pd.Timestamp | None     # UTC time of t = 0, from meta/time.csv
    source: str                         # which file inside the upload was used
    device: str | None = None
    notes: list[str] = field(default_factory=list)   # things the user should know (not errors)

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0])

    @property
    def end_time(self) -> pd.Timestamp | None:
        return None if self.start_time is None else self.start_time + pd.Timedelta(seconds=float(self.t[-1]))


# --------------------------------------------------------------------------- reading uploads
def _read_table(raw: bytes, name: str) -> pd.DataFrame:
    """Parse a phyphox CSV whatever export option was chosen: comma, semicolon
    or tab separated, decimal point or decimal comma."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("utf-16")
        except UnicodeDecodeError:
            raise UploadError(f"“{name}” is not a text file. In phyphox, choose Export Data → "
                              "CSV (Comma, decimal point).") from None
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise UploadError(f"“{name}” has no data rows. Was the recording stopped straight away?")
    sep = max((",", ";", "\t"), key=lines[0].count)
    if lines[0].count(sep) == 0:
        raise UploadError(f"“{name}” has only one column. A pressure export has a time column and a pressure column.")
    decimal = "," if sep != "," and re.search(r"\d,\d", lines[1]) else "."
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)
    except Exception:
        raise UploadError(f"“{name}” could not be read as a table. In phyphox, choose Export Data → "
                          "CSV (Comma, decimal point).") from None


def _pressure_columns(df: pd.DataFrame):
    """(time column, pressure column) or None if this table is not a pressure recording."""
    cols = [str(c) for c in df.columns]
    p_col = next((c for c in cols if "hpa" in c.lower() or "pressure" in c.lower()), None)
    t_col = next((c for c in cols if "time" in c.lower() or c.strip().lower() in ("t", "t (s)")), None)
    if p_col is None or t_col is None or p_col == t_col:
        return None
    return t_col, p_col


def _start_from_time_csv(raw: bytes, notes: list[str]) -> pd.Timestamp | None:
    try:
        ev = _read_table(raw, "time.csv")
        ev.columns = [str(c).strip().lower() for c in ev.columns]
        starts = ev[ev["event"].astype(str).str.upper() == "START"]
        start = pd.to_datetime(float(starts["system time"].iloc[0]), unit="s", utc=True)
    except Exception:
        notes.append("The export's meta/time.csv could not be read, so the recording's clock time is unknown.")
        return None
    if len(starts) > 1:
        notes.append(f"The recording was paused and resumed {len(starts) - 1} time(s). phyphox does not count "
                     "paused time, so clock times after the first pause are too early.")
    return start


def read_upload(name: str, raw: bytes) -> Recording:
    """Turn an uploaded file (phyphox .zip or a single .csv) into a Recording.
    Raises UploadError with a message for the user when it cannot."""
    if not raw:
        raise UploadError("The file is empty.")
    if len(raw) > MAX_UPLOAD_MB * 1e6:
        raise UploadError(f"The file is larger than {MAX_UPLOAD_MB} MB. A pressure recording is usually well under 1 MB.")
    suffix = Path(name).suffix.lower()
    notes: list[str] = []
    files: dict[str, bytes] = {}
    if suffix == ".zip" or raw[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                for info in z.infolist():
                    base = Path(info.filename).name
                    if info.is_dir() or "__MACOSX" in info.filename or base.startswith("."):
                        continue
                    if base.lower().endswith((".xls", ".xlsx")):
                        raise UploadError("This is a phyphox Excel export. Please export again as "
                                          "CSV (Comma, decimal point).")
                    if base.lower().endswith(".csv") and info.file_size <= MAX_UPLOAD_MB * 1e6:
                        files[base] = z.read(info)
        except zipfile.BadZipFile:
            raise UploadError("This .zip file is damaged and cannot be opened. Try exporting it from phyphox again.") from None
        if not files:
            raise UploadError("There are no CSV files in this .zip. In phyphox, choose Export Data → "
                              "CSV (Comma, decimal point).")
    elif suffix in (".csv", ".txt", ".tsv"):
        files[Path(name).name] = raw
    elif suffix in (".xls", ".xlsx"):
        raise UploadError("This is an Excel file. In phyphox, choose Export Data → CSV (Comma, decimal point).")
    else:
        raise UploadError(f"“{name}” is not a phyphox export. Upload the .zip that phyphox shares, "
                          "or the “Raw Data.csv” inside it.")

    meta = {"time.csv", "device.csv"}
    candidates = [n for n in PREFERRED_NAMES if n in files] + \
                 [n for n in files if n not in PREFERRED_NAMES and n not in meta]
    chosen, seen = None, []
    for n in candidates:
        try:
            df = _read_table(files[n], n)
        except UploadError:
            if len(candidates) == 1:
                raise
            continue
        cols = _pressure_columns(df)
        if cols:
            chosen = (n, df, cols)
            break
        seen.append(f"{n} ({', '.join(str(c) for c in df.columns[:4])})")
    if chosen is None:
        raise UploadError("No pressure data found. The app needs a time column and a pressure column in hPa "
                          "(phyphox’s “Pressure” experiment). Found instead: " + ("; ".join(seen) or "nothing readable") + ".")
    n, df, (t_col, p_col) = chosen

    d = pd.DataFrame({"t": pd.to_numeric(df[t_col], errors="coerce"),
                      "p": pd.to_numeric(df[p_col], errors="coerce")}).dropna()
    if len(d) < len(df):
        notes.append(f"{len(df) - len(d)} row(s) without a number were ignored.")
    d = d.sort_values("t").drop_duplicates("t")
    if len(d) < 10 or d.t.iloc[-1] - d.t.iloc[0] < MIN_DURATION_S:
        dur = 0.0 if d.empty else float(d.t.iloc[-1] - d.t.iloc[0])
        raise UploadError(f"The recording is too short ({len(d)} readings over {dur:.0f} s). "
                          f"Record for at least {MIN_DURATION_S} s; a minute or more works best.")
    med = float(d.p.median())
    lo, hi = PRESSURE_RANGE_HPA
    if not lo <= med <= hi:
        raise UploadError(f"The values in “{p_col}” do not look like air pressure in hPa "
                          f"(median {med:.4g}; expected about 1000). Is this the phyphox “Pressure” experiment?")
    bad = (d.p < lo) | (d.p > hi)
    if bad.any():
        notes.append(f"{int(bad.sum())} reading(s) outside {lo:.0f}–{hi:.0f} hPa were ignored.")
        d = d[~bad]
    gap = float(d.t.diff().max())
    if gap > 5:
        notes.append(f"There is a gap of {gap:.0f} s with no readings (phone locked, or recording paused?). "
                     "The gap is filled with a straight line.")

    start = _start_from_time_csv(files["time.csv"], notes) if "time.csv" in files else None
    device = None
    if "device.csv" in files:
        try:
            dev = _read_table(files["device.csv"], "device.csv")
            dev.columns = [str(c).strip().lower() for c in dev.columns]
            props = dict(zip(dev["property"].astype(str), dev["value"].astype(str)))
            device = " ".join(x for x in (props.get("deviceBrand"), props.get("deviceModel"))
                              if x and x != "nan") or None
        except Exception:
            pass
    return Recording(d.t.to_numpy(float), d.p.to_numpy(float), start, n, device, notes)


# --------------------------------------------------------------------------- ATL weather
@dataclass
class AtlStatus:
    ok: bool
    source: str            # "bundled", "Iowa Environmental Mesonet", "typed in", "none"
    message: str           # one sentence for the user
    reports: int = 0
    latest_report: pd.Timestamp | None = None


def parse_iem_csv(text: str) -> pd.DataFrame:
    """IEM 'onlycomma' ASOS output (station,valid,mslp; times in UTC) -> columns utc, mslp."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines or "valid" not in lines[0] or "mslp" not in lines[0]:
        raise ValueError("unexpected reply: " + (lines[0][:80] if lines else "empty"))
    df = pd.read_csv(io.StringIO("\n".join(lines)), na_values=["M", "null", ""])
    df["utc"] = pd.to_datetime(df["valid"], utc=True, errors="coerce")
    df["mslp"] = pd.to_numeric(df["mslp"], errors="coerce")
    df = df.dropna(subset=["utc", "mslp"]).sort_values("utc").drop_duplicates("utc")
    return df[["utc", "mslp"]].reset_index(drop=True)


def fetch_iem(start: pd.Timestamp, end: pd.Timestamp, timeout=(5, 20)) -> pd.DataFrame:
    """Hourly ATL mean sea-level pressure from the IEM ASOS archive, start..end (UTC)."""
    import requests
    params = [("station", "ATL"), ("data", "mslp"),
              ("sts", start.strftime("%Y-%m-%dT%H:%M:%SZ")), ("ets", end.strftime("%Y-%m-%dT%H:%M:%SZ")),
              ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "no"), ("elev", "no"),
              ("missing", "M"), ("trace", "T"), ("direct", "no"),
              ("report_type", "3"), ("report_type", "4")]      # routine hourly reports and specials
    r = requests.get(IEM_URL, params=params, timeout=timeout,
                     headers={"User-Agent": "team23-pressure-timeline (GT CS4605/7470 class project)"})
    r.raise_for_status()
    return parse_iem_csv(r.text)


def covers(atl: pd.DataFrame | None, start: pd.Timestamp, end: pd.Timestamp, hold_s: float = ATL_HOLD_S) -> bool:
    """True if team23_pipeline.atl_at would return a value at both start and end."""
    from team23_pipeline import atl_at
    if atl is None or atl.empty:
        return False
    return bool(np.isfinite(atl_at(atl, start, hold_s)) and np.isfinite(atl_at(atl, end, hold_s)))


def load_bundled_atl() -> pd.DataFrame | None:
    try:
        return parse_iem_csv(ATL_CACHE.read_text())
    except Exception:
        return None


def _local(ts: pd.Timestamp) -> str:
    return ts.tz_convert("America/New_York").strftime("%-d %b %H:%M")


def get_atl(start: pd.Timestamp | None, end: pd.Timestamp | None, manual_mslp: float | None = None,
            fetch=fetch_iem):
    """ATL pressure covering start..end. Order: a typed-in value, the series
    bundled with the app (21-27 Oct 2026, from the notebook), then the IEM
    archive. Never raises: returns (None, status) when there is no weather."""
    if start is None:
        return None, AtlStatus(False, "none", "The recording has no clock time, so the weather correction "
                                              "and building match are skipped.")
    if manual_mslp:
        atl = pd.DataFrame({"utc": [start - pd.Timedelta(hours=1), end + pd.Timedelta(hours=1)],
                            "mslp": [manual_mslp, manual_mslp]})
        return atl, AtlStatus(True, "typed in", f"Using the ATL sea-level pressure you typed in ({manual_mslp:.1f} hPa).", 1)
    bundled = load_bundled_atl()
    if covers(bundled, start, end, hold_s=0):
        return bundled, AtlStatus(True, "bundled", "Weather correction: ATL airport reports bundled with the app "
                                                   "(21–27 Oct 2026).", len(bundled), bundled.utc.iloc[-1])
    try:
        atl = fetch(start - pd.Timedelta(hours=3), end + pd.Timedelta(hours=3))
    except Exception as e:  # network down, timeout, IEM busy (503), unexpected reply
        return None, AtlStatus(False, "none", "Could not get ATL airport pressure from the Iowa Environmental "
                               f"Mesonet ({type(e).__name__}), so the building match is skipped. The timeline "
                               "below does not need it.")
    if not covers(atl, start, end):
        latest = atl.utc.iloc[-1] if len(atl) else None
        why = (f"the latest report is from {_local(latest)}" if latest is not None and latest < start
               else "there are no reports around the recording time")
        return None, AtlStatus(False, "none", f"The Iowa Environmental Mesonet has no usable ATL pressure for this "
                               f"recording ({why}), so the building match is skipped.", len(atl), latest)
    latest = atl.utc.iloc[-1]
    msg = f"Weather correction: {len(atl)} ATL airport reports from the Iowa Environmental Mesonet."
    if latest < end:
        age = (end - latest).total_seconds() / 60
        msg += (f" The latest report ({_local(latest)}) is {age:.0f} min older than the end of the recording, "
                "so the building match is less certain than usual.")
    return atl, AtlStatus(True, "Iowa Environmental Mesonet", msg, len(atl), latest)

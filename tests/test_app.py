"""Tests for the upload app. Run from the app folder:  python -m pytest -q

They use the sample recordings in samples/ (Brian's real recordings) and never
touch the network: the weather fetch is replaced by a stub.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import app_core as core          # noqa: E402
import phyphox_io as pio         # noqa: E402
import team23_pipeline as tp     # noqa: E402

FP = pd.read_csv(APP / "building_fingerprints.csv", index_col=0)


def offline(start, end):
    raise ConnectionError("no network in tests")


def run(name, raw=None, **kw):
    raw = (APP / "samples" / name).read_bytes() if raw is None else raw
    rec = pio.read_upload(name, raw)
    return core.analyse_recording(rec, FP, fetch=kw.pop("fetch", offline), **kw)


def moves(a):
    return [s for s in a.segments if s["type"] != "still"]


def csv_bytes(t, p, header='"Time (s)","Pressure (hPa)"', sep=",", dec="."):
    rows = [header.replace(",", sep)] + [f"{a:.6f}{sep}{b:.6f}".replace(".", dec) for a, b in zip(t, p)]
    return "\n".join(rows).encode()


def synthetic(n=120, climb=(40, 70), dp=-0.9):
    """Flat, a steady climb, flat again, with sensor-like noise."""
    rng = np.random.default_rng(0)
    t = np.arange(n) * 1.06
    p = 990 + np.interp(np.arange(n), [0, climb[0], climb[1], n], [0, 0, dp, dp]) + rng.normal(0, 0.003, n)
    return t, p


# ---------------------------------------------------------------- real recordings
def test_level_walk_shows_no_movement():
    a = run("level_walk_scheller_tower_27oct.zip")
    assert moves(a) == [] and a.insights["floor_changes"] == 0
    assert "No floor change" in core.headline(a)


def test_stair_trip_up_is_one_upward_movement():
    a = run("stairs_up_scheller_biz_27oct.zip")
    assert [s["type"] for s in moves(a)] == ["up"]
    assert moves(a)[0]["mode"] == "stairs" and 8 < a.insights["climbed_m"] < 11


def test_stair_trip_down():
    a = run("stairs_down_van_leer_27oct.zip")
    assert [s["type"] for s in moves(a)] == ["down"] and a.insights["climbed_m"] == 0


def test_building_match_uses_bundled_weather_without_network():
    a = run("standing_barnes_noble_27oct.zip")
    still = a.segments[0]
    assert a.atl.ok and a.atl.source == "bundled"
    assert still["building"] == "Barnes & Noble" and core.building_label(still)[0] == "match"


def test_glc_and_parking_deck_are_reported_as_a_tie():
    a = run("standing_glc_27oct.zip")
    kind, label = core.building_label(a.segments[0])
    assert kind == "tie" and "GLC" in label and "Parking Deck W23" in label


def test_weather_failure_still_gives_a_timeline():
    a = run("stairs_up_two_flights_scheller_biz_28oct.zip")       # 28 Oct is outside the bundled series
    assert not a.atl.ok and "skipped" in a.atl.message
    assert len(moves(a)) >= 1 and all(s["building"] is None for s in a.segments if s["type"] == "still")


def test_fetched_weather_is_used_and_stale_report_is_flagged():
    rec = pio.read_upload("x.zip", (APP / "samples" / "stairs_up_two_flights_scheller_biz_28oct.zip").read_bytes())
    def fake(start, end):      # hourly reports that stop 30 min before the recording
        utc = pd.date_range(rec.start_time.floor("h") - pd.Timedelta(hours=3, minutes=8), periods=4, freq="h")
        return pd.DataFrame({"utc": utc, "mslp": [1020.0, 1020.2, 1020.4, 1020.6]})
    a = core.analyse_recording(rec, FP, fetch=fake)
    assert a.atl.ok and "older than the end of the recording" in a.atl.message
    assert any("nearest_building" in s for s in a.segments if s["type"] == "still")


def test_json_is_valid_and_complete():
    a = run("stairs_up_scheller_biz_27oct.zip")
    doc = json.loads(core.to_json(a, "x.zip"))
    assert {"segments", "insights", "story", "caveats", "weather", "settings", "recording"} <= set(doc)
    assert len(doc["story"]) == len(doc["segments"]) and doc["recording"]["start_time_utc"].startswith("2026-10-27")


def test_figure_builds_in_both_views_and_themes():
    a = run("stairs_up_scheller_biz_27oct.zip")
    for y in ("pressure", "height"):
        for dark in (False, True):
            assert len(core.make_figure(a, y, dark).data) == 2      # still + going up


# ---------------------------------------------------------------- file formats
def test_plain_csv_without_clock_time():
    t, p = synthetic()
    a = run("Raw Data.csv", csv_bytes(t, p))
    assert a.start_time is None and not a.atl.ok and [s["type"] for s in moves(a)] == ["up"]


def test_manual_start_time_enables_weather():
    t, p = synthetic()
    a = run("Raw Data.csv", csv_bytes(t, p), manual_start=pd.Timestamp("2026-10-27 18:00", tz="UTC"))
    assert a.atl.ok and a.segments[0].get("nearest_building")


@pytest.mark.parametrize("sep,dec", [(";", "."), (";", ","), ("\t", "."), ("\t", ",")])
def test_other_phyphox_csv_dialects(sep, dec):
    t, p = synthetic()
    a = run("Raw Data.csv", csv_bytes(t, p, sep=sep, dec=dec))
    assert [s["type"] for s in moves(a)] == ["up"] and abs(moves(a)[0]["delta_hPa"] + 0.9) < 0.05


def test_zip_with_extra_sensor_files_picks_the_pressure_one():
    t, p = synthetic()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Accelerometer.csv", '"Time (s)","Acceleration x (m/s^2)"\n0,0.1\n1,0.2\n')
        z.writestr("Pressure.csv", csv_bytes(t, p).decode())
        z.writestr("meta/device.csv", '"property","value"\n"deviceModel","iPhone15,4"\n"deviceBrand","Apple"\n')
    rec = pio.read_upload("custom.zip", buf.getvalue())
    assert rec.source == "Pressure.csv" and rec.device == "Apple iPhone15,4"


# ---------------------------------------------------------------- bad uploads
def bad(name, raw):
    with pytest.raises(pio.UploadError) as e:
        pio.read_upload(name, raw)
    return str(e.value)


def test_bad_uploads_give_readable_messages():
    t, p = synthetic()
    assert "empty" in bad("a.zip", b"")
    assert "damaged" in bad("a.zip", b"PK\x03\x04 this is not really a zip")
    assert "not a phyphox export" in bad("photo.png", b"\x89PNG\r\n" + b"0" * 50)
    assert "Excel" in bad("data.xls", b"\xd0\xcf\x11\xe0" + b"0" * 50)
    assert "too short" in bad("a.csv", csv_bytes(t[:5], p[:5]))
    assert "No pressure data" in bad("a.csv", csv_bytes(t, p, header='"Time (s)","Acceleration x (m/s^2)"'))
    assert "do not look like air pressure" in bad("a.csv", csv_bytes(t, p / 10))          # kPa
    assert "not a text file" in bad("a.csv", bytes(range(256)) * 4)
    assert "only one column" in bad("a.csv", b"hello\nworld\nfoo\n")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("readme.txt", "nothing here")
    assert "no CSV files" in bad("a.zip", buf.getvalue())


def test_rows_without_numbers_and_gaps_are_reported_not_fatal():
    t, p = synthetic()
    t2 = np.r_[t[:60], t[60:] + 30]                       # a 30-s hole
    text = csv_bytes(t2, p).decode() + "\noops,not a number\n"
    rec = pio.read_upload("a.csv", text.encode())
    assert any("gap" in n for n in rec.notes) and any("ignored" in n for n in rec.notes)


def test_paused_recording_is_flagged():
    t, p = synthetic()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Raw Data.csv", csv_bytes(t, p).decode())
        z.writestr("meta/time.csv", '"event","experiment time","system time","system time text"\n'
                   '"START",0,1.7930E9,"x"\n"PAUSE",50,1.79300005E9,"x"\n"START",50,1.7930002E9,"x"\n"PAUSE",127,1.7930003E9,"x"\n')
    rec = pio.read_upload("a.zip", buf.getvalue())
    assert rec.start_time is not None and any("paused" in n for n in rec.notes)


# ---------------------------------------------------------------- weather parsing
def test_iem_csv_parser_on_the_bundled_series():
    atl = pio.parse_iem_csv((APP / "data" / "atl_cache.csv").read_text())
    assert list(atl.columns) == ["utc", "mslp"] and atl.utc.is_monotonic_increasing and atl.mslp.between(950, 1060).all()
    with pytest.raises(ValueError):
        pio.parse_iem_csv("<html>503 Service Unavailable</html>")
    assert len(pio.parse_iem_csv("#DEBUG\nstation,valid,mslp\nATL,2026-10-28 16:52,M\nATL,2026-10-28 17:52,1021.30\n")) == 1


def test_atl_hold_only_applies_when_asked():
    atl = pd.DataFrame({"utc": pd.to_datetime(["2026-10-28 16:52", "2026-10-28 17:52"], utc=True), "mslp": [1021.0, 1021.4]})
    late = pd.Timestamp("2026-10-28 18:20", tz="UTC")
    assert np.isnan(tp.atl_at(atl, late)) and tp.atl_at(atl, late, hold_s=5400) == 1021.4
    assert np.isnan(tp.atl_at(atl, late + pd.Timedelta(hours=2), hold_s=5400))


# ---------------------------------------------------------------- the page itself
def test_page_renders_a_sample_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "app.py"), default_timeout=60).run()
    assert not at.exception and "Waiting for a recording" in at.info[0].value
    at.selectbox[0].select("Stairs up · Scheller Biz · 27 Oct").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "went up once (9.5 m, about 2 floors)" in text
    assert [m.value for m in at.metric][:2] == ["1:59", "0:43"]


def test_travel_mode_rule_on_labelled_rates():
    # boundaries from the Nov 2026 labelled trips (see analysis/): 0.05 and 0.066 hPa/s
    assert tp.travel_mode(0.019) == "stairs" and tp.travel_mode(0.049) == "stairs"
    assert tp.travel_mode(0.055) == "unsure" and tp.travel_mode(0.065) == "unsure"
    assert tp.travel_mode(0.066) == "elevator" and tp.travel_mode(0.13) == "elevator"

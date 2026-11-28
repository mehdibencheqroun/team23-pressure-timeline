# Pressure timeline (Team 23 upload app)

Upload a phyphox pressure recording and get back what the phone did: still
periods, trips up and down (metres, approximate floors, stairs or elevator), and
which of our five reference buildings the pressure matches.

CS 4605/7470 Mobile and Ubiquitous Computing, Fall 2026. Mehdi Bencheqroun and
Nho Bao (Brian) Dinh.

## Run it on your laptop

```bash
cd team23_app
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501. To try it from a phone on the same Wi-Fi, use
the "Network URL" that Streamlit prints.

Run the tests with `pip install pytest && python -m pytest -q`.

## Put it online (Streamlit Community Cloud)

1. Push this folder to a GitHub repository (public, or private with access granted to Streamlit).
2. Go to https://share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Pick the repository and branch, and set the main file path to `app.py`
   (or `team23_app/app.py` if the folder sits inside a larger repository).
4. Deploy. The first build takes a few minutes; later pushes redeploy by themselves.

No secrets or API keys are needed. The app only makes one outside request: ATL
airport pressure from the Iowa Environmental Mesonet.

## What is in the folder

| File | What it does |
|---|---|
| `app.py` | The page: upload, results, downloads |
| `app_core.py` | Runs the pipeline and builds the wording, tables, figure and JSON |
| `phyphox_io.py` | Reads uploads (zip or CSV, any phyphox CSV dialect) and fetches ATL weather |
| `team23_pipeline.py` | The analysis, shared with the notebook |
| `building_fingerprints.csv` | ATL-corrected pressure of our five reference spots |
| `data/atl_cache.csv` | ATL sea-level pressure, 21 to 27 Oct 2026 (the notebook's series), so the samples work offline |
| `samples/` | Seven of Brian's recordings, repackaged as phyphox zips |
| `tests/test_app.py` | Tests on the real samples, file formats, bad uploads and weather handling |

## The JSON download

`Result as JSON` holds everything the narrative layer needs:

- `headline`, `story`: the app's own plain wording, one line per segment
- `segments`: the pipeline output. Still periods carry `mean_hPa`, `range_hPa`,
  `floor_relative_to_start`, and when weather is available `corrected_hPa`,
  `building` (None when nothing is within 0.5 hPa), `confidence`,
  `nearest_building`, `building_distance_hPa`, `runner_up_building`,
  `runner_up_distance_hPa`, `weather_change_hPa`. Movements carry `delta_hPa`,
  `delta_height_m`, `duration_s`, `rate_hPa_s`, `mode`, `floors`. Every segment
  also has `when` (m:ss range), `start_clock`/`end_clock` (Atlanta time) and `text`.
- `insights`: totals from the pipeline
- `weather`, `settings`, `recording`: what was used to produce the result
- `caveats`: the limits listed on the page

## Samples

The pressure file in each sample zip is Brian's original `Barometer.csv`. phyphox
normally adds `meta/time.csv`; the notebook data did not include it, so it was
rebuilt from the timestamps in the notebook's metadata tables.

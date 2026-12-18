# API

The API serves the predictions of the saved models. The dashboard uses nothing else.

| | |
|---|---|
| Start | `python app/run_app.py` (API and dashboard), or `python -m uvicorn app.api:app --port 8000` (API only) |
| Address | `http://127.0.0.1:8000` |
| Interactive documentation | `http://127.0.0.1:8000/docs` |

It only reads data and has no login. Keep it on the local machine or behind a protected network.

## Endpoints

| Endpoint | Answer |
|---|---|
| `GET /health` | Service state, available models, last week |
| `GET /models` | Models with their test scores |
| `GET /weeks` | Weeks with a prediction (January 2024 to the last image) |
| `GET /predictions` | Risk, level and explanation for all parcels |
| `GET /parcels` | The same as a GeoJSON map |
| `GET /parcels/{id}` | One parcel |
| `GET /parcels/{id}/history` | NDVI, NDMI and rain of one parcel, and its risk since 2024 |
| `GET /seasons` | Rain and share of weeks in stress per season |
| `GET /alerts` | Weekly levels and the alerts left after the frequency limit |
| `GET /rules` | Thresholds and frequency limits |
| `GET /reliability` | How often stress really followed each level in 2024-2025 |

Common parameters:

- `week` (for example `2024-06-15`): the last image week on or before this day. Default: the newest week.
- `model`: `cnn` (default), `gru`, `logreg`, `rf` or `hgb`.
- `weeks_back`: length of the period, for `/history` and `/alerts`.

Errors: 404 for an unknown parcel or a week before 2024, 422 for a wrong parameter, 503 for a model that
cannot run on this machine (GRU and CNN need PyTorch).

## Example

```bash
curl "http://127.0.0.1:8000/parcels/17?week=2025-11-27"
```

```json
{
  "parcel_id": 17,
  "crop": "orchard",
  "area_ha": 7.016,
  "week": "2025-11-27",
  "model": "cnn",
  "risk": 0.752,
  "stressed_now": false,
  "level": "red",
  "level_text": "High risk",
  "headline": "Stress is likely within 3 weeks",
  "explanation": "In about 8 in 10 similar cases, stress appeared within the next 3 weeks.",
  "confidence": "high",
  "confidence_text": "4 of 5 models give this level. The models agree.",
  "model_risks": {
    "cnn": 0.752,
    "gru": 0.714,
    "logreg": 0.686,
    "rf": 0.64,
    "hgb": 0.562
  },
  "outcome": null
}
```

## How a risk becomes an alert

1. **Score.** The CNN and GRU scores are the mean of the 3 saved seeds.
2. **Calibration.** The models are trained with class weights, so their raw scores are too high. A logistic
   curve fitted on 2023 turns them into a risk that can be read as a frequency.
3. **Level.** Green below 30%, orange from 30%, red from 60% (`app/alerts.py`).
4. **Confidence.** Share of the models that give the same level: high from 80%, medium from 60%, else low.
5. **Frequency limit.** An alert is raised only when the level gets worse, or as a reminder after 8 weeks at
   the same level. Three green weeks in a row close the episode.

Check on 2024-2025 with the CNN, parcels not in stress yet:

| Level | Weekly cases | Stress followed within 3 weeks |
|---|---|---|
| green | 580 | 10% |
| orange | 109 | 40% |
| red | 78 | 69% |

All 24 parcels were also in the training years. On parcels the models never saw, the scores are lower
(`reports/validation_report.md`).

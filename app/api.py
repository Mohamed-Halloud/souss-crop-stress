"""REST API of the early warning system (FastAPI).

Start it from the repository root: python -m uvicorn app.api:app --port 8000
Interactive documentation: http://127.0.0.1:8000/docs
"""
import sys
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alerts  # noqa: E402
from service import HORIZON_WEEKS, MODEL_NAMES, ROOT, get_service  # noqa: E402

Level = Literal["green", "orange", "red"]
ModelName = Literal["cnn", "gru", "logreg", "rf", "hgb"]


class Health(BaseModel):
    status: str
    parcels: int
    models: list[str]
    last_week: date


class ModelInfo(BaseModel):
    id: str
    name: str
    default: bool
    pr_auc: float | None = Field(description="PR-AUC on parcels not yet in stress, test seasons 2024-2025")
    roc_auc: float | None


class Weeks(BaseModel):
    first: date
    last: date
    weeks: list[date]


class ParcelStatus(BaseModel):
    parcel_id: int
    crop: str
    area_ha: float
    week: date
    model: str
    risk: float = Field(description="Calibrated chance of stress within the next 3 weeks, 0 to 1")
    stressed_now: bool = Field(description="NDMI is already more than 1 sigma below normal")
    level: Level
    level_text: str
    headline: str
    explanation: str
    confidence: Literal["high", "medium", "low", "unknown"]
    confidence_text: str
    model_risks: dict[str, float]
    outcome: bool | None = Field(description="Did stress occur in the 3 weeks after? null if not known yet")


class SeriesPoint(BaseModel):
    date: date
    ndvi: float | None
    ndvi_normal: float | None
    ndmi: float | None
    ndmi_normal: float | None
    ndmi_stress_line: float | None
    rain_mm: float | None


class RiskPoint(BaseModel):
    date: date
    risk: float
    level: Level


class ParcelHistory(BaseModel):
    parcel_id: int
    series: list[SeriesPoint]
    risk: list[RiskPoint]


class AlertEntry(BaseModel):
    parcel_id: int
    date: date
    risk: float
    level: Level
    sent: bool
    reason: Literal["new", "worse", "reminder", ""]


class AlertLog(BaseModel):
    week: date
    weekly_warnings: int = Field(description="Parcel-weeks at orange or red in the period")
    alerts_sent: int = Field(description="Alerts left after the frequency limit")
    entries: list[AlertEntry]


class LevelCheck(BaseModel):
    level: Level
    cases: int
    stress_followed: float = Field(description="Share of these cases where stress really occurred within 3 weeks")


class Season(BaseModel):
    season: str = Field(description="September to August, for example 2020/21")
    rain_mm: int
    stress_share: float = Field(description="Share of parcel-weeks in stress")


@asynccontextmanager
async def lifespan(_):
    get_service()        # load data and models once, before the first request
    yield


app = FastAPI(
    title="Souss crop stress API", version="1.0.0", lifespan=lifespan,
    description="Early warning of water stress for 24 orchards of the Souss region. Each answer is the "
                f"risk that a parcel is in stress within the next {HORIZON_WEEKS} weeks.",
)


def pick_model(model: ModelName | None = Query(None, description="Default: the 1D CNN")):
    service = get_service()
    name = model or service.default_model
    if name not in service.predictions:
        raise HTTPException(503, f"Model '{name}' is not available on this machine. "
                                 f"Available: {', '.join(service.predictions)}")
    return name


def pick_week(week: date | None = Query(None, description="Any day; the last image week on or before it is used")):
    try:
        return get_service().snap_week(week)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error


def check_parcel(parcel_id: int):
    if parcel_id not in get_service().info:
        raise HTTPException(404, f"Parcel {parcel_id} does not exist")
    return parcel_id


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.get("/health", tags=["system"])
def health() -> Health:
    s = get_service()
    return Health(status="ok", parcels=len(s.info), models=list(s.predictions), last_week=s.weeks[-1].date())


@app.get("/models", tags=["system"])
def models() -> list[ModelInfo]:
    """Models that can be used, with their scores on the test seasons."""
    s = get_service()
    path = ROOT / "reports/model_comparison.csv"
    scores = pd.read_csv(path).assign(id=lambda d: d["model"].str.lower()).set_index("id") if path.exists() else None
    out = []
    for name in s.predictions:
        known = scores is not None and name in scores.index
        out.append(ModelInfo(id=name, name=MODEL_NAMES[name], default=name == s.default_model,
                             pr_auc=scores.loc[name, "PR_AUC"] if known else None,
                             roc_auc=scores.loc[name, "ROC_AUC"] if known else None))
    return out


@app.get("/reliability", tags=["system"])
def reliability(model=Depends(pick_model)) -> list[LevelCheck]:
    """How often stress really followed each alert level in 2024-2025 (parcels not in stress yet)."""
    return get_service().level_check(model)


@app.get("/seasons", tags=["parcels"])
def seasons() -> list[Season]:
    """Rain (ERA5-Land) and share of weeks in stress, for each full season since 2017."""
    return get_service().seasons()


@app.get("/weeks", tags=["system"])
def weeks() -> Weeks:
    """Weeks with a prediction. Only seasons the models were not trained on (from 2024)."""
    days = [w.date() for w in get_service().weeks]
    return Weeks(first=days[0], last=days[-1], weeks=days)


@app.get("/predictions", tags=["predictions"])
def predictions(week=Depends(pick_week), model=Depends(pick_model)) -> list[ParcelStatus]:
    """Risk, alert level and explanation for every parcel in one week."""
    return get_service().all_status(week, model)


@app.get("/parcels", tags=["parcels"])
def parcels(week=Depends(pick_week), model=Depends(pick_model)) -> dict:
    """GeoJSON map (WGS 84) of the parcels, with their risk and level as properties."""
    s = get_service()
    status = {p["parcel_id"]: p for p in s.all_status(week, model)}
    features = []
    for f in s.geojson["features"]:
        p = status[int(f["properties"]["parcel_id"])]
        keep = ("parcel_id", "crop", "area_ha", "risk", "level", "level_text", "headline", "stressed_now")
        features.append({"type": "Feature", "geometry": f["geometry"], "properties": {k: p[k] for k in keep}})
    return {"type": "FeatureCollection", "week": week.date(), "model": model, "features": features}


@app.get("/parcels/{parcel_id}", tags=["parcels"])
def parcel(parcel_id=Depends(check_parcel), week=Depends(pick_week), model=Depends(pick_model)) -> ParcelStatus:
    """Risk, alert level and explanation for one parcel."""
    return get_service().parcel_status(parcel_id, week, model)


@app.get("/parcels/{parcel_id}/history", tags=["parcels"])
def history(parcel_id=Depends(check_parcel), week=Depends(pick_week), model=Depends(pick_model),
            weeks_back: int = Query(104, ge=4, le=450)) -> ParcelHistory:
    """NDVI, NDMI and rain of one parcel up to the chosen week, and its risk since 2024."""
    s = get_service()
    return ParcelHistory(parcel_id=parcel_id, series=s.series(parcel_id, week, weeks_back),
                         risk=s.risk_history(parcel_id, week, model))


@app.get("/alerts", tags=["alerts"])
def alert_log(week=Depends(pick_week), model=Depends(pick_model),
              weeks_back: int = Query(26, ge=1, le=104)) -> AlertLog:
    """Weekly levels of all parcels, and the alerts left after the frequency limit (`sent`).

    To avoid alert fatigue, an alert is raised only when the level gets worse, or as a reminder after
    8 weeks at the same level.
    """
    d = get_service().alert_log(week, model, weeks_back)
    entries = [AlertEntry(parcel_id=r.parcel_id, date=r.date.date(), risk=round(r.risk, 3), level=r.level,
                          sent=r.sent, reason=r.reason) for r in d.itertuples()]
    return AlertLog(week=week.date(), weekly_warnings=int((d["level"] != "green").sum()),
                    alerts_sent=int(d["sent"].sum()), entries=entries)


@app.get("/rules", tags=["alerts"])
def rules() -> dict:
    """Thresholds and frequency limits behind the alert levels."""
    return {"orange_from": alerts.ORANGE_FROM, "red_from": alerts.RED_FROM,
            "reminder_weeks": alerts.REMINDER_WEEKS, "calm_weeks": alerts.CALM_WEEKS,
            "horizon_weeks": HORIZON_WEEKS}

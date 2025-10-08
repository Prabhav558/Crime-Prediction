
import os
import math
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, conlist
from typing import List, Optional
from datetime import datetime
import uvicorn
from fastapi import Security, HTTPException
from fastapi.security.api_key import APIKeyHeader

MODEL_PATH = os.getenv("MODEL_PATH", "models/lightgbm_crime_prediction_model.joblib")
API_KEY = os.getenv("API_KEY", "super-secret-key")
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*")

app = FastAPI(title="Crime Prediction API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class CrimeEventFeatures(BaseModel):
    latitude: float
    longitude: float
    district: Optional[str] = None
    crime_type: Optional[str] = None
    date: Optional[str] = None
    hour: Optional[int] = Field(None, ge=0, le=23)
    day_of_week: Optional[int] = Field(None, ge=0, le=6)
    weather: Optional[str] = None
    season: Optional[str] = None

class BatchCrimeEventFeatures(BaseModel):
    items: conlist(CrimeEventFeatures, min_length=1)


class TimeCurveRequest(BaseModel):
    latitude: float
    longitude: float
    district: Optional[str] = None
    date: Optional[str] = None
    day_of_week: Optional[int] = None
    weather: Optional[str] = None
    season: Optional[str] = None

def require_api_key(api_key: str = Security(api_key_header)):
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return True

def _cyclical_enc(x, max_x):
    return np.sin(2 * np.pi * x / max_x), np.cos(2 * np.pi * x / max_x)

def _geofeatures(lat, lon):
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    return {"lat": lat, "lon": lon, "lat_rad": lat_rad, "lon_rad": lon_rad, "lat_lon_product": lat * lon}

def _temporal_from_date(date_str, hour, dow):
    if date_str:
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
            dow = dt.weekday() if dow is None else dow
            if hour is None:
                hour = 12
            season = ("Winter" if dt.month in [12,1,2] else "Spring" if dt.month in [3,4,5] else "Summer" if dt.month in [6,7,8] else "Fall")
            return hour, dow, season
        except Exception:
            pass
    if hour is None:
        hour = 12
    if dow is None:
        dow = 2
    return hour, dow, None

def _prep_dataframe(payload: List[CrimeEventFeatures]) -> pd.DataFrame:
    rows = []
    for p in payload:
        hour, dow, inferred_season = _temporal_from_date(p.date, p.hour, p.day_of_week)
        season = p.season or inferred_season or "Summer"
        weather = p.weather or "Sunny"
        hsin, hcos = _cyclical_enc(hour, 24)
        dsin, dcos = _cyclical_enc(dow, 7)
        geo = _geofeatures(p.latitude, p.longitude)
        row = {
            "latitude": p.latitude,
            "longitude": p.longitude,
            "district": (p.district or "District-Unknown"),
            "crime_type": (p.crime_type or "Theft"),
            "hour": hour,
            "day_of_week": dow,
            "season": season,
            "weather": weather,
            "hour_sin": hsin,
            "hour_cos": hcos,
            "dow_sin": dsin,
            "dow_cos": dcos,
            **geo
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    for col in ["district", "crime_type", "season", "weather"]:
        df[col] = df[col].astype("category")
    return df

class ModelBundle:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = None
        self.feature_names = None
        self._load()

    def _load(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        bundle = joblib.load(self.model_path)
        if isinstance(bundle, dict):
            self.model = bundle["model"]
            self.feature_names = bundle.get("feature_names")
        else:
            self.model = bundle

    def predict_proba(self, X: pd.DataFrame):
        if self.feature_names is not None:
            X = X.reindex(columns=self.feature_names, fill_value=0)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:,1]
        preds = self.model.predict(X)
        preds = (preds - preds.min()) / (preds.max() - preds.min() + 1e-9)
        return preds

model_bundle = None
try:
    model_bundle = ModelBundle(MODEL_PATH)
except Exception:
    model_bundle = None

@app.get("/health")
def health():
    exists = os.path.exists(MODEL_PATH)
    return {"status": "ok", "model_loaded": bool(model_bundle), "model_path": MODEL_PATH, "model_exists": exists}

@app.post("/predict-risk", dependencies=[Security(require_api_key)])
def predict_risk(item: CrimeEventFeatures):
    global model_bundle
    if model_bundle is None:
        model_bundle = ModelBundle(MODEL_PATH)
    df = _prep_dataframe([item])
    score = float(model_bundle.predict_proba(df)[0])
    return {"risk_score": score, "inputs": item.dict()}

@app.post("/predict-risk-batch", dependencies=[Depends(require_api_key)])
def predict_risk_batch(batch: BatchCrimeEventFeatures):
    global model_bundle
    if model_bundle is None:
        model_bundle = ModelBundle(MODEL_PATH)
    df = _prep_dataframe(batch.items)
    scores = model_bundle.predict_proba(df).astype(float).tolist()
    return {"risk_scores": scores, "count": len(scores)}

@app.post("/predict-time-curve", dependencies=[Depends(require_api_key)])
def predict_time_curve(req: TimeCurveRequest):
    global model_bundle
    if model_bundle is None:
        model_bundle = ModelBundle(MODEL_PATH)
    base = CrimeEventFeatures(latitude=req.latitude, longitude=req.longitude, district=req.district, date=req.date, day_of_week=req.day_of_week, weather=req.weather, season=req.season)
    hourly_scores = []
    for h in range(24):
        base.hour = h
        df = _prep_dataframe([base])
        score = float(model_bundle.predict_proba(df)[0])
        hourly_scores.append(score)
    peak_hour = int(np.argmax(hourly_scores))
    window = sorted(list(set([max(0, peak_hour-1), peak_hour, min(23, peak_hour+1)])))
    return {"hourly_scores": hourly_scores, "peak_hour": peak_hour, "peak_window": window}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=False)

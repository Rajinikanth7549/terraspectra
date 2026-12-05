from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from app.inference import TerraSpectraEngine

app = FastAPI(
    title="TerraSpectra API",
    description="Hyperspectral Crop Disease Forecasting Engine (3D-CNN + ViT)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = TerraSpectraEngine()
prediction_cache = {}


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model": "TerraSpectraHybridNet (3D-CNN + ViT)",
        "spectral_bands": len(engine.wavelengths),
    }


@app.get("/api/predict/{week}")
def predict_farm_week(
    week: int,
    lat: Optional[float] = Query(default=None),
    lon: Optional[float] = Query(default=None),
):
    if week < 1 or week > 4:
        raise HTTPException(status_code=400, detail="Week must be between 1 and 4.")

    cache_key = (
        week,
        round(lat, 5) if lat is not None else "default",
        round(lon, 5) if lon is not None else "default",
    )
    if cache_key not in prediction_cache:
        prediction_cache[cache_key] = engine.predict_week(
            week=week, center_lat=lat, center_lon=lon
        )
    return prediction_cache[cache_key]


@app.get("/api/spectrum/{week}")
def inspect_pixel_spectrum(
    week: int,
    lat: Optional[float] = Query(default=None),
    lon: Optional[float] = Query(default=None),
    row: Optional[int] = Query(default=None),
    col: Optional[int] = Query(default=None),
    farm_lat: Optional[float] = Query(default=None),
    farm_lon: Optional[float] = Query(default=None),
):
    if week < 1 or week > 4:
        raise HTTPException(status_code=400, detail="Week must be between 1 and 4.")

    cache_key = (
        week,
        round(farm_lat, 5) if farm_lat is not None else "default",
        round(farm_lon, 5) if farm_lon is not None else "default",
    )
    pred_info = prediction_cache.get(cache_key)

    if lat is None and lon is None and row is None and col is None:
        if pred_info and "default_hotspot" in pred_info:
            row = pred_info["default_hotspot"]["row"]
            col = pred_info["default_hotspot"]["col"]
        else:
            row, col = 58, 52

    healthy_r, healthy_c = 10, 10
    if pred_info and "healthy_ref" in pred_info:
        healthy_r = pred_info["healthy_ref"]["row"]
        healthy_c = pred_info["healthy_ref"]["col"]

    target = engine.get_pixel_spectrum(
        week=week,
        lat=lat,
        lon=lon,
        row=row,
        col=col,
        farm_lat=farm_lat,
        farm_lon=farm_lon,
    )
    healthy_ref = engine.get_pixel_spectrum(
        week=week,
        row=healthy_r,
        col=healthy_c,
        farm_lat=farm_lat,
        farm_lon=farm_lon,
    )
    target["healthy_reflectance"] = healthy_ref["reflectance"]
    return target
from fastapi.responses import JSONResponse
from app.prescription import build_spray_prescription


@app.get("/api/prescription/{week}")
def get_spray_prescription(
    week: int,
    min_confidence: float = 0.75,
    lat: float | None = None,
    lon: float | None = None,
):
    if week < 1 or week > 4:
        raise HTTPException(status_code=400, detail="Week must be between 1 and 4.")
    pred = engine.predict_week(week=week, center_lat=lat, center_lon=lon)
    geojson_payload = build_spray_prescription(
        pred, min_confidence=min_confidence, lat=lat, lon=lon
    )
    return JSONResponse(
        content=geojson_payload,
        headers={
            "Content-Disposition": f'attachment; filename="terraspectra_week{week}_prescription.geojson"'
        },
    )

from app.analytics import compute_weekly_progression


@app.get("/api/progression")
def get_weekly_progression():
    return compute_weekly_progression()

from app.spatial_optimizer import InferenceCache

inference_cache = InferenceCache(maxsize=32)
_raw_predict_week = engine.predict_week


def _cached_predict_week(
    week: int,
    center_lat: float | None = None,
    center_lon: float | None = None,
) -> dict:
    key = (
        week,
        round(center_lat, 5) if center_lat is not None else None,
        round(center_lon, 5) if center_lon is not None else None,
    )
    cached = inference_cache.get(key)
    if cached is not None:
        return cached
    result = _raw_predict_week(week=week, center_lat=center_lat, center_lon=center_lon)
    inference_cache.put(key, result)
    return result


engine.predict_week = _cached_predict_week


@app.get("/api/performance")
def get_inference_performance():
    return inference_cache.stats()

from app.spectral_xai import compute_pixel_attribution


@app.get("/api/explain/{row}/{col}")
def explain_pixel_prediction(
    row: int,
    col: int,
    week: int = 3,
    top_k: int = 5,
):
    if week < 1 or week > 4:
        raise HTTPException(status_code=400, detail="Week must be between 1 and 4.")
    if row < 0 or row >= 128 or col < 0 or col >= 128:
        raise HTTPException(status_code=400, detail="Row and col must be within 0..127.")
    if top_k < 1 or top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20.")
    return compute_pixel_attribution(engine, week=week, row=row, col=col, top_k=top_k)

from pydantic import BaseModel
from app.batch_profiler import batch_profiler, run_vectorized_batch_analysis


class BatchPredictRequest(BaseModel):
    weeks: list[int] = [1, 2, 3, 4]
    lat: float | None = None
    lon: float | None = None


@app.post("/api/batch-predict")
def batch_predict_trajectory(payload: BatchPredictRequest):
    if not payload.weeks or any(w < 1 or w > 4 for w in payload.weeks):
        raise HTTPException(status_code=400, detail="Weeks must be a non-empty list with values in 1..4.")
    return run_vectorized_batch_analysis(
        engine=engine,
        weeks=payload.weeks,
        center_lat=payload.lat,
        center_lon=payload.lon,
    )


@app.get("/api/telemetry")
def get_batch_telemetry():
    return batch_profiler.summary()

from app.spectral_indices import compute_spectral_indices


@app.get("/api/indices/{week}")
def get_spectral_indices(week: int):
    if week < 1 or week > 4:
        raise HTTPException(status_code=400, detail="Week must be between 1 and 4.")
    return compute_spectral_indices(week=week)

from app.cascade_optimizer import build_sparse_stress_map


@app.get("/api/sparse-map/{week}")
def get_sparse_stress_map(
    week: int,
    min_confidence: float = 0.60,
    lat: float | None = None,
    lon: float | None = None,
):
    if week < 1 or week > 4:
        raise HTTPException(status_code=400, detail="Week must be between 1 and 4.")
    if min_confidence < 0.0 or min_confidence > 1.0:
        raise HTTPException(status_code=400, detail="min_confidence must be between 0.0 and 1.0.")
    return build_sparse_stress_map(
        engine=engine,
        week=week,
        min_confidence=min_confidence,
        center_lat=lat,
        center_lon=lon,
    )

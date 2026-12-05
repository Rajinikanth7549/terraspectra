import json
import time
from app.spectral_indices import compute_spectral_indices


def _quantize_ring(ring: list[list[float]], decimals: int = 6) -> list[list[float]]:
    return [[round(float(pt[0]), decimals), round(float(pt[1]), decimals)] for pt in ring]


def build_sparse_stress_map(
    engine,
    week: int,
    min_confidence: float = 0.60,
    center_lat: float | None = None,
    center_lon: float | None = None,
) -> dict:
    """Filters healthy background cells and quantizes coordinates to minimize GeoJSON payload."""
    t0 = time.perf_counter()

    full_pred = engine.predict_week(week=week, center_lat=center_lat, center_lon=center_lon)
    screening = compute_spectral_indices(week=week)

    raw_geojson = full_pred["geojson"]
    raw_features = raw_geojson["features"]
    raw_bytes = len(json.dumps(raw_geojson, separators=(",", ":")).encode("utf-8"))

    sparse_features = []
    for feat in raw_features:
        props = feat["properties"]
        cls_id = int(props["class_id"])
        conf = float(props["confidence"])
        if cls_id == 0 or conf < min_confidence:
            continue

        ring = feat["geometry"]["coordinates"][0]
        sparse_features.append({
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [_quantize_ring(ring, decimals=6)],
            },
            "properties": {
                "class_id": cls_id,
                "label": props.get("label", ""),
                "confidence": round(conf, 4),
            },
        })

    sparse_geojson = {
        "type": "FeatureCollection",
        "features": sparse_features,
    }
    sparse_bytes = len(json.dumps(sparse_geojson, separators=(",", ":")).encode("utf-8"))
    payload_reduction_pct = round((1.0 - (sparse_bytes / max(raw_bytes, 1))) * 100.0, 2)

    skip_pct = float(screening["fast_prescreening"]["deep_inference_skip_potential_pct"])
    speedup_x = round(100.0 / max(100.0 - skip_pct, 5.0), 2)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "week": week,
        "elapsed_ms": elapsed_ms,
        "chemical_reduction_pct": full_pred["chemical_reduction_pct"],
        "payload_efficiency": {
            "raw_features": len(raw_features),
            "sparse_features": len(sparse_features),
            "raw_payload_kb": round(raw_bytes / 1024.0, 2),
            "sparse_payload_kb": round(sparse_bytes / 1024.0, 2),
            "payload_reduction_pct": payload_reduction_pct,
        },
        "cascade_efficiency": {
            "stage1_prescreen_ms": screening["elapsed_ms"],
            "deep_patch_skip_pct": skip_pct,
            "estimated_cascade_speedup_x": speedup_x,
        },
        "geojson": sparse_geojson,
    }

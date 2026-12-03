from collections import deque
import threading
import time
import numpy as np

ACRES_PER_PIXEL = 0.0609


class LatencyProfiler:
    """Thread-safe rolling telemetry tracker for batch spatial-spectral inference."""

    def __init__(self, maxlen: int = 64):
        self._history: deque[dict] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, weeks_count: int, pixels_evaluated: int, elapsed_ms: float) -> dict:
        throughput = round(pixels_evaluated / max(elapsed_ms / 1000.0, 1e-6), 1)
        entry = {
            "weeks_processed": weeks_count,
            "pixels_evaluated": pixels_evaluated,
            "elapsed_ms": round(elapsed_ms, 2),
            "throughput_pixels_per_sec": throughput,
        }
        with self._lock:
            self._history.append(entry)
        return entry

    def summary(self) -> dict:
        with self._lock:
            if not self._history:
                return {
                    "total_runs": 0,
                    "avg_latency_ms": 0.0,
                    "p95_latency_ms": 0.0,
                    "peak_throughput_pixels_per_sec": 0.0,
                }
            latencies = [h["elapsed_ms"] for h in self._history]
            throughputs = [h["throughput_pixels_per_sec"] for h in self._history]
            return {
                "total_runs": len(self._history),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                "peak_throughput_pixels_per_sec": round(float(np.max(throughputs)), 1),
            }


batch_profiler = LatencyProfiler(maxlen=64)


def _extract_class_and_coord_grids(features: list[dict]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Reconstructs 2D class/confidence arrays and pixel centroids from GeoJSON features."""
    if not features:
        return np.zeros((128, 128), dtype=np.int32), np.zeros((128, 128), dtype=np.float32), {}

    bounds = []
    for feat in features:
        ring = feat["geometry"]["coordinates"][0]
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        bounds.append((min(lons), max(lons), min(lats), max(lats), feat["properties"]))

    dx = max(b[1] - b[0] for b in bounds)
    dy = max(b[3] - b[2] for b in bounds)
    origin_lon = min(b[0] for b in bounds)
    origin_lat = max(b[3] for b in bounds)

    cls_grid = np.zeros((128, 128), dtype=np.int32)
    conf_grid = np.zeros((128, 128), dtype=np.float32)
    centroids: dict[tuple[int, int], tuple[float, float]] = {}

    for min_lon, max_lon, min_lat, max_lat, props in bounds:
        col = min(127, max(0, int(round((min_lon - origin_lon) / dx)))) if dx > 0 else 0
        row = min(127, max(0, int(round((origin_lat - max_lat) / dy)))) if dy > 0 else 0
        cls_grid[row, col] = int(props["class_id"])
        conf_grid[row, col] = float(props["confidence"])
        centroids[(row, col)] = (
            round((min_lat + max_lat) / 2.0, 6),
            round((min_lon + max_lon) / 2.0, 6),
        )

    return cls_grid, conf_grid, centroids


def run_vectorized_batch_analysis(
    engine,
    weeks: list[int],
    center_lat: float | None = None,
    center_lon: float | None = None,
) -> dict:
    """Evaluates multiple weeks and computes pixel-level stress escalation trajectories."""
    ordered_weeks = sorted(set(weeks))
    t0 = time.perf_counter()

    weekly_summaries = []
    grids_by_week: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    centroids: dict[tuple[int, int], tuple[float, float]] = {}
    total_pixels = 0

    for wk in ordered_weeks:
        pred = engine.predict_week(week=wk, center_lat=center_lat, center_lon=center_lon)
        features = pred["geojson"]["features"]
        total_pixels += len(features)
        cls_grid, conf_grid, wk_centroids = _extract_class_and_coord_grids(features)
        grids_by_week[wk] = (cls_grid, conf_grid)
        if not centroids:
            centroids = wk_centroids

        blight_px = int(np.sum(cls_grid == 1))
        weekly_summaries.append({
            "week": wk,
            "early_blight_pixels": blight_px,
            "early_blight_acres": round(blight_px * ACRES_PER_PIXEL, 2),
            "chemical_reduction_pct": pred["chemical_reduction_pct"],
        })

    start_wk, end_wk = ordered_weeks[0], ordered_weeks[-1]
    start_cls, _ = grids_by_week[start_wk]
    end_cls, end_conf = grids_by_week[end_wk]

    newly_infected_mask = (start_cls == 0) & (end_cls == 1)
    persistent_blight_mask = (start_cls == 1) & (end_cls == 1)
    escalated_stress_mask = (start_cls == 0) & (end_cls > 0)

    newly_infected_px = int(np.sum(newly_infected_mask))
    persistent_blight_px = int(np.sum(persistent_blight_mask))
    escalated_stress_px = int(np.sum(escalated_stress_mask))
    net_blight_delta_ac = round(
        (int(np.sum(end_cls == 1)) - int(np.sum(start_cls == 1))) * ACRES_PER_PIXEL, 2
    )

    hotspot_coords = np.argwhere(newly_infected_mask)
    hotspots = []
    for r, c in hotspot_coords:
        lat_val, lon_val = centroids.get((int(r), int(c)), (0.0, 0.0))
        hotspots.append({
            "row": int(r),
            "col": int(c),
            "lat": lat_val,
            "lon": lon_val,
            "confidence": round(float(end_conf[r, c]), 4),
        })
    hotspots.sort(key=lambda item: item["confidence"], reverse=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    telemetry = batch_profiler.record(
        weeks_count=len(ordered_weeks),
        pixels_evaluated=total_pixels,
        elapsed_ms=elapsed_ms,
    )

    return {
        "weeks_evaluated": ordered_weeks,
        "weekly_summaries": weekly_summaries,
        "temporal_transitions": {
            "baseline_week": start_wk,
            "target_week": end_wk,
            "newly_infected_blight_pixels": newly_infected_px,
            "persistent_blight_pixels": persistent_blight_px,
            "escalated_stress_pixels": escalated_stress_px,
            "net_blight_acreage_delta": net_blight_delta_ac,
            "priority_scouting_hotspots": hotspots[:5],
        },
        "telemetry": telemetry,
    }

import os
import time
import numpy as np
import rasterio

WAVELENGTHS_NM = np.linspace(400.0, 2500.0, 200)
DEFAULT_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def _band_index(target_nm: float) -> int:
    return int(np.argmin(np.abs(WAVELENGTHS_NM - target_nm)))


def _robust_zscore(arr: np.ndarray) -> np.ndarray:
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad if mad > 1e-6 else max(float(np.std(arr)), 1e-6)
    return (arr - med) / scale


def _summarize_index(arr: np.ndarray, wavelength_pair: str) -> dict:
    return {
        "wavelengths_nm": wavelength_pair,
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
    }


def compute_spectral_indices(week: int, data_dir: str = DEFAULT_DATA_DIR) -> dict:
    """Computes vectorized hyperspectral indices and sub-2ms anomaly pre-screening metrics."""
    t0 = time.perf_counter()
    tif_path = os.path.join(data_dir, f"farm_week{week}.tif")
    with rasterio.open(tif_path) as src:
        cube = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)

    b_green = _band_index(550.0)
    b_red = _band_index(670.0)
    b_re710 = _band_index(710.0)
    b_re740 = _band_index(740.0)
    b_nir = _band_index(850.0)
    b_swir = _band_index(1600.0)

    green = cube[:, :, b_green]
    red = cube[:, :, b_red]
    re710 = cube[:, :, b_re710]
    re740 = cube[:, :, b_re740]
    nir = cube[:, :, b_nir]
    swir = cube[:, :, b_swir]

    eps = 1e-6
    ndvi = (nir - red) / (nir + red + eps)
    ndre = (nir - re710) / (nir + re710 + eps)
    ndwi = (nir - swir) / (nir + swir + eps)
    gndvi = (nir - green) / (nir + green + eps)
    red_edge_slope = (re740 - red) / max(float(WAVELENGTHS_NM[b_re740] - WAVELENGTHS_NM[b_red]), eps)

    # Depressed NDRE, NDWI, or GNDVI indicates pre-symptomatic blight, water, or nitrogen stress
    anomaly_score = np.maximum.reduce([
        -_robust_zscore(ndre),
        -_robust_zscore(ndwi),
        -_robust_zscore(gndvi),
    ])
    candidate_mask = anomaly_score > 1.25

    total_pixels = int(cube.shape[0] * cube.shape[1])
    flagged_pixels = int(np.sum(candidate_mask))
    fast_path_pixels = total_pixels - flagged_pixels
    compute_skip_pct = round((fast_path_pixels / total_pixels) * 100.0, 2)

    labels_path = os.path.join(data_dir, f"labels_week{week}.npy")
    recall_pct = None
    if os.path.exists(labels_path):
        labels = np.load(labels_path)
        gt_stress = labels > 0
        if np.any(gt_stress):
            caught = int(np.sum(candidate_mask & gt_stress))
            recall_pct = round((caught / int(np.sum(gt_stress))) * 100.0, 2)
        else:
            recall_pct = 100.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "week": week,
        "elapsed_ms": elapsed_ms,
        "indices": {
            "NDVI": _summarize_index(ndvi, "850nm / 670nm"),
            "NDRE": _summarize_index(ndre, "850nm / 710nm"),
            "NDWI": _summarize_index(ndwi, "850nm / 1600nm"),
            "GNDVI": _summarize_index(gndvi, "850nm / 550nm"),
            "red_edge_slope_mean": round(float(np.mean(red_edge_slope)), 5),
        },
        "fast_prescreening": {
            "total_pixels": total_pixels,
            "flagged_candidate_pixels": flagged_pixels,
            "fast_path_healthy_pixels": fast_path_pixels,
            "deep_inference_skip_potential_pct": compute_skip_pct,
            "stress_capture_recall_pct": recall_pct,
        },
    }

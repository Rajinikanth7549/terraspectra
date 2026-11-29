import os
import numpy as np

ACRES_PER_PIXEL = 0.0609
FUNGICIDE_LITERS_PER_ACRE = 1.2
DEFAULT_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def compute_weekly_progression(data_dir: str = DEFAULT_DATA_DIR) -> dict:
    """Aggregates 4-week crop stress acreage and precision spot-spray fungicide savings."""
    weekly_records = []
    total_pixels = 128 * 128
    total_acres = round(total_pixels * ACRES_PER_PIXEL, 2)

    for week in range(1, 5):
        labels_path = os.path.join(data_dir, f"labels_week{week}.npy")
        labels = np.load(labels_path)

        healthy_ac = round(float(np.sum(labels == 0) * ACRES_PER_PIXEL), 2)
        blight_ac = round(float(np.sum(labels == 1) * ACRES_PER_PIXEL), 2)
        water_ac = round(float(np.sum(labels == 2) * ACRES_PER_PIXEL), 2)
        nutrient_ac = round(float(np.sum(labels == 3) * ACRES_PER_PIXEL), 2)

        blanket_liters = round(total_acres * FUNGICIDE_LITERS_PER_ACRE, 2)
        spot_liters = round(blight_ac * FUNGICIDE_LITERS_PER_ACRE, 2)
        savings_pct = round((1.0 - (blight_ac / total_acres)) * 100.0, 2)

        weekly_records.append({
            "week": week,
            "healthy_acres": healthy_ac,
            "early_blight_acres": blight_ac,
            "water_stress_acres": water_ac,
            "nutrient_deficiency_acres": nutrient_ac,
            "blanket_fungicide_liters": blanket_liters,
            "spot_spray_fungicide_liters": spot_liters,
            "fungicide_reduction_pct": savings_pct,
        })

    w1_blight = weekly_records[0]["early_blight_acres"]
    w4_blight = weekly_records[-1]["early_blight_acres"]
    spread_factor = round(w4_blight / max(w1_blight, 0.01), 2)

    return {
        "total_acres": total_acres,
        "blight_expansion_factor": spread_factor,
        "weeks": weekly_records,
    }

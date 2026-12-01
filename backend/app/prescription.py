from datetime import datetime, timezone
from typing import Optional
from app.spatial_optimizer import cluster_stress_zones

DOSAGE_PER_ACRE_LITERS = {
    1: ("Targeted Fungicide (Azoxystrobin)", "HIGH", 1.2),
    2: ("Variable-Rate Drip Irrigation Boost", "MEDIUM", 4500.0),
    3: ("Foliar Nitrogen (UAN 32%) Spot-Feed", "MEDIUM", 3.5),
}


def build_spray_prescription(
    prediction: dict,
    min_confidence: float = 0.75,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> dict:
    """Clusters high-confidence stress pixels into sprayer-ready GeoJSON management zones."""
    actionable_features, clustering_stats = cluster_stress_zones(
        features=prediction["geojson"]["features"],
        min_confidence=min_confidence,
        dosage_table=DOSAGE_PER_ACRE_LITERS,
    )

    return {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "week": prediction["week"],
            "min_confidence_threshold": min_confidence,
            "actionable_zones": len(actionable_features),
            "chemical_reduction_pct": prediction["chemical_reduction_pct"],
            "spatial_optimization": clustering_stats,
            "coordinates": {"lat": lat, "lon": lon},
        },
        "features": actionable_features,
    }

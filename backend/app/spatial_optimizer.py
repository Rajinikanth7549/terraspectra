from collections import OrderedDict
import threading
import numpy as np
from scipy.ndimage import label

ACRES_PER_PIXEL = 0.0609


class InferenceCache:
    """Thread-safe bounded LRU cache with hit/miss telemetry for spatial inference."""

    def __init__(self, maxsize: int = 32):
        self.maxsize = maxsize
        self._store: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple):
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self.hits += 1
                return self._store[key]
            self.misses += 1
            return None

    def put(self, key: tuple, value: dict) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = value
            if len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            hit_rate = round((self.hits / total) * 100.0, 2) if total else 0.0
            return {
                "cached_entries": len(self._store),
                "maxsize": self.maxsize,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate_pct": hit_rate,
            }


def cluster_stress_zones(
    features: list[dict],
    min_confidence: float,
    dosage_table: dict[int, tuple[str, str, float]],
) -> tuple[list[dict], dict]:
    """Merges adjacent stress pixels into contiguous variable-rate management zones."""
    valid = [
        f for f in features
        if f["properties"]["class_id"] != 0
        and f["properties"]["confidence"] >= min_confidence
    ]
    if not valid:
        return [], {
            "raw_stressed_pixels": 0,
            "clustered_zones": 0,
            "polygon_reduction_pct": 0.0,
        }

    records = []
    for feat in valid:
        ring = feat["geometry"]["coordinates"][0]
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        records.append({
            "feat": feat,
            "min_lon": min(lons),
            "max_lon": max(lons),
            "min_lat": min(lats),
            "max_lat": max(lats),
            "class_id": feat["properties"]["class_id"],
            "confidence": float(feat["properties"]["confidence"]),
        })

    dx = max(r["max_lon"] - r["min_lon"] for r in records)
    dy = max(r["max_lat"] - r["min_lat"] for r in records)
    origin_lon = min(r["min_lon"] for r in records)
    origin_lat = max(r["max_lat"] for r in records)

    cell_map: dict[tuple[int, int], dict] = {}
    max_row, max_col = 0, 0
    for r in records:
        col = int(round((r["min_lon"] - origin_lon) / dx)) if dx > 0 else 0
        row = int(round((origin_lat - r["max_lat"]) / dy)) if dy > 0 else 0
        cell_map[(row, col)] = r
        max_row = max(max_row, row)
        max_col = max(max_col, col)

    grid = np.zeros((max_row + 1, max_col + 1), dtype=np.int32)
    for (row, col), rec in cell_map.items():
        grid[row, col] = rec["class_id"]

    clustered_features = []
    structure = np.ones((3, 3), dtype=np.int32)

    for cls_id in sorted(dosage_table.keys()):
        mask = grid == cls_id
        if not np.any(mask):
            continue
        labeled, num_zones = label(mask, structure=structure)
        treatment, priority, rate_per_acre = dosage_table[cls_id]

        for zone_idx in range(1, num_zones + 1):
            coords = np.argwhere(labeled == zone_idx)
            zone_recs = [
                cell_map[(int(r), int(c))]
                for r, c in coords
                if (int(r), int(c)) in cell_map
            ]
            z_min_lon = min(x["min_lon"] for x in zone_recs)
            z_max_lon = max(x["max_lon"] for x in zone_recs)
            z_min_lat = min(x["min_lat"] for x in zone_recs)
            z_max_lat = max(x["max_lat"] for x in zone_recs)

            pixel_count = len(zone_recs)
            area_acres = round(pixel_count * ACRES_PER_PIXEL, 4)
            mean_conf = round(sum(x["confidence"] for x in zone_recs) / pixel_count, 4)
            est_volume = round(area_acres * rate_per_acre, 3)

            props = {
                **zone_recs[0]["feat"]["properties"],
                "zone_id": f"Z{cls_id}-{zone_idx}",
                "confidence": mean_conf,
                "priority": priority,
                "treatment_agent": treatment,
                "pixel_count": pixel_count,
                "area_acres": area_acres,
                "recommended_volume_liters": est_volume,
            }

            clustered_features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [z_min_lon, z_min_lat],
                        [z_max_lon, z_min_lat],
                        [z_max_lon, z_max_lat],
                        [z_min_lon, z_max_lat],
                        [z_min_lon, z_min_lat],
                    ]],
                },
                "properties": props,
            })

    reduction_pct = round((1.0 - (len(clustered_features) / len(valid))) * 100.0, 2)
    stats = {
        "raw_stressed_pixels": len(valid),
        "clustered_zones": len(clustered_features),
        "polygon_reduction_pct": reduction_pct,
    }
    return clustered_features, stats

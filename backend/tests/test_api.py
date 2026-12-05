from fastapi.testclient import TestClient
import torch

from app.main import app
from app.model import TerraSpectraHybridNet

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["spectral_bands"] == 200
    assert "TerraSpectraHybridNet" in payload["model"]


def test_predict_unseen_week_valid():
    response = client.get("/api/predict/3")
    assert response.status_code == 200
    payload = response.json()
    assert payload["week"] == 3
    assert payload["total_acres"] > 990.0
    assert 0.0 <= payload["chemical_reduction_pct"] <= 100.0
    assert set(payload["summary"].keys()) == {"0", "1", "2", "3"}
    assert payload["geojson"]["type"] == "FeatureCollection"
    assert len(payload["geojson"]["features"]) > 0


def test_predict_week_out_of_range():
    response = client.get("/api/predict/9")
    assert response.status_code == 400
    assert "Week must be between 1 and 4" in response.json()["detail"]


def test_pixel_spectrum_endpoint():
    response = client.get("/api/spectrum/3?row=58&col=52")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["wavelengths"]) == 200
    assert len(payload["reflectance"]) == 200
    assert len(payload["healthy_reflectance"]) == 200
    assert payload["wavelengths"][0] == 400.0
    assert payload["wavelengths"][-1] == 2500.0


def test_hybrid_network_tensor_shapes():
    model = TerraSpectraHybridNet(num_classes=4)
    model.eval()
    dummy_patches = torch.randn(2, 1, 30, 11, 11)
    with torch.no_grad():
        logits = model(dummy_patches)
    assert logits.shape == (2, 4)
    assert not torch.isnan(logits).any()

def test_spray_prescription_endpoint():
    response = client.get("/api/prescription/3?min_confidence=0.75")
    assert response.status_code == 200
    assert "attachment;" in response.headers.get("content-disposition", "")
    payload = response.json()
    assert payload["type"] == "FeatureCollection"
    assert payload["metadata"]["actionable_zones"] == len(payload["features"])
    assert all(f["properties"]["confidence"] >= 0.75 for f in payload["features"])


def test_weekly_progression_endpoint():
    response = client.get("/api/progression")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_acres"] > 990.0
    assert len(payload["weeks"]) == 4
    assert payload["weeks"][-1]["early_blight_acres"] > payload["weeks"][0]["early_blight_acres"]
    assert payload["blight_expansion_factor"] > 1.0


def test_spatial_zone_clustering_and_cache():
    rx = client.get("/api/prescription/3?min_confidence=0.75").json()
    opt = rx["metadata"]["spatial_optimization"]
    assert opt["raw_stressed_pixels"] > opt["clustered_zones"]
    assert opt["polygon_reduction_pct"] > 50.0
    assert all(f["properties"]["pixel_count"] >= 1 for f in rx["features"])

    perf = client.get("/api/performance").json()
    assert perf["hits"] >= 1
    assert perf["cached_entries"] >= 1


def test_spatial_zone_clustering_and_cache():
    rx = client.get("/api/prescription/3?min_confidence=0.75").json()
    opt = rx["metadata"]["spatial_optimization"]
    assert opt["raw_stressed_pixels"] > opt["clustered_zones"]
    assert opt["polygon_reduction_pct"] > 50.0
    assert all(f["properties"]["pixel_count"] >= 1 for f in rx["features"])

    perf = client.get("/api/performance").json()
    assert perf["hits"] >= 1
    assert perf["cached_entries"] >= 1


def test_batch_predict_temporal_trajectory_and_telemetry():
    resp = client.post("/api/batch-predict", json={"weeks": [1, 2, 3, 4]})
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["weekly_summaries"]) == 4
    transitions = data["temporal_transitions"]
    assert transitions["newly_infected_blight_pixels"] > 0
    assert transitions["net_blight_acreage_delta"] > 0.0
    assert len(transitions["priority_scouting_hotspots"]) <= 5
    assert data["telemetry"]["throughput_pixels_per_sec"] > 0.0

    telem = client.get("/api/telemetry").json()
    assert telem["total_runs"] >= 1
    assert telem["peak_throughput_pixels_per_sec"] > 0.0

    bad = client.post("/api/batch-predict", json={"weeks": [1, 5]})
    assert bad.status_code == 400


def test_spectral_indices_and_fast_prescreening():
    resp = client.get("/api/indices/3")
    assert resp.status_code == 200
    data = resp.json()
    for key in ("NDVI", "NDRE", "NDWI", "GNDVI"):
        assert -1.0 <= data["indices"][key]["mean"] <= 1.0
    screen = data["fast_prescreening"]
    assert screen["total_pixels"] == 16384
    assert screen["flagged_candidate_pixels"] + screen["fast_path_healthy_pixels"] == 16384
    assert screen["deep_inference_skip_potential_pct"] > 0.0
    assert screen["stress_capture_recall_pct"] >= 80.0

    bad = client.get("/api/indices/0")
    assert bad.status_code == 400


def test_sparse_stress_map_and_cascade_efficiency():
    resp = client.get("/api/sparse-map/3?min_confidence=0.75")
    assert resp.status_code == 200
    data = resp.json()
    pe = data["payload_efficiency"]
    assert 0 < pe["raw_features"] <= 16384
    assert 0 < pe["sparse_features"] <= pe["raw_features"]
    assert pe["sparse_payload_kb"] < pe["raw_payload_kb"]
    assert pe["payload_reduction_pct"] > 0.0
    assert data["cascade_efficiency"]["estimated_cascade_speedup_x"] > 1.0

    bad = client.get("/api/sparse-map/9")
    assert bad.status_code == 400

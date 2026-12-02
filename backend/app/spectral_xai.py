import os
import numpy as np
import rasterio
import torch
import torch.nn as nn

CLASS_NAMES = {
    0: "Healthy Crop",
    1: "Early Fungal Blight",
    2: "Water Stress",
    3: "Nutrient Deficiency",
}

WAVELENGTHS_NM = np.linspace(400.0, 2500.0, 200)
DEFAULT_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def _classify_spectral_region(wavelength_nm: float) -> str:
    if wavelength_nm < 500.0:
        return "Blue (Carotenoid / Pigment Absorption)"
    if wavelength_nm < 600.0:
        return "Green (Chlorophyll Reflectance Peak)"
    if wavelength_nm < 680.0:
        return "Red (Chlorophyll-a Absorption Well)"
    if wavelength_nm < 760.0:
        return "Red-Edge (Early Blight Inflection Zone)"
    if wavelength_nm < 1300.0:
        return "NIR (Leaf Mesophyll Cell Structure)"
    return "SWIR (Canopy Moisture & Nitrogen Bands)"


def compute_pixel_attribution(
    engine,
    week: int,
    row: int,
    col: int,
    top_k: int = 5,
    data_dir: str = DEFAULT_DATA_DIR,
) -> dict:
    """Computes input-gradient spectral saliency projected back to 200 wavelengths."""
    tif_path = os.path.join(data_dir, f"farm_week{week}.tif")
    with rasterio.open(tif_path) as src:
        cube = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)

    half = 5
    padded = np.pad(cube, ((half, half), (half, half), (0, 0)), mode="reflect")
    patch_raw = padded[row : row + 11, col : col + 11, :]

    flat_scaled = engine.scaler.transform(patch_raw.reshape(-1, 200))
    flat_pca = engine.pca.transform(flat_scaled)
    patch_pca = flat_pca.reshape(11, 11, -1).astype(np.float32)

    device = next(engine.model.parameters()).device
    engine.model.eval()

    has_conv3d = any(isinstance(m, nn.Conv3d) for m in engine.model.modules())
    # Channels-first spectral layout: (1, 1, 30, 11, 11) for 3D-CNN or (1, 30, 11, 11)
    pca_chw = np.transpose(patch_pca, (2, 0, 1))
    tensor_np = pca_chw[None, None, ...] if has_conv3d else pca_chw[None, ...]

    with torch.enable_grad():
        x = torch.tensor(tensor_np, dtype=torch.float32, device=device, requires_grad=True)
        logits = engine.model(x)
        probs = torch.softmax(logits, dim=-1)[0]
        pred_cls = int(torch.argmax(probs).item())
        confidence = round(float(probs[pred_cls].item()), 4)

        engine.model.zero_grad()
        logits[0, pred_cls].backward()
        grad = x.grad.detach().cpu().numpy()[0]

    if grad.ndim == 4:
        grad = grad[0]

    # Spatial-mean gradient magnitude across the 11x11 neighborhood -> (30,)
    pc_saliency = np.mean(np.abs(grad), axis=(1, 2))
    # Back-project PCA saliency through |components_.T| onto the 200 spectral bands
    band_saliency = np.abs(engine.pca.components_.T) @ pc_saliency
    max_val = float(np.max(band_saliency)) or 1.0
    norm_saliency = band_saliency / max_val

    # Count minimal bands needed to capture 80% of total diagnostic saliency
    sorted_desc = np.sort(norm_saliency)[::-1]
    cum_share = np.cumsum(sorted_desc) / float(np.sum(sorted_desc))
    effective_bands = int(np.searchsorted(cum_share, 0.80) + 1)

    top_indices = np.argsort(norm_saliency)[::-1][:top_k]
    pixel_spectrum = cube[row, col]
    top_bands = [
        {
            "band_index": int(idx),
            "wavelength_nm": round(float(WAVELENGTHS_NM[idx]), 1),
            "attribution_score": round(float(norm_saliency[idx]), 4),
            "reflectance": round(float(pixel_spectrum[idx]), 4),
            "spectral_region": _classify_spectral_region(float(WAVELENGTHS_NM[idx])),
        }
        for idx in top_indices
    ]

    return {
        "week": week,
        "pixel": {"row": row, "col": col},
        "predicted_class_id": pred_cls,
        "predicted_label": CLASS_NAMES[pred_cls],
        "confidence": confidence,
        "effective_diagnostic_bands_80pct": effective_bands,
        "band_compression_efficiency_pct": round((1.0 - (effective_bands / 200.0)) * 100.0, 2),
        "top_diagnostic_bands": top_bands,
    }

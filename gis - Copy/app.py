from flask import Flask, request, jsonify, send_from_directory
import numpy as np
from PIL import Image
import tensorflow as tf
from scipy.ndimage import distance_transform_edt, uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import io, base64, os, warnings
warnings.filterwarnings("ignore")

app = Flask(__name__, static_folder="static")

MODEL_PATH  = r"C:\Users\Balaji\OneDrive\Desktop\gis\unet_model.keras"
PATCH_SIZE  = 256
CLASS_NAMES = ["Building","Land","Road","Vegetation","Water","Unlabeled"]
CLASS_COLORS_MAP = np.array([
    [60,16,152],[132,41,246],[110,193,228],
    [254,221,58],[226,169,41],[155,155,155]
], dtype=np.uint8)
BASE_GROWTH = np.array([0.10,0.80,0.20,0.65,0.05,0.30], dtype=np.float32)

growth_cmap = mcolors.LinearSegmentedColormap.from_list(
    "growth", ["#0a2f6e","#1a6bb5","#f5e642","#e87c2b","#c0392b"], N=256
)

RECOMMENDATIONS = {
    "high_growth_land": {
        "title": "High-risk bare land zones",
        "severity": "critical",
        "icon": "triangle-alert",
        "actions": [
            "Plant native tree buffers before any construction begins",
            "Mandate minimum 30% green cover ratio in new developments",
            "Install permeable pavements to reduce stormwater runoff",
            "Create pocket parks every 500m within planned growth zones",
            "Enforce Environmental Impact Assessments before land clearing",
        ]
    },
    "high_growth_vegetation": {
        "title": "Vegetation under urban pressure",
        "severity": "critical",
        "icon": "triangle-alert",
        "actions": [
            "Designate protected green corridors as permanent no-build zones",
            "Enforce 1:3 tree replacement policy for any removal",
            "Map and preserve biodiversity hotspots immediately",
            "Create wildlife crossing points in planned road expansion areas",
            "Incentivize rooftop gardens in adjacent building approvals",
        ]
    },
    "existing_buildings": {
        "title": "Existing built-up areas",
        "severity": "moderate",
        "icon": "info",
        "actions": [
            "Install cool roofs and reflective surfaces to reduce heat island effect",
            "Add vertical gardens and green facades on dense residential blocks",
            "Retrofit buildings with solar panels and rainwater harvesting systems",
            "Create shaded pedestrian pathways with native tree canopy cover",
            "Establish community composting hubs to reduce landfill waste",
        ]
    },
    "road_network": {
        "title": "Road and transport corridors",
        "severity": "moderate",
        "icon": "info",
        "actions": [
            "Plant avenue trees along all major roads at 10m spacing minimum",
            "Add bioswales (planted drainage channels) along all road edges",
            "Install permeable road shoulders to recharge groundwater",
            "Introduce dedicated cycling lanes to reduce vehicle emissions",
            "Use recycled asphalt and materials in all road resurfacing",
        ]
    },
    "water_bodies": {
        "title": "Water bodies and wetlands",
        "severity": "protect",
        "icon": "shield",
        "actions": [
            "Enforce strict 50m no-construction buffer around all water bodies",
            "Restore degraded wetlands as natural flood and storm barriers",
            "Ban discharge of untreated wastewater into natural water bodies",
            "Create riparian vegetation zones along all water edges",
            "Monitor water quality quarterly using community science programs",
        ]
    },
    "low_growth_stable": {
        "title": "Stable low-growth zones",
        "severity": "good",
        "icon": "check",
        "actions": [
            "Maintain existing green cover — avoid any unnecessary clearing",
            "Use these zones as carbon sequestration and offset areas",
            "Introduce community gardening and urban agriculture projects",
            "Monitor regularly for encroachment and enforce zoning laws",
            "Document local biodiversity as baseline for future planning",
        ]
    },
}

print("Loading U-Net model...")
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"weighted_sparse_cce": lambda y, p: p}
)
print("Model ready!")

def predict_class_map(img_array):
    h, w = img_array.shape[:2]
    pred = np.zeros((h, w), dtype=np.uint8)
    ph = (h // PATCH_SIZE) * PATCH_SIZE
    pw = (w // PATCH_SIZE) * PATCH_SIZE
    for y in range(0, ph, PATCH_SIZE):
        for x in range(0, pw, PATCH_SIZE):
            patch = img_array[y:y+PATCH_SIZE, x:x+PATCH_SIZE] / 255.0
            out   = model.predict(np.expand_dims(patch.astype(np.float32), 0), verbose=0)
            pred[y:y+PATCH_SIZE, x:x+PATCH_SIZE] = np.argmax(out[0], axis=-1)
    return pred

def compute_growth_score(class_map):
    base      = BASE_GROWTH[class_map]
    road_mask = (class_map == 2).astype(np.float32)
    dist_road = distance_transform_edt(1 - road_mask)
    road_prox = 1.0 - dist_road / (dist_road.max() + 1e-6)
    bld_mask  = (class_map == 0).astype(np.float32)
    bld_dens  = uniform_filter(bld_mask, size=40)
    bld_dens  /= (bld_dens.max() + 1e-6)
    dist_bld  = distance_transform_edt(1 - bld_mask)
    bld_prox  = 1.0 - dist_bld / (dist_bld.max() + 1e-6)
    growable  = ((class_map == 1) | (class_map == 3)).astype(np.float32)
    not_water = (class_map != 4).astype(np.float32)
    features  = np.stack([base, road_prox, bld_dens, bld_prox, growable, not_water], axis=-1)
    weights   = np.array([0.25, 0.30, 0.20, 0.10, 0.10, 0.05])
    score     = np.sum(features * weights, axis=-1) * not_water
    score     = (score - score.min()) / (score.max() - score.min() + 1e-6)
    return score.astype(np.float32)

def arr_to_b64(arr_rgb):
    img = Image.fromarray(arr_rgb.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def heatmap_to_b64(score):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(score, cmap=growth_cmap, vmin=0, vmax=1)
    plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
    ax.axis("off")
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close()
    return base64.b64encode(buf.getvalue()).decode()

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/analyse", methods=["POST"])
def analyse():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file      = request.files["image"]
    img_pil   = Image.open(file.stream).convert("RGB")
    img_array = np.array(img_pil)

    # Resize if too large
    h, w = img_array.shape[:2]
    if max(h, w) > 1024:
        scale     = 1024 / max(h, w)
        img_pil   = img_pil.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
        img_array = np.array(img_pil)

    # Crop to patch-multiple
    h, w     = img_array.shape[:2]
    h_crop   = (h // PATCH_SIZE) * PATCH_SIZE
    w_crop   = (w // PATCH_SIZE) * PATCH_SIZE
    if h_crop < PATCH_SIZE or w_crop < PATCH_SIZE:
        return jsonify({"error": "Image too small. Please upload at least 256×256 pixels."}), 400

    img_array = img_array[:h_crop, :w_crop]

    class_map    = predict_class_map(img_array)
    growth_score = compute_growth_score(class_map)

    total_px = class_map.size
    high_mask = growth_score >= 0.65
    med_mask  = (growth_score >= 0.40) & (growth_score < 0.65)

    # Class stats
    class_stats = []
    for i, name in enumerate(CLASS_NAMES[:5]):
        mask = (class_map == i)
        px   = int(np.sum(mask))
        class_stats.append({
            "name":      name,
            "pct":       round(px / total_px * 100, 1),
            "high_risk": round(np.sum(mask & high_mask) / (px + 1) * 100, 1),
            "med_risk":  round(np.sum(mask & med_mask)  / (px + 1) * 100, 1),
            "color":     "#%02x%02x%02x" % tuple(CLASS_COLORS_MAP[i]),
        })

    # Overall scores
    green_health  = round(float(np.mean(class_map == 3)) * 100, 1)
    water_health  = round(float(np.mean(class_map == 4)) * 100, 1)
    urban_density = round(float(np.mean(class_map == 0)) * 100, 1)
    growth_risk   = round(float(np.mean(high_mask)) * 100, 1)

    # Recommendations
    stats = {CLASS_NAMES[i]: {
        "total_pct":       np.sum(class_map == i) / total_px * 100,
        "high_growth_pct": np.sum((class_map == i) & high_mask) / (np.sum(class_map == i) + 1) * 100,
    } for i in range(6)}

    active_recs = []
    if stats["Land"]["high_growth_pct"] > 10:
        active_recs.append("high_growth_land")
    if stats["Vegetation"]["high_growth_pct"] > 8:
        active_recs.append("high_growth_vegetation")
    if stats["Building"]["total_pct"] > 5:
        active_recs.append("existing_buildings")
    if stats["Road"]["total_pct"] > 3:
        active_recs.append("road_network")
    if stats["Water"]["total_pct"] > 2:
        active_recs.append("water_bodies")
    active_recs.append("low_growth_stable")

    recs_out = [{"key": k, **RECOMMENDATIONS[k]} for k in active_recs]

    # Images
    pred_rgb   = CLASS_COLORS_MAP[class_map]
    growth_cat = np.zeros_like(growth_score, dtype=np.uint8)
    growth_cat[growth_score >= 0.40] = 1
    growth_cat[growth_score >= 0.65] = 2
    growth_colors = np.array([[26,114,182],[245,230,66],[192,57,43]], dtype=np.uint8)
    growth_rgb = growth_colors[growth_cat]

    return jsonify({
        "original":      arr_to_b64(img_array),
        "land_use":      arr_to_b64(pred_rgb),
        "growth_map":    arr_to_b64(growth_rgb),
        "heatmap":       heatmap_to_b64(growth_score),
        "class_stats":   class_stats,
        "metrics": {
            "green_health":  green_health,
            "water_health":  water_health,
            "urban_density": urban_density,
            "growth_risk":   growth_risk,
        },
        "recommendations": recs_out,
    })

if __name__ == "__main__":
    app.run(debug=False, port=5000)
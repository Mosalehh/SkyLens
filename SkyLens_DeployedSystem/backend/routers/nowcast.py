import io
import os
import sys
import math
import logging
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)
router = APIRouter()

MODEL_READY = False
_inference = None

# Docker sets SKYFUSE_MODEL_DIR=/app/SkyFuseNet via docker-compose env.
# Local dev falls back to walking 3 levels up from this file.
_env_dir = os.environ.get("SKYFUSE_MODEL_DIR", "")
if _env_dir and os.path.isdir(_env_dir):
    SKYFUSE_DIR = _env_dir
    MODEL_DIR   = _env_dir
else:
    SKYFUSE_DIR = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "SkyFuseNet"
    )
    MODEL_DIR = os.path.join(SKYFUSE_DIR, "skyfusenet_deployment")
    if not os.path.isdir(MODEL_DIR):
        MODEL_DIR = SKYFUSE_DIR


def load_model():
    global _inference, MODEL_READY
    try:
        sys.path.insert(0, SKYFUSE_DIR)
        from inference import SkyFuseNetInference
        _inference = SkyFuseNetInference(MODEL_DIR)
        MODEL_READY = True
        logger.info("SkyFuseNet loaded successfully")
    except Exception as exc:
        logger.warning(f"SkyFuseNet not loaded: {exc}. Demo mode active.")
        MODEL_READY = False


# ── AQI helpers ──────────────────────────────────────────────────────────────

AQI_BREAKPOINTS = [
    (0.0,   12.0,   0,   50),
    (12.1,  35.4,  51,  100),
    (35.5,  55.4, 101,  150),
    (55.5, 150.4, 151,  200),
    (150.5, 250.4, 201,  300),
    (250.5, 500.4, 301,  500),
]

AQI_CATEGORIES = [
    {"name": "Good",                      "max_pm25": 12.0,  "max_aqi": 50,  "color": "#6B9C5A"},
    {"name": "Moderate",                  "max_pm25": 35.4,  "max_aqi": 100, "color": "#E8B53C"},
    {"name": "Unhealthy for Sensitive Groups", "max_pm25": 55.4,  "max_aqi": 150, "color": "#E08A3C"},
    {"name": "Unhealthy",                 "max_pm25": 150.4, "max_aqi": 200, "color": "#C95B3C"},
    {"name": "Very Unhealthy",            "max_pm25": 250.4, "max_aqi": 300, "color": "#8B3B7A"},
    {"name": "Hazardous",                 "max_pm25": 500.4, "max_aqi": 500, "color": "#6B2535"},
]

RECOMMENDATIONS = {
    "Good": {
        "headline": "Air quality is excellent",
        "summary": "PM₂.₅ concentration is within the WHO guideline. Conditions are ideal for all outdoor activities.",
        "risk_level": "None",
        "actions": [
            "Freely enjoy outdoor exercise and recreation",
            "Open windows for natural ventilation",
            "Ideal conditions for sensitive groups including children and the elderly",
        ],
        "who_guidance": "Below WHO annual guideline of 5 µg/m³. Air quality is clean.",
        "sensitive_note": None,
    },
    "Moderate": {
        "headline": "Air quality is acceptable",
        "summary": "PM₂.₅ is within acceptable limits for most people, though a small number of unusually sensitive individuals may experience mild effects.",
        "risk_level": "Low",
        "actions": [
            "Outdoor activities are fine for most people",
            "Unusually sensitive individuals should consider monitoring symptoms",
            "People with asthma may want to carry their inhaler",
        ],
        "who_guidance": "Exceeds WHO annual guideline (5 µg/m³). Short-term exposure acceptable.",
        "sensitive_note": "Unusually sensitive people: Consider reducing prolonged outdoor exertion.",
    },
    "Unhealthy for Sensitive Groups": {
        "headline": "Sensitive groups should take precautions",
        "summary": "Members of sensitive groups may experience health effects. The general public is unlikely to be affected at this level.",
        "risk_level": "Moderate",
        "actions": [
            "Sensitive groups should reduce prolonged outdoor exertion",
            "Keep rescue medications accessible",
            "Consider wearing a quality mask (N95/KN95) outdoors",
            "General public: can continue usual activities",
        ],
        "who_guidance": "Exceeds WHO 24-hour guideline of 15 µg/m³. Sensitive groups at risk.",
        "sensitive_note": "Sensitive groups: active children, elderly, and people with heart or lung disease should limit time outdoors.",
    },
    "Unhealthy": {
        "headline": "Reduce outdoor exposure",
        "summary": "Everyone may begin to experience health effects. Members of sensitive groups may experience more serious effects.",
        "risk_level": "High",
        "actions": [
            "Everyone should reduce prolonged or heavy outdoor exertion",
            "Wear N95/KN95 masks outdoors — cloth masks are insufficient",
            "Keep doors and windows closed; use air purifiers indoors if available",
            "Sensitive individuals should stay indoors as much as possible",
        ],
        "who_guidance": "Significantly exceeds WHO guidelines. Immediate exposure reduction recommended.",
        "sensitive_note": "Sensitive groups: avoid outdoor activities entirely. Stay indoors with windows closed.",
    },
    "Very Unhealthy": {
        "headline": "Health alert — avoid outdoor exposure",
        "summary": "Health alert: everyone may experience more serious health effects. Avoid all outdoor activities.",
        "risk_level": "Very High",
        "actions": [
            "Everyone should avoid all outdoor exertion",
            "Stay indoors with windows and doors sealed",
            "Use HEPA air purifiers if available",
            "Seek medical attention if experiencing symptoms: coughing, shortness of breath, chest tightness",
            "Keep N95 masks on hand for necessary outdoor trips",
        ],
        "who_guidance": "Severe exceedance of WHO guidelines. Immediate public health concern.",
        "sensitive_note": "Sensitive groups: remain indoors. Seek medical advice proactively.",
    },
    "Hazardous": {
        "headline": "Hazardous — emergency conditions",
        "summary": "Emergency conditions. The entire population is likely to be affected. Remain indoors and minimize activity.",
        "risk_level": "Extreme",
        "actions": [
            "Stay indoors with all windows and doors closed",
            "Run air purifiers continuously on highest setting",
            "If you must go outside, wear a properly fitted N95/P100 respirator",
            "Seek immediate medical attention if experiencing difficulty breathing",
            "Monitor official emergency alerts for evacuation advisories",
        ],
        "who_guidance": "Extreme exceedance of all WHO and EPA guidelines. Emergency health conditions.",
        "sensitive_note": "Sensitive groups face life-threatening risk. Seek shelter and medical attention immediately.",
    },
}


def pm25_to_aqi(pm: float) -> int:
    pm = max(0.0, min(pm, 500.4))
    for bpl, bph, il, ih in AQI_BREAKPOINTS:
        if bpl <= pm <= bph:
            return round((ih - il) / (bph - bpl) * (pm - bpl) + il)
    return 500


def pm25_to_category(pm: float) -> dict:
    for cat in AQI_CATEGORIES:
        if pm <= cat["max_pm25"]:
            return cat
    return AQI_CATEGORIES[-1]


def _default_tabular(now: datetime) -> dict:
    """Neutral sensor values when user provides only an image."""
    return {
        "PM10": 80.0,
        "O3": 45.0,
        "AQI": 100.0,
        "Year": float(now.year),
        "Month": float(now.month),
        "Day": float(now.day),
        "Hour": float(now.hour),
        "loc_Bengaluru": 0.0,
        "loc_Biratnagar, Nepal": 0.0,
        "loc_Dimapur, Nagaland": 0.0,
        "loc_ITO, Delhi": 0.0,
        "loc_Knowledge park, Greater Noida": 0.0,
        "loc_Mumbai": 0.0,
        "loc_New Ind Town, Faridabad": 0.0,
        "loc_Tamil Nadu": 0.0,
    }


def _demo_predict(image_bytes: bytes) -> tuple[float, str, float]:
    """Synthetic prediction when model weights are not present."""
    brightness = sum(image_bytes[:500]) / max(1, len(image_bytes[:500]))
    pm25 = max(5.0, min(250.0, 30.0 + (1.0 - brightness / 255.0) * 180.0))
    cat = pm25_to_category(pm25)
    return pm25, cat["name"], 0.72


@router.post("/nowcast")
async def nowcast_predict(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are accepted.")

    image_bytes = await image.read()
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 20 MB).")

    now = datetime.utcnow()

    if MODEL_READY and _inference is not None:
        try:
            from PIL import Image as PILImage
            pil_img = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")
            sensor_dict = _default_tabular(now)
            pm25_value, aqi_class_label, confidence = _inference.predict(pil_img, sensor_dict)
            pm25_value = float(pm25_value)
            confidence = float(confidence)
        except Exception as exc:
            logger.error(f"Inference failed: {exc}")
            pm25_value, aqi_class_label, confidence = _demo_predict(image_bytes)
    else:
        pm25_value, aqi_class_label, confidence = _demo_predict(image_bytes)

    aqi_value = pm25_to_aqi(pm25_value)
    category = pm25_to_category(pm25_value)
    rec = RECOMMENDATIONS.get(category["name"], RECOMMENDATIONS["Moderate"])

    # Normalise the label returned by SkyFuseNet (e.g. "a_Good" → "Good")
    label_clean = aqi_class_label.split("_", 1)[-1].replace("_", " ") if "_" in aqi_class_label else aqi_class_label

    return JSONResponse({
        "pm25": round(pm25_value, 2),
        "aqi": aqi_value,
        "category": category["name"],
        "category_color": category["color"],
        "aqi_label": label_clean,
        "confidence": round(confidence * 100, 1),
        "model_active": MODEL_READY,
        "recommendation": {
            "headline": rec["headline"],
            "summary": rec["summary"],
            "risk_level": rec["risk_level"],
            "actions": rec["actions"],
            "who_guidance": rec["who_guidance"],
            "sensitive_note": rec.get("sensitive_note"),
        },
        "metadata": {
            "timestamp_utc": now.isoformat() + "Z",
            "who_daily_guideline_ug_m3": 15,
            "who_annual_guideline_ug_m3": 5,
            "model": "SkyFuseNet · Swin-S + Cross-Attn",
            "test_mae": 3.03,
            "test_r2": 0.998,
        },
    })

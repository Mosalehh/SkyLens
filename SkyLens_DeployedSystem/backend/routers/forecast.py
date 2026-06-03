import math
import json
import os
from datetime import datetime, timezone
from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()

# ── Egypt grid definition ─────────────────────────────────────────────────────
GRID_LATS = [22.0 + i * 0.5 for i in range(20)]   # 22.0 → 31.5 (south → north)
GRID_LONS = [25.0 + i * 0.625 for i in range(20)]  # 25.0 → 36.875 (west → east)

# Egypt land mask — indexed [row=south-to-north][col=west-to-east]
# Derived from DESIGN_MASK[19-r][c] to convert north-to-south design rows
_DESIGN_MASK = [
    "00000000111111111110",
    "00000001111111111110",
    "00000011111111111100",
    "00000111111111111100",
    "00001111111111111100",
    "00011111111111111100",
    "00111111111111111000",
    "01111111111111111000",
    "01111111111111110000",
    "01111111111111100000",
    "01111111111111000000",
    "01111111111100000000",
    "01111111111000000000",
    "01111111110000000000",
    "01111111100000000000",
    "01111111000000000000",
    "00111110000000000000",
    "00111100000000000000",
    "00011000000000000000",
    "00010000000000000000",
]
# Convert so EGYPT_MASK[r][c] where r=0 is southernmost (lat 22.0)
EGYPT_MASK = [
    [c == "1" for c in _DESIGN_MASK[19 - r]]
    for r in range(20)
]

CITIES = [
    {"name": "Cairo",       "lat": 30.06, "lon": 31.24, "grid_r": 16, "grid_c": 12, "char": "Anthropogenic + Saharan dust"},
    {"name": "Alexandria",  "lat": 31.20, "lon": 29.92, "grid_r": 18, "grid_c":  8, "char": "Coastal · Clean NW wind"},
    {"name": "Giza",        "lat": 30.01, "lon": 31.21, "grid_r": 16, "grid_c": 10, "char": "Cairo metropolitan area"},
    {"name": "Luxor",       "lat": 25.69, "lon": 31.25, "grid_r":  7, "grid_c": 10, "char": "Upper Egypt · Nile Valley"},
    {"name": "Aswan",       "lat": 24.09, "lon": 28.75, "grid_r":  4, "grid_c":  6, "char": "Southern frontier · Upper Egypt"},
    {"name": "Port Said",   "lat": 31.27, "lon": 32.29, "grid_r": 18, "grid_c": 12, "char": "Suez Canal mouth"},
    {"name": "Hurghada",    "lat": 27.26, "lon": 33.81, "grid_r": 11, "grid_c": 14, "char": "Red Sea coast"},
    {"name": "Asyut",       "lat": 27.18, "lon": 31.18, "grid_r": 10, "grid_c": 10, "char": "Middle Egypt"},
]


def _rand(seed: int) -> float:
    """Deterministic pseudo-random float [0, 1)."""
    seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
    return (seed & 0xFFFF) / 65535.0


def _generate_forecast() -> dict:
    """Generate a realistic synthetic 72-hour PM2.5 forecast for Egypt."""
    now = datetime.now(timezone.utc)
    base_hour = now.hour

    # Base PM2.5 for each cell
    base = [[None] * 20 for _ in range(20)]
    for r in range(20):
        for c in range(20):
            if not EGYPT_MASK[r][c]:
                continue
            lat = GRID_LATS[r]
            lon = GRID_LONS[c]
            dist_cairo   = math.sqrt((lat - 30.0) ** 2 + (lon - 31.2) ** 2)
            dist_alex    = math.sqrt((lat - 31.2) ** 2 + (lon - 29.9) ** 2)
            dist_desert  = math.sqrt((lat - 24.0) ** 2 + (lon - 27.0) ** 2)
            urban  = 55.0 * math.exp(-dist_cairo ** 2 / 4.0)
            urban += 30.0 * math.exp(-dist_alex ** 2 / 3.0)
            desert = 25.0 * math.exp(-dist_desert ** 2 / 20.0)
            noise  = (math.sin(r * 1.7) + math.cos(c * 1.3)) * 3.0
            base[r][c] = max(8.0, 18.0 + urban + desert + noise)
    for city in CITIES:
        r, c = city["grid_r"], city["grid_c"]
        if EGYPT_MASK[r][c]:
            seed = r * 100 + c
            base[r][c] = max(8.0, 25.0 + _rand(seed) * 60.0)
    # Pin realistic city values
    city_pm = {"Cairo": 65.0, "Alexandria": 28.0, "Giza": 72.0, "Luxor": 48.0,
               "Aswan": 52.0, "Port Said": 32.0, "Hurghada": 30.0, "Asyut": 58.0}
    for city in CITIES:
        r, c = city["grid_r"], city["grid_c"]
        if EGYPT_MASK[r][c]:
            base[r][c] = city_pm.get(city["name"], base[r][c])

    # Build 24-step forecast
    pm25_forecast  = []
    aqi_forecast   = []
    aqi_class_arr  = []

    for h in range(24):
        hour_of_day = (base_hour + h * 3) % 24
        pm_step, aqi_step, cls_step = [], [], []
        for r in range(20):
            pm_r, aqi_r, cls_r = [], [], []
            for c in range(20):
                if not EGYPT_MASK[r][c]:
                    pm_r.append(None); aqi_r.append(None); cls_r.append(None)
                    continue
                b = base[r][c]
                # Dust front: sweeps west→east h=4..18
                dust_center = 3 + h * 0.8
                dust_dist   = abs(c - dust_center)
                dust_amp    = 35.0 * math.exp(-dust_dist ** 2 / 8.0) if 4 <= h <= 18 else 0.0
                # Diurnal: BLH collapse at night spikes urban
                is_night = hour_of_day < 6 or hour_of_day > 20
                blh = b * 0.20 if is_night else -b * 0.04
                # Noise
                noise = math.sin(r * 1.1 + c * 0.7 + h * 0.31) * 3.5
                v = max(5.0, b + dust_amp + blh + noise)
                aqi_v = _pm_to_aqi(v)
                cls_v = _aqi_to_class(aqi_v)
                pm_r.append(round(v, 2))
                aqi_r.append(int(aqi_v))
                cls_r.append(int(cls_v))
            pm_step.append(pm_r); aqi_step.append(aqi_r); cls_step.append(cls_r)
        pm25_forecast.append(pm_step)
        aqi_forecast.append(aqi_step)
        aqi_class_arr.append(cls_step)

    # City trajectories
    city_data = []
    for city in CITIES:
        r, c = city["grid_r"], city["grid_c"]
        # Guard: skip cities outside Egypt mask
        if not EGYPT_MASK[r][c]:
            continue
        traj_pm  = [pm25_forecast[h][r][c]  for h in range(24)]
        traj_aqi = [aqi_forecast[h][r][c]   for h in range(24)]
        traj_cls = [aqi_class_arr[h][r][c]  for h in range(24)]
        first_cls = next((v for v in traj_cls if v is not None), 0)
        cat_now  = _aqi_class_name(first_cls)
        city_data.append({
            **city,
            "pm25_now":     traj_pm[0],
            "aqi_now":      traj_aqi[0],
            "category_now": cat_now,
            "trajectory_pm25": traj_pm,
            "trajectory_aqi":  traj_aqi,
            "trajectory_class": traj_cls,
        })

    return {
        "generated_at": now.isoformat(),
        "base_time": now.replace(minute=0, second=0, microsecond=0).isoformat(),
        "horizon_hours": [(h + 1) * 3 for h in range(24)],
        "grid_lats": GRID_LATS,
        "grid_lons": GRID_LONS,
        "pm25_forecast":  pm25_forecast,
        "aqi_forecast":   aqi_forecast,
        "aqi_class":      aqi_class_arr,
        "cities":         city_data,
        "model": "ST-KAN · SpatialCNN + Transformer + KAN",
        "test_cairo_rmse": 18.71,
        "note": "Synthetic demonstration data. Production deployment requires live MERRA-2 + ERA5 feed.",
    }


def _pm_to_aqi(pm: float) -> int:
    bps = [(0, 12, 0, 50), (12.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
           (55.5, 150.4, 151, 200), (150.5, 250.4, 201, 300), (250.5, 500.4, 301, 500)]
    for bpl, bph, il, ih in bps:
        if bpl <= pm <= bph:
            return round((ih - il) / (bph - bpl) * (pm - bpl) + il)
    return 500


def _aqi_to_class(aqi: int) -> int:
    if aqi <= 50:   return 0
    if aqi <= 100:  return 1
    if aqi <= 150:  return 2
    if aqi <= 200:  return 3
    if aqi <= 300:  return 4
    return 5


def _aqi_class_name(cls) -> str:
    if cls is None:
        return "Unknown"
    names = ["Good", "Moderate", "Unhealthy for Sensitive Groups",
             "Unhealthy", "Very Unhealthy", "Hazardous"]
    return names[cls] if 0 <= cls <= 5 else "Unknown"


_cached_forecast: dict | None = None
_cache_generated_at: datetime | None = None
CACHE_TTL_HOURS = 3


@router.get("/forecast")
def get_forecast():
    global _cached_forecast, _cache_generated_at
    now = datetime.now(timezone.utc)
    if (_cached_forecast is None or _cache_generated_at is None or
            (now - _cache_generated_at).total_seconds() > CACHE_TTL_HOURS * 3600):
        _cached_forecast = _generate_forecast()
        _cache_generated_at = now
    return JSONResponse(_cached_forecast)

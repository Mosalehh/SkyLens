"""
ST-KAN + ERA5 — PM2.5 Inference Script
=======================================
Usage:
    predictor = STKANPredictor(model_dir="path/to/models")
    result = predictor.predict(X_merra2, X_era5)

Input:
    X_merra2 : np.ndarray [56, 56, 20, 20]
               Last 56 timesteps of MERRA-2 features
               Feature order: see inference_config.json
    X_era5   : np.ndarray [56, 9, 20, 20]
               Last 56 timesteps of ERA5 features
               Order: u10,v10,t2m,d2m,blh,msl,tcc,tp,ssrd

Output:
    dict with keys:
        pm25_forecast  : np.ndarray [24, 20, 20]  (µg/m³)
        aqi_forecast   : np.ndarray [24, 20, 20]  (AQI index)
        aqi_class      : np.ndarray [24, 20, 20]  (0-5)
        horizon_hours  : list [3,6,9,...,72]
        grid_lats      : list of 20 latitude values
        grid_lons      : list of 20 longitude values
"""

import numpy as np
import torch
import pickle
import json
from pathlib import Path


AQI_BREAKPOINTS = [
    (0.0,  12.0,   0,  50),
    (12.1, 35.4,  51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 150.4,151, 200),
    (150.5,250.4,201, 300),
    (250.5,500.4,301, 500),
]

def pm25_to_aqi(pm_arr):
    pm  = np.clip(pm_arr.astype(float), 0.0, 500.4)
    aqi = np.full(pm.shape, 500.0)
    for bpl, bph, il, ih in AQI_BREAKPOINTS:
        m = (pm >= bpl) & (pm <= bph)
        aqi[m] = (ih-il)/(bph-bpl)*(pm[m]-bpl)+il
    return np.round(aqi).astype(np.int32)

def aqi_to_class(aqi_arr):
    cls = np.full(aqi_arr.shape, 5, dtype=np.int8)
    cls[aqi_arr <= 300] = 4
    cls[aqi_arr <= 200] = 3
    cls[aqi_arr <= 150] = 2
    cls[aqi_arr <= 100] = 1
    cls[aqi_arr <=  50] = 0
    return cls


class STKANPredictor:
    def __init__(self, model_dir: str,
                 device: str = None):
        self.model_dir = Path(model_dir)
        self.device    = torch.device(
            device if device else
            ("cuda" if torch.cuda.is_available()
             else "cpu")
        )

        # Load config
        cfg_path = self.model_dir.parent /                    "config" / "inference_config.json"
        with open(cfg_path) as f:
            self.config = json.load(f)

        # Load scalers
        sc_dir = self.model_dir.parent / "scalers"
        with open(sc_dir / "scaler_X.pkl", "rb") as f:
            self.scaler_X = pickle.load(f)
        with open(sc_dir / "scaler_y.pkl", "rb") as f:
            self.scaler_y = pickle.load(f)

        # Load model
        self._load_model()
        print(f"STKANPredictor ready on {self.device}")

    def _load_model(self):
        """Load model architecture and weights."""
        # Import architecture from training notebook
        # or define inline here
        # (paste full STKAN class definition)
        ckpt = torch.load(
            self.model_dir / "stkan_era5_best.pt",
            map_location=self.device,
            weights_only=False
        )
        # Model must be defined before this line
        # self.model.load_state_dict(ckpt["model_state"])
        self.ckpt = ckpt
        self.model_config = ckpt["config"]

    def _preprocess(self, X_merra2, X_era5):
        """
        X_merra2 : [56, 56, 20, 20]
        X_era5   : [56, 9, 20, 20]
        Returns  : torch.Tensor [1, 56, 65, 20, 20]
        """
        assert X_merra2.shape == (56, 56, 20, 20),             f"Expected (56,56,20,20), got {X_merra2.shape}"
        assert X_era5.shape == (56, 9, 20, 20),             f"Expected (56,9,20,20), got {X_era5.shape}"

        # Concatenate features
        X = np.concatenate([X_merra2, X_era5],
                            axis=1)   # [56, 65, 20, 20]

        # Scale: apply RobustScaler row-by-row
        T, F, H, W = X.shape
        X_flat = X.transpose(0,2,3,1).reshape(-1, F)
        X_sc   = self.scaler_X.transform(
            X_flat.astype(np.float32))
        X_sc   = X_sc.reshape(T, H, W, F
                               ).transpose(0,3,1,2)

        return torch.tensor(
            X_sc[np.newaxis],   # add batch dim
            dtype=torch.float32
        ).to(self.device)

    def _postprocess(self, reg_out):
        """
        reg_out : torch.Tensor [1, 24, 20, 20] scaled
        Returns : np.ndarray   [24, 20, 20] µg/m³
        """
        reg_np   = reg_out.squeeze(0).cpu().numpy()
        H, W     = 20, 20
        flat     = reg_np.reshape(-1)
        unscaled = self.scaler_y.inverse_transform(
            flat.reshape(-1,1)).ravel()
        pm25     = np.expm1(
            np.clip(unscaled, 0, 20)
        ).reshape(24, H, W)
        return np.clip(pm25, 0, None)

    def predict(self, X_merra2, X_era5):
        """
        Full inference pipeline.
        Returns dict with pm25, aqi, aqi_class.
        """
        X_tensor = self._preprocess(X_merra2, X_era5)

        self.model.eval()
        with torch.no_grad():
            reg_out, _ = self.model(X_tensor)

        pm25     = self._postprocess(reg_out)
        aqi      = pm25_to_aqi(pm25)
        aqi_cls  = aqi_to_class(aqi)

        return {
            "pm25_forecast" : pm25,
            "aqi_forecast"  : aqi,
            "aqi_class"     : aqi_cls,
            "horizon_hours" : [(h+1)*3
                               for h in range(24)],
            "grid_lats"     : self.config[
                "output"]["grid_lats"],
            "grid_lons"     : self.config[
                "output"]["grid_lons"],
            "aqi_class_names": [
                "Good","Moderate","USG",
                "Unhealthy","Very Unhealthy",
                "Hazardous"],
        }

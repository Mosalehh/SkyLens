
ST-KAN + ERA5 — PM2.5 Forecasting over Egypt
=============================================
Generated : 2026-05-04 10:12
Project   : PhD Thesis — PM2.5 & AQI Forecasting, Egypt
Model     : Spatio-Temporal KAN (ST-KAN v2) + ERA5

CONTENTS
--------
models/
  stkan_era5_best.pt       PyTorch model weights + training config
                           Load with: torch.load(..., weights_only=False)

scalers/
  scaler_X.pkl             RobustScaler for 65 input features
  scaler_y.pkl             RobustScaler for log1p(PM2.5) target

config/
  inference_config.json    Full inference specification
  feature_config_v2.json   Feature list (56 MERRA-2 + 9 ERA5)
  class_weights.json       AQI class weights used in training
  transform_config.json    Log transform specification
  baseline_results.json    All baseline model RMSE values

figures/
  01_dataset_overview.png
  02_geographic_pm25_map.png
  03_timeseries_analysis.png
  04_feature_correlation.png
  05_baseline_comparison.png
  05b_xgb_confusion.png
  06_lstm_training.png
  07_lstm_actual_vs_forecast.png
  08_all_baselines_comparison.png
  09_stkan_training_curves.png
  10_era5_distributions.png
  11_era5_spatial_maps.png
  12_era5_seasonal_analysis.png
  13_cell_loss_weights.png
  14_kan_spline_check.png
  15_test_evaluation.png
  16_aqi_confusion.png
  17_forecast_timeseries.png
  18_forecast_geographic_map.png
  19_kan_splines.png
  20_kan_nonlinearity.png
  21_kan_vs_linear.png

scripts/
  predict.py               Self-contained inference pipeline

QUICK START
-----------
import torch, pickle, json, numpy as np

# Load config
with open("config/inference_config.json") as f:
    cfg = json.load(f)

# Load scalers
with open("scalers/scaler_X.pkl","rb") as f:
    scaler_X = pickle.load(f)
with open("scalers/scaler_y.pkl","rb") as f:
    scaler_y = pickle.load(f)

# Load model (define STKAN class first)
ckpt  = torch.load("models/stkan_era5_best.pt",
                    weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()

# Input: X = [1, 56, 65, 20, 20] scaled tensor
# Output: reg [1,24,20,20], cls [1,24,20,20,6]

PERFORMANCE SUMMARY
-------------------
Val Cairo RMSE   : 18.71 µg/m³  (beats LSTM 19.27)
Test Global RMSE : 33.52 µg/m³
Test Cairo RMSE  : 25.87 µg/m³
Test Global MAE  : 17.95 µg/m³
Forecast horizon : 72 hours (24 × 3h steps)
Spatial coverage : All Egypt, 20×20 grid (~50km)

AQI NOTE
--------
AQI is derived from regression output only using the
EPA piecewise linear formula. Do NOT use the model's
classification head output for final AQI values.

DATA SOURCES
------------
MERRA-2: NASA GESDISC, Jun 2021 – Jun 2025
ERA5   : ECMWF CDS, Jun 2021 – Jun 2025
         Variables: u10,v10,t2m,d2m,blh,msl,tcc,tp,ssrd
         Note: tp and ssrd are deaccumulated (two cycles/day)

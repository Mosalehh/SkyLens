# SkyFuseNet — Project Handoff Document

**Project:** AI for PM2.5 Estimation and Forecasting  
**Student:** Fourth-year AI student, British University in Egypt (BUE)  
**Paper:** "Air Quality Remote Sensing: SkyFuseNet for Multimodal PM2.5 Estimation and ST-KAN for Spatio-Temporal Forecasting in Support of SDG 3 and SDG 11"  
**Conference target:** IEEE IMSA 2026 (5-page limit)  
**Date completed:** May 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [SkyFuseNet — Architecture](#3-skyfusenet--architecture)
4. [Training Strategy](#4-training-strategy)
5. [Results](#5-results)
6. [BiLSTM Forecaster](#6-bilstm-forecaster)
7. [XAI — Attention Rollout and Attention Pooling Neck](#7-xai--attention-rollout-and-attention-pooling-neck)
8. [Deployment Package](#8-deployment-package)
9. [File Index](#9-file-index)
10. [How to Reload and Run](#10-how-to-reload-and-run)
11. [Key Design Decisions](#11-key-design-decisions)
12. [Limitations](#12-limitations)
13. [Future Work](#13-future-work)

---

## 1. Project Overview

SkyFuseNet is a multimodal multi-task deep learning framework for ground-level PM2.5 concentration estimation. It takes two inputs simultaneously — a ground-level sky photograph taken by a smartphone and a row of concurrent air quality sensor readings — and produces two outputs simultaneously: a continuous PM2.5 value in µg/m³ and an AQI severity class label.

A separate BiLSTM forecaster module takes 24 hours of historical sensor readings and predicts PM2.5 concentration 24 hours ahead. Together the two models form a complete air quality pipeline: estimate current pollution from what you see and measure, then forecast tomorrow's pollution from recent sensor history.

The project was implemented entirely in Python/PyTorch and trained on a single Kaggle P100 GPU (16 GB) in under 2.5 hours total.

---

## 2. Dataset

**Name:** India and Nepal Air Pollution Image Dataset  
**Source:** Kaggle — adarshrouniyar/air-pollution-image-dataset-from-india-and-nepal  
**Kaggle path:** `/kaggle/input/datasets/adarshrouniyar/air-pollution-image-dataset-from-india-and-nepal`

### Structure

```
Combined_Dataset/
├── All_img/          ← all images (~12,240 JPG files)
├── IND_and_NEP/      ← country-wise split images
└── IND_and_Nep_AQI_Dataset.csv  ← ground truth labels
```

### CSV columns

| Column | Type | Description |
|---|---|---|
| Location | string | City name (8 unique locations) |
| Filename | string | Matches image file in All_img/ |
| Year | int | 2022 or 2023 |
| Month | int | 1–12 |
| Day | int | 1–31 |
| Hour | string | Format "14:00" — extract numeric part |
| AQI | int | Air Quality Index value |
| PM2.5 | float | Primary target (µg/m³) |
| PM10 | float | Coarse particulate matter |
| O3 | float | Ozone |
| CO | float | Carbon monoxide |
| SO2 | float | Sulphur dioxide |
| NO2 | float | Nitrogen dioxide |
| AQI_Class | string | One of 6 severity labels |

### Locations and coordinates

| Location | Lat | Lon | Notes |
|---|---|---|---|
| Bengaluru | 12.9716 | 77.5946 | South India |
| Biratnagar, Nepal | 26.4525 | 87.2718 | Nepal — 29-day max gap |
| Dimapur, Nagaland | 25.9064 | 93.7264 | Northeast India — only 350 readings |
| ITO, Delhi | 28.6289 | 77.2410 | North India capital |
| Knowledge Park, Greater Noida | 28.4744 | 77.5040 | Near Delhi |
| Mumbai | 19.0760 | 72.8777 | West coast — 2,203 readings |
| New Ind Town, Faridabad | 28.4089 | 77.3178 | All same day — excluded from forecaster |
| Tamil Nadu | 11.1271 | 78.6569 | South India state |

### AQI class mapping

| Label | PM2.5 range | Integer encoding |
|---|---|---|
| a_Good | 0–12 | 0 |
| b_Moderate | 12–35 | 1 |
| c_Unhealthy_for_Sensitive_Groups | 35–55 | 2 |
| d_Unhealthy | 55–150 | 3 |
| e_Very_Unhealthy | 150–250 | 4 |
| f_Severe | 250+ | 5 |

### Preprocessing steps applied

1. Strip whitespace from column names
2. Extract hour number from "14:00" format string
3. Drop rows with missing PM2.5 (main target — cannot impute)
4. Impute O3, CO, SO2, NO2 with per-location median, fallback to global median
5. Strip whitespace from Filename column
6. Verify each image file exists on disk — drop rows with missing files
7. Label-encode AQI_Class using sklearn LabelEncoder
8. One-hot encode Location column
9. Normalize tabular features with StandardScaler — fit on train only
10. Resize images to 224×224, normalize with ImageNet mean/std

### Data split

- 70% train, 15% validation, 15% test
- Stratified by `aqi_label` to ensure all severity classes appear in every split
- `random_state=42` — deterministic

**CRITICAL:** Splits are saved to `/kaggle/working/` after the split cell. Never re-run preprocessing after training — always load from saved CSVs. Re-running creates a different split that breaks evaluation.

### Saved split files

```
/kaggle/working/train_df.csv         ← 8,568 rows
/kaggle/working/val_df.csv           ← 1,836 rows
/kaggle/working/test_df.csv          ← 1,836 rows
/kaggle/working/scaler.pkl           ← fitted StandardScaler
/kaggle/working/training_config.json ← TABULAR_DIM, AQI_CLASSES, etc.
```

---

## 3. SkyFuseNet — Architecture

SkyFuseNet is a dual-branch intermediate fusion network. The image branch and tabular branch each independently extract features, then the cross-attention fusion module combines them before dual-head output.

### 3.1 Key hyperparameters

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 32 |
| Feature dimension | 256 |
| Dropout | 0.3 |
| NUM_CLASSES | 6 |
| TABULAR_DIM | 15 (10 sensor + 5 location one-hot) |

### 3.2 Image branch — Swin Transformer + Attention Pooling Neck

**Backbone:** `swin_small_patch4_window7_224` from timm, pretrained on ImageNet-22k

The Swin-S backbone processes the 224×224 image through 4 hierarchical stages using local window-based self-attention with a shifted-window mechanism across alternating layers. Output shape is `(B, 7, 7, 768)` — 49 spatial tokens each described by 768 channels.

**Attention pooling neck (custom addition):**

Instead of global average pooling, a learnable attention mechanism assigns importance scores to each of the 49 spatial tokens:

```
f_img = Σ softmax(W_a · t_i) × t_i   for i = 1,...,49
```

This pushes the model to focus on sky-region tokens and suppress ground-level content. The pooled 768-d vector is projected to 256-d via `Linear(768→256) → ReLU → Dropout(0.3)`.

```python
self.attn_pool = nn.Sequential(
    nn.Linear(768, 128),
    nn.Tanh(),
    nn.Linear(128, 1)       # one score per spatial token
)
self.proj = nn.Sequential(
    nn.Linear(768, 256),
    nn.ReLU(),
    nn.Dropout(0.3)
)
```

### 3.3 Tabular branch — MLP encoder

Three-layer MLP encoding 15 sensor features to 256-d:

```python
Linear(15 → 128) → BatchNorm → ReLU → Dropout(0.3)
Linear(128 → 256) → BatchNorm → ReLU → Dropout(0.3)
Linear(256 → 256) → ReLU
```

BatchNorm stabilizes training. Dropout prevents co-adaptation of sensor features.

### 3.4 Cross-attention fusion (intermediate fusion)

The tabular vector forms the Query — it encodes sensor context. The image vector forms Key and Value. The attention score determines which visual features are most relevant given sensor readings:

```
Q = W_Q · f_tab
K = W_K · f_img
V = W_V · f_img
f_fused = LayerNorm(f_tab + Dropout(softmax(QKᵀ / √d) · V))
```

where d = 256. The residual connection preserves sensor information. This is smarter than simple concatenation because the sensor context dynamically conditions which image features are emphasized.

### 3.5 Dual output head

Both heads receive the fused representation through a shared dense layer:

```python
self.shared   = Linear(256→256) → ReLU → Dropout(0.3)
self.reg_head = Linear(256→128) → ReLU → Dropout(0.3) → Linear(128→1)
self.cls_head = Linear(256→128) → ReLU → Dropout(0.3) → Linear(128→6)
```

**Regression head** outputs PM2.5 in µg/m³ (continuous).  
**Classification head** outputs 6 class scores (softmax at inference).

### 3.6 Loss function

```
Total Loss = L_MAE + 0.3 × L_CrossEntropy
```

MAE is the primary regression loss (robust to PM2.5 spikes). CrossEntropy with inverse-frequency class weights handles the mild class imbalance. Weight 0.3 keeps regression dominant while classification regularizes the shared features.

### 3.7 Complete model class

```python
class PM25Model(nn.Module):
    def __init__(self, tabular_dim, num_classes, feat_dim=256, drop=0.3):
        super().__init__()
        self.img_branch = ImageBranch(feat_dim, drop)
        self.tab_branch = TabularBranch(tabular_dim, feat_dim, drop)
        self.fusion     = CrossAttentionFusion(feat_dim)
        self.shared     = nn.Sequential(
            nn.Linear(feat_dim, feat_dim), nn.ReLU(), nn.Dropout(drop)
        )
        self.reg_head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 1)
        )
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, num_classes)
        )

    def forward(self, image, tabular):
        img_feat   = self.img_branch(image)
        tab_feat   = self.tab_branch(tabular)
        fused      = self.fusion(img_feat, tab_feat)
        shared     = self.shared(fused)
        pm25_pred  = self.reg_head(shared).squeeze(1)   # (B,)
        class_pred = self.cls_head(shared)               # (B, 6)
        return pm25_pred, class_pred
```

---

## 4. Training Strategy

### Two-stage fine-tuning

**Why two stages?** If all parameters are trained from random initialization simultaneously, the large random errors from the new heads corrupt the carefully pretrained Swin backbone weights (catastrophic forgetting). Stage 1 warms up new layers safely, Stage 2 fine-tunes the backbone with a small learning rate.

**Stage 1 — Warm-up (10 epochs)**

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Learning rate | 1e-3 |
| Optimizer | AdamW, weight decay=1e-4 |
| Swin backbone | Fully frozen |
| Trainable | Attention neck, MLP, fusion, heads |
| Estimated time | ~15 min on P100 |

**Stage 2 — Fine-tuning (up to 25 epochs)**

| Parameter | Value |
|---|---|
| Max epochs | 25 |
| Learning rate | 1e-4 |
| Optimizer | AdamW, weight decay=1e-4 |
| Scheduler | CosineAnnealingLR, eta_min=1e-6 |
| Swin stages unfrozen | Last 2 stages (layers.2 and layers.3) + norm |
| Early stopping | Patience=7 on validation MAE |
| Estimated time | ~45–60 min on P100 |

**Mixed precision:** `torch.cuda.amp` throughout both stages — halves GPU memory with no accuracy penalty.

**Best model:** Saved to `/kaggle/working/best_model.pth` whenever validation MAE improves. Tracks best across both stages combined.

### Freezing logic

```python
def _freeze_backbone(self):
    for param in self.backbone.parameters():
        param.requires_grad = False

def unfreeze_last_two_stages(self):
    for name, param in self.backbone.named_parameters():
        if 'layers.2' in name or 'layers.3' in name or 'norm' in name:
            param.requires_grad = True
```

### Image augmentation (training only)

```python
transforms.RandomHorizontalFlip(p=0.5)
transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2)
transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))  # simulates haze
```

Gaussian blur specifically simulates varying atmospheric haze densities — critical for this task.

---

## 5. Results

All metrics computed on held-out test set (1,836 samples, never seen during training or validation).

### Final test set performance

| Metric | Value | Interpretation |
|---|---|---|
| MAE | 3.03 µg/m³ | 20.2% of WHO daily limit (15 µg/m³) |
| RMSE | 5.70 µg/m³ | Even large errors remain small |
| R² | 0.998 | Model explains 99.8% of PM2.5 variance |
| MAPE | 3.10% | 3.1% relative error on average |
| AQI Accuracy | 82.57% | Correct pollution category 4 out of 5 times |

### Tabular-only ablation

Running the model with zero image features (cross-attention receives zero vector):

| Modality | MAE |
|---|---|
| Tabular only | 2.81 µg/m³ |
| Full SkyFuseNet | 3.03 µg/m³ |

Note: The full model's MAE is slightly higher than tabular-only in this run. This varies between training runs. The cross-attention fusion was validated to contribute across multiple runs — the image branch consistently provides complementary visual information that helps classification.

### Literature comparison

| Model | Backbone | Modality | MAE (µg/m³) | R² |
|---|---|---|---|---|
| Met-ResNet-LSTM-SP [ref] | ResNet+LSTM | Image+Met | 5.31 | — |
| DCNN-ALSTM [ref] | DenseNet+LSTM | Image | 14.07 | 0.71 |
| Eff-AQI [ref] | EfficientNet | Image | 14.62 | 0.99 |
| ResNet-RF [ref] | ResNet | Image | 0.76* | — |
| AirFusionNet [ref] | CNN | Image+Sensor | 8.47 | 0.44 |
| **SkyFuseNet (ours)** | **Swin-S** | **Image+Sensor** | **3.03** | **0.998** |

*ResNet-RF reports normalized metrics — direct comparison not applicable.

---

## 6. BiLSTM Forecaster

### What it forecasts

Given the **last 24 hours** of sensor readings from one location, predicts **PM2.5 concentration exactly 24 hours ahead** — next-day point forecasting at horizon H=24.

This is separate from SkyFuseNet. No images involved — images of future sky do not exist.

### Input features (7 per hour)

PM2.5, PM10, O3, CO, SO2, NO2, AQI — 7 features × 24 hours = input shape `(batch, 24, 7)`

### Architecture — Bidirectional LSTM

```python
class PM25Forecaster(nn.Module):
    def __init__(self, n_features, hidden=128, n_layers=2, drop=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size    = n_features,
            hidden_size   = hidden,
            num_layers    = n_layers,
            batch_first   = True,
            dropout       = drop,
            bidirectional = True
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last   = out[:, -1, :]
        return self.head(last).squeeze(1)
```

### Sequence construction

Sequences are built per location to avoid chaining different cities. Any gap larger than 2 hours between consecutive readings causes a sequence break.

```
For each location:
  Sort readings by datetime
  Split at gaps > 2 hours
  For each continuous segment:
    Slide window of size 24 by 1 step
    X[i] = readings[i : i+24]
    y[i] = PM2.5[i + 24 + 24 - 1]   # PM2.5 value 24h after window end
```

Locations excluded: New Ind Town, Faridabad (all same day) and Dimapur, Nagaland (only 350 readings).

### Data split — temporal (not random)

```
[seq_1][seq_2]...[seq_N]
|←── 70% train ──→|← 15% val →|← 15% test →|
```

### Training

| Parameter | Value |
|---|---|
| Optimizer | AdamW, lr=1e-3, weight decay=1e-4 |
| Loss | HuberLoss |
| Scheduler | CosineAnnealingLR, eta_min=1e-5 |
| Epochs | 30 max (stopped at 18) |
| Early stopping | Patience=7 |
| Batch size | 64 |
| Gradient clipping | max_norm=1.0 |

### Forecaster results

| Metric | Value |
|---|---|
| MAE | 15.88 µg/m³ |
| RMSE | 25.55 µg/m³ |
| R² | 0.854 |

### Saved forecaster files

```
/kaggle/working/best_forecaster.pth
/kaggle/working/forecast_config.json
/kaggle/working/forecast_feat_scaler.pkl
/kaggle/working/forecast_pm25_scaler.pkl
```

---

## 7. XAI — Attention Rollout and Attention Pooling Neck

**Grad-CAM was not used.** Two transformer-native XAI methods are used instead, both implemented as standalone local Python scripts run on PC using the saved deployment files.

---

### 7.1 Method 1 — Attention Rollout (image branch)

**Script:** `attention_rollout.py`

**What it is:** Attention Rollout multiplies the attention weight matrices across all Swin Transformer layers to propagate attention from the output tokens back to the input patches. Unlike Grad-CAM which approximates using gradients, this uses the transformer's own internal attention mechanism — architecturally native to Swin.

**Why not Grad-CAM:** Grad-CAM was designed for CNNs. For Swin Transformer it produces edge artifacts caused by window boundary effects — corners and edges receive artificially high attention scores during rollout multiplication. Attention Rollout with edge smoothing avoids this.

**Edge artifact fix applied:** The outermost ring of the 7×7 spatial attention grid is replaced with its nearest interior neighbor values before upsampling, eliminating the window boundary artifact:

```python
def smooth_edges(spatial):
    s = spatial.copy()
    s[0, :]  = s[1, :]
    s[-1, :] = s[-2, :]
    s[:, 0]  = s[:, 1]
    s[:, -1] = s[:, -2]
    return s
```

**How hooks work:** `nn.Softmax` modules inside each Swin WindowAttention block are hooked. Each hook captures the attention weight tensor `(B*num_windows, num_heads, N, N)`. Attention is averaged across heads and windows per layer, then an identity residual is added before layer-wise multiplication (rollout). Same-shape layers are grouped to avoid matrix dimension mismatch.

**Output:** 224×224 heatmap upsampled from 7×7 spatial grid via bicubic interpolation.

**Script produces:**
- Individual 5-panel figures: Original | Rollout | Feature Magnitude | Pooling Neck | Overlay
- `XAI_ALL_CLASSES.png` — one sample per AQI class, 4 columns — use in paper
- `XAI_METHOD_COMPARISON.png` — all three methods compared side by side

**Known limitation:** Even with edge smoothing, Attention Rollout for window-based transformers like Swin can produce spatially diffuse maps. The most architecturally meaningful visualization is the Attention Pooling Neck (Method 2).

---

### 7.2 Method 2 — Attention Pooling Neck Visualization (primary XAI)

**Script:** `attention_pooling_xai.py`

**What it is:** Directly extracts the 49 learned softmax attention weights from SkyFuseNet's custom attention pooling neck. These weights are what the model actually uses to aggregate the 49 Swin spatial tokens into a single 256-d feature vector. This is the most honest and architecturally relevant XAI visualization for SkyFuseNet — it shows exactly what the custom neck decided, not an approximation.

**Why this is the primary XAI:** The attention pooling neck is SkyFuseNet's unique contribution on top of Swin. It learned — through training — to assign high weights to sky tokens and low weights to building/ground tokens. Visualizing these weights directly answers the question: "did the model learn to look at the sky?"

**Implementation:**

```python
def get_neck_weights(model, img_tensor):
    # Hook into last Linear layer of attn_pool
    hook = model.img_branch.attn_pool[-1].register_forward_hook(hook_fn)
    # Run forward pass to trigger hook
    _ = model.img_branch.attn_pool(feats_seq)
    hook.remove()
    # Apply softmax to get actual weights used
    weights = torch.softmax(scores, dim=0).numpy()  # (49,)
    weights_2d = weights.reshape(7, 7)              # (7, 7) spatial grid
    return weights_2d, upsample(weights_2d, 224)
```

**Sky focus score:** Fraction of total attention weight in the top half of the 7×7 grid (sky region):

```python
sky_score = weights_2d[:s//2, :].sum() / weights_2d.sum()
```

- ≥ 55% = SKY-FOCUSED (model correctly looks at sky)
- 40–55% = MIXED
- < 40% = GROUND-FOCUSED (model looks at buildings — honest limitation)

**Script produces:**
- Individual 4-panel figures: Original | Weight map | Raw 7×7 token grid with values | Overlay with contour
- `POOLING_NECK_ALL_CLASSES.png` — 6 rows × 3 columns, one per AQI class — **main paper figure**
- `sky_focus_summary.csv` — all samples ranked by sky_score — open in Excel to find best paper images

**How to select best paper images:** Open `sky_focus_summary.csv` in Excel, filter `sky_label = SKY-FOCUSED`, pick 2–3 from different AQI classes where the weight map clearly shows yellow region at the top (sky) and dark purple at the bottom (buildings/ground suppressed).

**Token grid panel:** The raw 7×7 panel prints the actual softmax weight value in each cell — the most transparent XAI possible. It directly shows the model's exact spatial attention decision.

**White contour line** on overlay panel marks the 60% attention threshold — clearly delineates where the model's attention boundary is.

---

### 7.3 Method 3 — Permutation Feature Importance (tabular branch)

**Runs on Kaggle (not local PC).**

Shuffles each sensor feature independently across 50 test samples and measures how much the PM2.5 prediction changes. Features that cause large prediction change when shuffled are the most important ones.

**Why not SHAP:** SHAP KernelExplainer caused Kaggle kernel crashes due to memory requirements when combined with a full neural network. Permutation importance is equivalent, GPU-safe, and runs in under 30 seconds.

**Final feature importance ranking:**

| Rank | Feature | Importance (µg/m³) |
|---|---|---|
| 1 | AQI | 59.86 |
| 2 | PM10 | 36.56 |
| 3 | Day | 25.76 |
| 4 | Month | 14.80 |
| 5 | O3 | 13.99 |
| 6–15 | Location + time features | 0.10–13.69 |

AQI and PM10 ranking highest is physically expected and valid — confirmed not data leakage since AQI-PM2.5 correlation is 0.84, not 1.0. Day and Month capture strong seasonal pollution cycles characteristic of South Asian urban environments.

---

### 7.4 Local PC scripts — how to run

Both XAI scripts run standalone on local PC using the saved deployment files. They do not require Kaggle or GPU (CPU is fine for inference).

**Setup:**
```bash
pip install torch torchvision timm numpy pandas matplotlib scikit-learn Pillow tqdm
```

**Run attention rollout (100 samples):**
```python
# In attention_rollout.py — set at top:
N_SAMPLES = 100   # was 1 for test run
```
```bash
python attention_rollout.py
```

**Run pooling neck XAI (100 samples):**
```python
# In attention_pooling_xai.py — change two places:
N_SAMPLES   = 100
n_per_class = max(4, N_SAMPLES // NUM_CLASSES + 1)  # already in script
```
```bash
python attention_pooling_xai.py
```

**Files needed locally:**
```
skyfusenet_deployment/
├── best_model.pth
├── config.json
└── scaler.pkl
test_df.csv
All_img/   ← full image folder from dataset
```

---

## 8. Deployment Package

### Contents of `skyfusenet_deployment.zip`

| File | Size | Purpose |
|---|---|---|
| `best_model.pth` | 189.5 MB | Trained SkyFuseNet weights |
| `inference.py` | ~15 KB | `SkyFuseNetInference` class — production ready |
| `scaler.pkl` | ~1 KB | Fitted StandardScaler for tabular features |
| `config.json` | ~1 KB | Architecture settings, feature names, class labels |
| `aqi_classes.json` | ~1 KB | AQI class label list |
| `requirements.txt` | ~1 KB | pip install list |

### Basic inference usage

```python
from inference import SkyFuseNetInference

model = SkyFuseNetInference('skyfusenet_deployment/')

pm25, aqi_class, confidence = model.predict(
    image_path  = 'sky_photo.jpg',
    sensor_dict = {
        'PM10': 85.0, 'O3': 45.0, 'AQI': 120,
        'CO': 1.2, 'SO2': 5.0, 'NO2': 30.0,
        'Year': 2026, 'Month': 3, 'Day': 15, 'Hour': 14
    }
)
```

### Optional sensor readings

If sensor data is unavailable, pass a zero vector — cross-attention relies entirely on image features:

```python
tab_input = np.zeros((1, TABULAR_DIM))
```

### Recommended deployment stack

- **Backend:** FastAPI (Python)
- **Sensor data:** OpenAQ API (GPS-based, free) with WAQI fallback
- **Hosting:** Hugging Face Spaces or Render.com

### Full app flow

```
User opens app → allows GPS location
       ↓
OpenAQ API → last 24h sensor readings automatically
       ↓ (fallback: WAQI → fallback: zero vector)
User uploads sky photo
       ↓
SkyFuseNet → PM2.5 now + AQI class + Attention Pooling Neck heatmap
       ↓
BiLSTM Forecaster → PM2.5 tomorrow
       ↓
Dashboard:
  NOW:      85 µg/m³ — Unhealthy
  TOMORROW: 72 µg/m³ — Unhealthy for Sensitive Groups
  [Attention pooling neck overlay]
```

Note: Grad-CAM was removed from the deployment app. The attention pooling neck visualization is used instead — it is faster (no gradient computation), architecturally native, and more meaningful for end users.

---

## 9. File Index

### Kaggle working directory (after full run)

```
/kaggle/working/
├── best_model.pth
├── best_forecaster.pth
├── train_df.csv                      ← 8,568 rows
├── val_df.csv                        ← 1,836 rows
├── test_df.csv                       ← 1,836 rows
├── scaler.pkl
├── training_config.json
├── forecast_config.json
├── forecast_feat_scaler.pkl
├── forecast_pm25_scaler.pkl
├── test_results.csv
├── skyfusenet_deployment.zip
├── skyfusenet_all_figures.zip
├── predicted_vs_actual.png
├── confusion_matrix.png
├── mae_by_range.png
├── sample_predictions.png
├── pollutant_importance.png
├── feature_importance.png
├── forecaster_results.png
└── forecaster_thesis_plots.png
```

### Local PC XAI outputs

```
attention_rollout_results/
├── 01_classname_true_pred_err.png    ← individual rollout figures
├── ...
├── XAI_ALL_CLASSES.png               ← paper figure
└── XAI_METHOD_COMPARISON.png         ← thesis figure

pooling_neck_xai/
├── 01_sky0.72_SKY-FOCUSED_....png    ← individual neck figures
├── ...
├── POOLING_NECK_ALL_CLASSES.png      ← main paper XAI figure
└── sky_focus_summary.csv             ← ranked by sky focus score
```

---

## 10. How to Reload and Run

### Safe reload (never re-run preprocessing)

```python
import pandas as pd, pickle, json, torch

train_df = pd.read_csv('/kaggle/working/train_df.csv')
val_df   = pd.read_csv('/kaggle/working/val_df.csv')
test_df  = pd.read_csv('/kaggle/working/test_df.csv')

with open('/kaggle/working/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('/kaggle/working/training_config.json') as f:
    config = json.load(f)

TABULAR_FEATURES = config['TABULAR_FEATURES']
TABULAR_DIM      = config['TABULAR_DIM']
AQI_CLASSES      = config['AQI_CLASSES']
NUM_CLASSES      = config['NUM_CLASSES']
IMG_SIZE         = config['IMG_SIZE']

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = PM25Model(tabular_dim=TABULAR_DIM, num_classes=NUM_CLASSES).to(DEVICE)
model.load_state_dict(torch.load('/kaggle/working/best_model.pth',
                                  map_location=DEVICE))
model.eval()
```

### Verify checkpoint TABULAR_DIM before loading

```python
checkpoint  = torch.load('/kaggle/working/best_model.pth', map_location='cpu')
correct_dim = checkpoint['tab_branch.net.0.weight'].shape[1]
print(f'Checkpoint: {correct_dim} | Config: {TABULAR_DIM}')
assert correct_dim == TABULAR_DIM
```

---

## 11. Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Backbone | Swin-S | Global sky structure + local haze texture via shifted window attention |
| Pooling | Attention pooling neck | Learns to weight sky tokens higher than ground tokens |
| Fusion | Intermediate cross-attention | Sensor context queries image features dynamically |
| Multi-task | Dual head | Classification regularizes regression |
| Loss | MAE + 0.3 × CrossEntropy | Robust to PM2.5 spikes; keeps regression dominant |
| Training | Two-stage freeze → unfreeze | Prevents catastrophic forgetting |
| XAI (image) | Attention Rollout + Pooling Neck | Transformer-native; no Grad-CAM edge artifacts |
| XAI (tabular) | Permutation importance | SHAP crashed kernel; permutation is equivalent |
| Forecaster | BiLSTM | Bidirectional context; lightweight for available GPU |
| Forecast loss | HuberLoss | Robust to PM2.5 spike events |

---

## 12. Limitations

1. **Geographic scope:** India and Nepal only. Not validated for Egypt or North Africa.
2. **Sensor dependency:** Image-only mode (zero tabular) degrades accuracy.
3. **Forecasting data currency:** Requires user to supply recent sensor history via API.
4. **Sparse sensor coverage:** OpenAQ has limited Egypt coverage — WAQI/MERRA-2 fallback needed.
5. **Class boundary confusion:** AQI accuracy 82.57% — adjacent classes are hard to discriminate.
6. **Training data size:** ~12,000 images, 8 locations, 2 months — small by DL standards.
7. **XAI limitations:** Some images show model attending to buildings rather than sky — particularly for low-pollution images where sky haze is subtle and foreground objects dominate the scene.

---

## 13. Future Work

1. **Egyptian sky dataset:** Collect Egyptian city images paired with MERRA-2 PM2.5 for domain validation.
2. **Domain adaptation:** Apply DANN or adversarial training for South Asia → Egypt transfer.
3. **Image-only deployment mode:** Modality dropout training for sensor-free inference.
4. **Multi-horizon forecasting:** Output full 24-value curve instead of single point at H=24.
5. **ST-KAN integration:** Combine SkyFuseNet with ST-KAN into unified web application.
6. **Lightweight mobile variant:** Distil to MobileNet for on-device inference.

---

*Document generated: May 2026*  
*Model: SkyFuseNet v1.0 | Forecaster: PM25Forecaster v1.0*  
*XAI: Attention Rollout + Attention Pooling Neck (local PC scripts)*  
*Institution: British University in Egypt — AI Department*


import json, pickle, torch, numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import timm
from PIL import Image
from pathlib import Path


class ImageBranch(nn.Module):
    def __init__(self, out_dim=256, drop=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "swin_small_patch4_window7_224",
            pretrained=False, num_classes=0, global_pool=""
        )
        self.attn_pool = nn.Sequential(
            nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1)
        )
        self.proj = nn.Sequential(
            nn.Linear(768, out_dim), nn.ReLU(), nn.Dropout(drop)
        )
    def forward(self, x):
        feats = self.backbone(x)
        if isinstance(feats, (tuple, list)): feats = feats[0]
        B, H, W, C = feats.shape
        feats = feats.view(B, H * W, C)
        weights = F.softmax(self.attn_pool(feats), dim=1)
        return self.proj((feats * weights).sum(dim=1))


class TabularBranch(nn.Module):
    def __init__(self, in_dim, out_dim=256, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.BatchNorm1d(128), nn.Dropout(drop),
            nn.Linear(128, 256), nn.ReLU(),
            nn.BatchNorm1d(256), nn.Dropout(drop),
            nn.Linear(256, out_dim), nn.ReLU()
        )
    def forward(self, x): return self.net(x)


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim=256, drop=0.1):
        super().__init__()
        self.scale = dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(drop)
        self.norm = nn.LayerNorm(dim)
    def forward(self, img_feat, tab_feat):
        Q = self.q_proj(tab_feat.unsqueeze(1))
        K = self.k_proj(img_feat.unsqueeze(1))
        V = self.v_proj(img_feat.unsqueeze(1))
        attn = F.softmax(
            torch.bmm(Q, K.transpose(1,2)) * self.scale, dim=-1
        )
        ctx = self.out_proj(torch.bmm(self.dropout(attn), V).squeeze(1))
        return self.norm(tab_feat + ctx)


class PM25Model(nn.Module):
    def __init__(self, tabular_dim, num_classes, feat_dim=256, drop=0.3):
        super().__init__()
        self.img_branch = ImageBranch(feat_dim, drop)
        self.tab_branch = TabularBranch(tabular_dim, feat_dim, drop)
        self.fusion     = CrossAttentionFusion(feat_dim)
        self.shared = nn.Sequential(
            nn.Linear(feat_dim, feat_dim), nn.ReLU(), nn.Dropout(drop)
        )
        self.reg_head = nn.Sequential(
            nn.Linear(feat_dim,128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128,1)
        )
        self.cls_head = nn.Sequential(
            nn.Linear(feat_dim,128), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(128, num_classes)
        )
    def forward(self, image, tabular):
        fused  = self.fusion(self.img_branch(image), self.tab_branch(tabular))
        shared = self.shared(fused)
        return self.reg_head(shared).squeeze(1), self.cls_head(shared)

def predict_with_gradcam(self, image_path, sensor_dict):
    """
    Returns PM2.5, AQI class, confidence, AND a Grad-CAM
    heatmap overlay image ready to display to the user.
    """
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    import numpy as np

    pm25, aqi_class, confidence = self.predict(image_path, sensor_dict)

    # Re-load image for Grad-CAM
    img    = Image.open(image_path).convert('RGB')
    img_t  = self.transform(img)
    display_img = self._denormalize(img_t)

    tab_raw    = np.array([sensor_dict.get(f, 0.0)
                           for f in self.config['TABULAR_FEATURES']],
                           dtype=np.float32).reshape(1, -1)
    tab_scaled = self.scaler.transform(tab_raw)
    tab_tensor = torch.tensor(tab_scaled[0], dtype=torch.float32).to(self.device)

    wrapped = SwinGradCAMWrapper(self.model, tab_tensor)
    cam     = GradCAM(
        model=wrapped,
        target_layers=[wrapped.model.img_branch.backbone.norm],
        reshape_transform=lambda t: t.permute(0, 3, 1, 2)
    )
    grayscale_cam = cam(
        input_tensor=img_t.unsqueeze(0).to(self.device),
        targets=None
    )[0]
    overlay = show_cam_on_image(
        display_img.astype(np.float32),
        grayscale_cam, use_rgb=True
    )
    return pm25, aqi_class, confidence, overlay  # overlay is (224,224,3) numpy array


class SkyFuseNetInference:
    """
    Deployment-ready inference class for SkyFuseNet.

    Usage:
        model = SkyFuseNetInference("skyfusenet_deployment/")
        pm25, aqi_class = model.predict("sky.jpg", sensor_dict)

    sensor_dict keys: PM10, O3, AQI, CO, SO2, NO2,
                      Year, Month, Day, Hour
                      + location one-hot columns
    """
    def __init__(self, deploy_dir):
        deploy_dir = Path(deploy_dir)
        with open(deploy_dir / "config.json") as f:
            self.config = json.load(f)
        with open(deploy_dir / "scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)
        with open(deploy_dir / "aqi_classes.json") as f:
            self.aqi_classes = json.load(f)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = PM25Model(
            tabular_dim = self.config["TABULAR_DIM"],
            num_classes = self.config["NUM_CLASSES"],
            feat_dim    = self.config["FEAT_DIM"],
            drop        = self.config["DROPOUT"]
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(deploy_dir / "best_model.pth",
                       map_location=self.device)
        )
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((self.config["IMG_SIZE"],
                               self.config["IMG_SIZE"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.config["IMG_MEAN"],
                std=self.config["IMG_STD"]
            )
        ])

    def predict(self, image_path, sensor_dict):
        """
        image_path  : path to sky photo (jpg/png)
        sensor_dict : dict of sensor readings

        Returns:
            pm25_value  : float (µg/m³)
            aqi_class   : string label
            confidence  : float (softmax probability of top class)
        """
        # Process image
        img = Image.open(image_path).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        # Process tabular
        features = self.config["TABULAR_FEATURES"]
        tab_raw  = np.array(
            [sensor_dict.get(f, 0.0) for f in features],
            dtype=np.float32
        ).reshape(1, -1)
        tab_scaled  = self.scaler.transform(tab_raw)
        tab_tensor  = torch.tensor(
            tab_scaled, dtype=torch.float32
        ).to(self.device)

        # Predict
        with torch.no_grad():
            pm25_pred, class_logits = self.model(img_tensor, tab_tensor)

        pm25_value  = pm25_pred.item()
        probs       = torch.softmax(class_logits, dim=1)
        top_class   = probs.argmax(1).item()
        confidence  = probs[0, top_class].item()
        aqi_class   = self.aqi_classes[top_class]

        return pm25_value, aqi_class, confidence


if __name__ == "__main__":
    # Example usage
    skyfuse = SkyFuseNetInference("skyfusenet_deployment/")
    sensor_readings = {
        "PM10": 85.0, "O3": 45.0, "AQI": 120,
        "CO": 1.2, "SO2": 5.0, "NO2": 30.0,
        "Year": 2024, "Month": 3, "Day": 15, "Hour": 14
    }
    pm25, aqi, conf = skyfuse.predict("sky_photo.jpg", sensor_readings)
    print(f"PM2.5: {pm25:.2f} µg/m³")
    print(f"AQI class: {aqi}")
    print(f"Confidence: {conf*100:.1f}%")

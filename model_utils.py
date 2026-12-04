import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 512
DEVICE = torch.device("cpu")

def extract_fov_mask(image_rgb: np.ndarray, threshold: int = 10) -> np.ndarray:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask

def crop_fundus_borders(image_rgb: np.ndarray, threshold: int = 10):
    fov = extract_fov_mask(image_rgb, threshold=threshold)
    coords = np.argwhere(fov > 0)
    if coords.size == 0:
        return image_rgb
    y1, x1 = coords.min(axis=0)
    y2, x2 = coords.max(axis=0) + 1
    return image_rgb[y1:y2, x1:x2]

def apply_clahe_fundus(image_rgb: np.ndarray, clip_limit: float = 2.0, grid=(8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    merged = cv2.merge([clahe.apply(l_ch), a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

def preprocess_retinal_image(image_rgb: np.ndarray, img_size: int = IMG_SIZE):
    cropped_img = crop_fundus_borders(image_rgb)
    resized_rgb = cv2.resize(cropped_img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    enhanced_rgb = apply_clahe_fundus(resized_rgb, clip_limit=2.0, grid=(8, 8))
    fov_mask = extract_fov_mask(resized_rgb)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fov_mask = cv2.erode(fov_mask, erode_k, iterations=1)
    return resized_rgb, enhanced_rgb, fov_mask

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

class AttentionGate(nn.Module):
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(gate_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.w_x = nn.Sequential(nn.Conv2d(skip_ch, inter_ch, 1, bias=False), nn.BatchNorm2d(inter_ch))
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1, bias=True), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        return x * self.psi(self.relu(g1 + x1))

class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, base_ch=32):
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4, dropout=0.1)
        self.bottleneck = DoubleConv(c4, c5, dropout=0.2)

        self.pool = nn.MaxPool2d(2)

        self.up4 = nn.ConvTranspose2d(c5, c4, 2, stride=2)
        self.att4 = AttentionGate(c4, c4, c4 // 2)
        self.dec4 = DoubleConv(c5, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.att3 = AttentionGate(c3, c3, c3 // 2)
        self.dec3 = DoubleConv(c4, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.att2 = AttentionGate(c2, c2, c2 // 2)
        self.dec2 = DoubleConv(c3, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.att1 = AttentionGate(c1, c1, c1 // 2)
        self.dec1 = DoubleConv(c2, c1)

        self.final_conv = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        x4 = self.att4(g=d4, x=e4)
        d4 = self.dec4(torch.cat([x4, d4], dim=1))

        d3 = self.up3(d4)
        x3 = self.att3(g=d3, x=e3)
        d3 = self.dec3(torch.cat([x3, d3], dim=1))

        d2 = self.up2(d3)
        x2 = self.att2(g=d2, x=e2)
        d2 = self.dec2(torch.cat([x2, d2], dim=1))

        d1 = self.up1(d2)
        x1 = self.att1(g=d1, x=e1)
        d1 = self.dec1(torch.cat([x1, d1], dim=1))

        return self.final_conv(d1)

def load_trained_model(weights_path="hemorrhage_unet.pth"):
    model = AttentionUNet()
    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt)
    model.eval()
    return model

def localize_hemorrhages(image_rgb: np.ndarray, model_obj, threshold: float = 0.5, min_area_px: int = 20):
    resized, enhanced, fov_mask = preprocess_retinal_image(image_rgb, img_size=IMG_SIZE)
    x = torch.from_numpy(np.transpose(enhanced.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob_map = torch.sigmoid(model_obj(x)).squeeze().cpu().numpy()

    masked_prob = prob_map * fov_mask
    binary_mask = (masked_prob >= threshold).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(clean_mask)

    lesions = []
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area_px:
            clean_mask[labels == cid] = 0
            continue
        comp = labels == cid
        conf = float(masked_prob[comp].mean()) if comp.any() else 0.0
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        w0 = int(stats[cid, cv2.CC_STAT_WIDTH])
        h0 = int(stats[cid, cv2.CC_STAT_HEIGHT])
        size_cat = "Punctate / Dot" if area < 50 else ("Flame / Blot" if area < 200 else "Preretinal / Large")
        lesions.append({
            "ID": len(lesions) + 1,
            "Type": size_cat,
            "Confidence": round(conf, 3),
            "Area (px)": area,
            "BBox [x, y, w, h]": str([x0, y0, w0, h0]),
        })

    heat_rgb = cv2.cvtColor(cv2.applyColorMap(np.clip(masked_prob * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    w_blend = np.clip(masked_prob, 0, 1)[..., None] * 0.45
    heatmap = np.clip(resized * (1 - w_blend) + heat_rgb * w_blend, 0, 255).astype(np.uint8)

    overlay = resized.copy()
    red = np.zeros_like(overlay)
    red[:, :, 0], red[:, :, 1], red[:, :, 2] = 230, 35, 60
    m_bool = clean_mask > 0
    overlay[m_bool] = (0.55 * overlay[m_bool] + 0.45 * red[m_bool]).astype(np.uint8)

    cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 255, 160), 1)

    for les in lesions:
        x0, y0, w0, h0 = eval(les["BBox [x, y, w, h]"])
        cv2.rectangle(overlay, (max(0, x0 - 3), max(0, y0 - 3)), (min(IMG_SIZE - 1, x0 + w0 + 3), min(IMG_SIZE - 1, y0 + h0 + 3)), (255, 220, 40), 1)
        cv2.putText(overlay, f"H{les['ID']} ({les['Confidence']:.2f})", (max(0, x0 - 3), max(12, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 240, 120), 1, cv2.LINE_AA)

    affected_pct = round((int(clean_mask.sum()) / max(int((fov_mask > 0).sum()), 1)) * 100.0, 3)
    summary = {
        "lesion_count": len(lesions),
        "affected_retinal_area_pct": affected_pct,
    }

    return resized, enhanced, heatmap, overlay, lesions, summary

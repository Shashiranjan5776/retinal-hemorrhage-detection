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


def crop_fundus_borders(image_rgb: np.ndarray, threshold: int = 10) -> np.ndarray:
    fov = extract_fov_mask(image_rgb, threshold=threshold)
    coords = np.argwhere(fov > 0)
    if coords.size == 0:
        return image_rgb
    y1, x1 = coords.min(axis=0)
    y2, x2 = coords.max(axis=0) + 1
    return image_rgb[y1:y2, x1:x2]


def apply_clahe_fundus(
    image_rgb: np.ndarray, clip_limit: float = 2.0, grid=(8, 8)
) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid)
    merged = cv2.merge([clahe.apply(l_ch), a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_retinal_image(image_rgb: np.ndarray, img_size: int = IMG_SIZE):
    cropped_img = crop_fundus_borders(image_rgb)
    resized_rgb = cv2.resize(
        cropped_img, (img_size, img_size), interpolation=cv2.INTER_AREA
    )
    enhanced_rgb = apply_clahe_fundus(resized_rgb, clip_limit=2.0, grid=(8, 8))
    fov_mask = extract_fov_mask(resized_rgb)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fov_mask = cv2.erode(fov_mask, erode_k, iterations=1)
    return resized_rgb, enhanced_rgb, fov_mask


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.conv(x), self.pool(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(
            x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2]
        )
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        c1, c2, c3, c4 = features
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c4, c4 * 2)
        self.up4 = nn.ConvTranspose2d(c4 * 2, c4, 2, stride=2)
        self.att4 = AttentionGate(c4, c4, c4 // 2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.att3 = AttentionGate(c3, c3, c3 // 2)
        self.dec3 = DoubleConv(c4, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.att2 = AttentionGate(c2, c2, c2 // 2)
        self.dec2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.att1 = AttentionGate(c1, c1, c1 // 2)
        self.dec1 = DoubleConv(c2, c1)
        self.head = nn.Conv2d(c1, out_channels, 1)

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
        return self.head(d1)


def load_trained_model(weights_path="hemorrhage_unet.pth"):
    model = AttentionUNet()
    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt)
        else:
            model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()
    return model


def localize_hemorrhages(
    image_rgb: np.ndarray,
    model: nn.Module,
    threshold: float = 0.5,
    min_area_px: int = 10,
):
    resized_rgb, enhanced_rgb, fov_mask = preprocess_retinal_image(image_rgb)
    fov_bool = (fov_mask > 0).astype(np.uint8)

    inp = enhanced_rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(inp, (2, 0, 1))).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)

    probs = probs * fov_bool
    binary_mask = ((probs >= threshold) & (fov_bool > 0)).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    filtered_mask = np.zeros_like(binary_mask)
    regions = []

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area_px:
            filtered_mask[labels == label_id] = 1
            x = int(stats[label_id, cv2.CC_STAT_LEFT])
            y = int(stats[label_id, cv2.CC_STAT_TOP])
            w = int(stats[label_id, cv2.CC_STAT_WIDTH])
            h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
            cx, cy = centroids[label_id]
            mean_prob = float(probs[labels == label_id].mean())
            regions.append(
                {
                    "id": len(regions) + 1,
                    "area_px": area,
                    "bbox": (x, y, w, h),
                    "centroid": (float(cx), float(cy)),
                    "mean_prob": mean_prob,
                }
            )

    heatmap_uint8 = np.clip(probs * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    heatmap_rgb = heatmap_rgb * fov_bool[..., None]

    overlay_rgb = resized_rgb.copy()
    red_layer = np.zeros_like(overlay_rgb)
    red_layer[:, :, 0] = 255
    mask_3ch = filtered_mask[..., None] > 0
    overlay_rgb = np.where(
        mask_3ch,
        cv2.addWeighted(overlay_rgb, 0.55, red_layer, 0.45, 0),
        overlay_rgb,
    )

    for reg in regions:
        x, y, w, h = reg["bbox"]
        cv2.rectangle(overlay_rgb, (x, y), (x + w, y + h), (255, 255, 0), 2)

    total_area_px = int(filtered_mask.sum())
    fov_area_px = max(int(fov_bool.sum()), 1)
    lesion_area_pct = float((total_area_px / fov_area_px) * 100.0)

    return {
        "resized_rgb": resized_rgb,
        "enhanced_rgb": enhanced_rgb,
        "prob_map": probs,
        "mask": filtered_mask,
        "overlay_rgb": overlay_rgb,
        "heatmap_rgb": heatmap_rgb,
        "lesion_count": len(regions),
        "total_area_px": total_area_px,
        "lesion_area_pct": lesion_area_pct,
        "regions": regions,
    }

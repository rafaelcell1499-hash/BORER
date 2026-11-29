"""Restauración local con OpenCV (no necesita internet ni API)."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LocalOptions:
    scratches: bool = True
    scratch_sens: int = 50     # 0-100
    denoise: int = 30          # 0-100
    contrast: bool = True
    color: bool = True
    sharpen: int = 40          # 0-100
    upscale: bool = False      # x2


def _scale(img) -> float:
    return max(1.0, max(img.shape[:2]) / 1600.0)


# --------------------------------------------------------------- rayones
def detect_scratch_mask(bgr: np.ndarray, sens: int) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)
    s = _scale(bgr)
    k = int(round(5 * s))
    k += 1 - (k % 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    d = cv2.max(top, black).astype(np.float32)

    thr = float(np.clip(d.mean() + (3.5 - 2.0 * sens / 100.0) * d.std(), 18, 90))
    min_len = 15 * s
    dust_area = 40 * s * s
    allow_dust = sens >= 60
    max_cover = 0.04          # seguridad: nunca tocar más del 4 % de la imagen

    for _ in range(6):
        binary = (d > thr).astype(np.uint8)
        n, labels, stats, _c = cv2.connectedComponentsWithStats(binary, connectivity=8)
        w, h, area = stats[:, 2], stats[:, 3], stats[:, 4]
        longest = np.maximum(w, h)
        fill = area / (w * h + 1e-6)
        keep = ((longest >= min_len) & (fill < 0.55)) | (allow_dust & (area <= dust_area) & (area >= 3))
        keep[0] = False
        mask = keep[labels].astype(np.uint8) * 255
        if mask.mean() / 255.0 <= max_cover:
            break
        thr *= 1.25
    else:
        mask[:] = 0

    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1 if s < 2 else 2)
    return mask


def remove_scratches(bgr: np.ndarray, sens: int) -> np.ndarray:
    mask = detect_scratch_mask(bgr, sens)
    if mask.max() == 0:
        return bgr
    radius = 3 if _scale(bgr) < 2 else 5
    return cv2.inpaint(bgr, mask, radius, cv2.INPAINT_TELEA)


# --------------------------------------------------------------- ruido
def denoise(bgr: np.ndarray, amount: int) -> np.ndarray:
    if amount <= 0:
        return bgr
    h = 2.0 + 8.0 * amount / 100.0
    big = max(bgr.shape[:2]) > 2500
    return cv2.fastNlMeansDenoisingColored(bgr, None, h, h * 0.8, 7, 15 if big else 21)


# --------------------------------------------------------------- tono/color
def enhance_tone(bgr: np.ndarray, contrast: bool, color: bool) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    if contrast:
        Lf = L.astype(np.float32)
        lo, hi = np.percentile(Lf, (0.5, 99.5))
        if hi - lo > 30:
            stretched = np.clip((Lf - lo) * 255.0 / (hi - lo), 0, 255)
            Lf = 0.6 * stretched + 0.4 * Lf
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        Lc = clahe.apply(np.clip(Lf, 0, 255).astype(np.uint8)).astype(np.float32)
        L = np.clip(0.55 * Lc + 0.45 * Lf, 0, 255).astype(np.uint8)
    if color:
        sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].mean()
        if sat >= 25:                                   # foto a color (no B/N ni sepia)
            af, bf = a.astype(np.float32), b.astype(np.float32)
            af -= (af.mean() - 128.0) * 0.35            # corrige dominante suavemente
            bf -= (bf.mean() - 128.0) * 0.35
            af = 128 + (af - 128) * 1.08                # recupera algo de color desvanecido
            bf = 128 + (bf - 128) * 1.08
            a = np.clip(af, 0, 255).astype(np.uint8)
            b = np.clip(bf, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------- nitidez
def sharpen(bgr: np.ndarray, amount: int) -> np.ndarray:
    if amount <= 0:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    Lf = L.astype(np.float32)
    blur = cv2.GaussianBlur(Lf, (0, 0), 1.2 * _scale(bgr))
    diff = Lf - blur
    diff[np.abs(diff) < 3] = 0                      # no amplifica el grano
    Lf = np.clip(Lf + diff * (amount / 100.0) * 1.2, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([Lf, a, b]), cv2.COLOR_LAB2BGR)


# --------------------------------------------------------------- pipeline
def run_local(bgr: np.ndarray, o: LocalOptions, cb=lambda f, t: None) -> np.ndarray:
    img = bgr
    if o.scratches:
        cb(0.05, "Quitando rayones y polvo…")
        img = remove_scratches(img, o.scratch_sens)
    if o.denoise > 0:
        cb(0.20, "Reduciendo ruido…")
        img = denoise(img, o.denoise)
    if o.contrast or o.color:
        cb(0.35, "Recuperando contraste y color…")
        img = enhance_tone(img, o.contrast, o.color)
    if o.upscale:
        cb(0.42, "Ampliando x2…")
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    if o.sharpen > 0:
        cb(0.48, "Mejorando nitidez…")
        img = sharpen(img, o.sharpen)
    return img

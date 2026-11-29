"""Prueba rápida: genera una foto sintética con rayones y ejecuta el motor local."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from restorer import local, pipeline

rng = np.random.default_rng(0)
img = np.zeros((600, 800, 3), np.uint8)
img[:] = (170, 150, 130)
cv2.circle(img, (400, 300), 120, (90, 120, 180), -1)
cv2.rectangle(img, (100, 100), (250, 250), (60, 160, 90), -1)
noisy = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
cv2.line(noisy, (50, 20), (700, 580), (240, 240, 240), 2)
cv2.line(noisy, (600, 10), (620, 590), (20, 20, 20), 1)

opts = pipeline.Options(local=local.LocalOptions(upscale=True), use_ai=False)
out = pipeline.run(noisy, opts)
assert out.shape == (1200, 1600, 3), out.shape
assert out.dtype == np.uint8
print("OK smoke test", out.shape)

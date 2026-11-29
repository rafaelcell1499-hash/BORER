"""Une la restauración local y (opcional) la IA."""
from dataclasses import dataclass

import cv2
import numpy as np

from . import ai, local


@dataclass
class Options:
    local: local.LocalOptions
    use_ai: bool = False
    provider: str = "gemini"
    model: str = ""
    api_key: str = ""
    ai_strength: int = 70      # 0-100: mezcla IA vs. resultado local


def run(bgr: np.ndarray, o: Options, cb=lambda f, t: None) -> np.ndarray:
    base = local.run_local(bgr, o.local, cb)
    if not o.use_ai:
        cb(1.0, "Listo")
        return base
    cb(0.55, "Enviando a la IA (puede tardar hasta un minuto)…")
    ai_img = ai.restore(base, o.provider, o.api_key, o.model)
    cb(0.92, "Mezclando resultado…")
    s = o.ai_strength / 100.0
    out = cv2.addWeighted(ai_img, s, base, 1.0 - s, 0)
    cb(1.0, "Listo")
    return out

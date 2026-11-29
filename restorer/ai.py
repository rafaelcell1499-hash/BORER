"""Restauración con IA vía API (Gemini u OpenAI). Se usa API key, no cuenta."""
import base64
import io

import cv2
import numpy as np
import requests
from PIL import Image

PROMPT = (
    "Restore this old photograph. Remove scratches, dust, creases, stains, tears and noise. "
    "Improve sharpness, clarity and fine detail, and subtly recover faded contrast and colors. "
    "STRICTLY preserve the identity, faces, facial features, expressions, apparent age, hair, "
    "clothing, pose, composition, background and objects exactly as they are in the original. "
    "Do not add, remove, move or invent any people, objects, text or elements. "
    "Do not beautify or retouch faces. Do not change the aspect ratio or framing. "
    "If the photo is black and white or sepia, keep it black and white or sepia. "
    "Output only the restored image."
)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
OPENAI_URL = "https://api.openai.com/v1"
TIMEOUT = 240


class AIError(RuntimeError):
    pass


def _to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _from_pil(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _encode(img: Image.Image, fmt: str, max_side: int) -> bytes:
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, "JPEG", quality=95)
    else:
        img.save(buf, "PNG")
    return buf.getvalue()


def _fit_to(result: Image.Image, w: int, h: int) -> Image.Image:
    """Ajusta el resultado al tamaño original recortando al centro si la proporción cambió."""
    rw, rh = result.size
    target = w / h
    cur = rw / rh
    if abs(cur - target) / target > 0.02:
        if cur > target:
            nw = int(rh * target)
            x = (rw - nw) // 2
            result = result.crop((x, 0, x + nw, rh))
        else:
            nh = int(rw / target)
            y = (rh - nh) // 2
            result = result.crop((0, y, rw, y + nh))
    return result.resize((w, h), Image.LANCZOS)


def _err(resp: requests.Response) -> str:
    try:
        j = resp.json()
        msg = j.get("error", {}).get("message") or str(j)
    except Exception:
        msg = resp.text[:300]
    return f"HTTP {resp.status_code}: {msg}"


# ---------------------------------------------------------------- Gemini
def _gemini(img: Image.Image, key: str, model: str) -> Image.Image:
    data = base64.b64encode(_encode(img, "JPEG", 2048)).decode()
    body = {
        "contents": [{"parts": [
            {"text": PROMPT},
            {"inline_data": {"mime_type": "image/jpeg", "data": data}},
        ]}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    r = requests.post(
        f"{GEMINI_URL}/models/{model}:generateContent",
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json=body, timeout=TIMEOUT,
    )
    if r.status_code != 200:
        raise AIError(_err(r))
    j = r.json()
    texts = []
    for cand in j.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                return Image.open(io.BytesIO(base64.b64decode(inline["data"]))).convert("RGB")
            if part.get("text"):
                texts.append(part["text"])
    block = j.get("promptFeedback", {}).get("blockReason")
    raise AIError("Gemini no devolvió imagen. " + (f"Bloqueo: {block}. " if block else "")
                  + (" ".join(texts)[:300] if texts else ""))


# ---------------------------------------------------------------- OpenAI
def _openai(img: Image.Image, key: str, model: str) -> Image.Image:
    png = _encode(img, "PNG", 2048)
    headers = {"Authorization": f"Bearer {key}"}
    base = {"model": model, "prompt": PROMPT, "size": "auto", "quality": "high"}
    attempts = [dict(base, input_fidelity="high"), base]      # input_fidelity no existe en todos los modelos
    last = None
    for data in attempts:
        r = requests.post(
            f"{OPENAI_URL}/images/edits", headers=headers, data=data,
            files={"image[]": ("photo.png", png, "image/png")}, timeout=TIMEOUT,
        )
        if r.status_code == 200:
            item = r.json()["data"][0]
            if item.get("b64_json"):
                raw = base64.b64decode(item["b64_json"])
            else:
                raw = requests.get(item["url"], timeout=TIMEOUT).content
            return Image.open(io.BytesIO(raw)).convert("RGB")
        last = _err(r)
        if r.status_code != 400:
            break
    raise AIError(last or "Error desconocido de OpenAI")


# ---------------------------------------------------------------- API pública
def restore(bgr: np.ndarray, provider: str, key: str, model: str) -> np.ndarray:
    if not key:
        raise AIError("Falta la API key. Agrégala en la pestaña Configuración.")
    h, w = bgr.shape[:2]
    src = _to_pil(bgr)
    try:
        out = _gemini(src, key, model) if provider == "gemini" else _openai(src, key, model)
    except requests.RequestException as e:
        raise AIError(f"Error de red: {e}") from e
    return _from_pil(_fit_to(out, w, h))


def test_connection(provider: str, key: str) -> str:
    if not key:
        raise AIError("Escribe primero la API key.")
    try:
        if provider == "gemini":
            r = requests.get(f"{GEMINI_URL}/models", headers={"x-goog-api-key": key},
                             params={"pageSize": 200}, timeout=30)
            if r.status_code != 200:
                raise AIError(_err(r))
            names = [m["name"].split("/")[-1] for m in r.json().get("models", [])]
            imgs = [n for n in names if "image" in n]
            return "Conexión correcta con Gemini.\nModelos de imagen disponibles:\n" + \
                   ("\n".join(imgs) if imgs else "(ninguno listado; revisa tu plan)")
        r = requests.get(f"{OPENAI_URL}/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        if r.status_code != 200:
            raise AIError(_err(r))
        names = [m["id"] for m in r.json().get("data", [])]
        imgs = [n for n in names if "image" in n]
        return "Conexión correcta con OpenAI.\nModelos de imagen disponibles:\n" + \
               ("\n".join(sorted(imgs)) if imgs else "(ninguno; puede requerir verificar tu organización)")
    except requests.RequestException as e:
        raise AIError(f"Error de red: {e}") from e

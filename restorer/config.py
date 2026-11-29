"""Configuración persistente. Las API keys se guardan en el Administrador
de credenciales de Windows (keyring); si no está disponible, en config.json."""
import json
import os
from pathlib import Path

APP = "RestauradorFotos"

DEFAULTS = {
    "use_ai": False,
    "provider": "gemini",            # gemini | openai
    "gemini_model": "gemini-2.5-flash-image",
    "openai_model": "gpt-image-1",
    "ai_strength": 70,
    "scratches": True,
    "scratch_sens": 50,
    "denoise": 30,
    "contrast": True,
    "color": True,
    "sharpen": 40,
    "upscale": False,
    "appearance": "System",
}


def config_dir() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    p = Path(base) / APP
    p.mkdir(parents=True, exist_ok=True)
    return p


def _file() -> Path:
    return config_dir() / "config.json"


def load() -> dict:
    data = dict(DEFAULTS)
    try:
        data.update(json.loads(_file().read_text(encoding="utf-8")))
    except Exception:
        pass
    return data


def save(data: dict) -> None:
    clean = {k: v for k, v in data.items() if not k.endswith("_api_key")}
    _file().write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")


def get_key(name: str) -> str:
    try:
        import keyring
        v = keyring.get_password(APP, name)
        if v:
            return v
    except Exception:
        pass
    try:
        return json.loads(_file().read_text(encoding="utf-8")).get(f"{name}_api_key", "")
    except Exception:
        return ""


def set_key(name: str, value: str) -> None:
    value = value.strip()
    try:
        import keyring
        if value:
            keyring.set_password(APP, name, value)
        else:
            try:
                keyring.delete_password(APP, name)
            except Exception:
                pass
        return
    except Exception:
        pass
    try:
        data = json.loads(_file().read_text(encoding="utf-8"))
    except Exception:
        data = {}
    data[f"{name}_api_key"] = value
    _file().write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

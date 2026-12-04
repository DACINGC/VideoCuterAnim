"""命名配置和上次使用的参数。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

_PATH_OVERRIDE: Path | None = None
_BAD_NAME = set('\\/:*?"<>|')


def set_store_path(path: Path | None) -> None:
    """测试时改写入位置。传入 None 恢复项目下的默认文件。"""
    global _PATH_OVERRIDE
    _PATH_OVERRIDE = path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def store_path() -> Path:
    if _PATH_OVERRIDE is not None:
        return _PATH_OVERRIDE
    return project_root() / ".settings" / "profiles.json"


def default_output_dir() -> str:
    return str(project_root() / "output")


def recommended_settings() -> dict[str, object]:
    """界面首次打开、以及「恢复默认」使用的像素角色参数。"""
    return {
        "mode": "ai",
        "model": "isnet-anime",
        "chroma": [0, 177, 64],
        "hue": 22,
        "sat": 80,
        "val": 80,
        "feather": 1,
        "spill": 80,
        "choke": 1,
        "fps": 12.0,
        "align": "keep_position",
        "padding": 4,
        "pixelate": True,
        "height": 128,
        "colors": 24,
        "hard_alpha": True,
        "manual_key": False,
        "strip_green": False,
        "strip_green_strength": 70,
        "min_alpha": 16,
        "despeckle": 1,
        "denoise_pixels": 0,
        "denoise_color": 0,
        "frame_scale": 100,
        "outline": False,
        "outline_color": [0, 0, 0],
        "outline_width": 2.0,
        "outline_opacity": 100.0,
        "outline_gradient": 70.0,
        "export_gif": True,
        "loop": True,
        "auto_prepare": True,
        "out_dir": default_output_dir(),
    }


def clean_profile_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    text = name.strip()
    if not text or len(text) > 40:
        return None
    if any(ord(ch) < 32 or ch in _BAD_NAME for ch in text):
        return None
    return text


def coerce_settings(raw: object) -> dict[str, object] | None:
    """补上缺项并夹到控件允许的范围。不是对象时返回 None。"""
    if not isinstance(raw, dict):
        return None
    base = recommended_settings()
    mode = raw.get("mode")
    base["mode"] = mode if mode in ("ai", "chroma") else base["mode"]
    model = raw.get("model")
    if isinstance(model, str) and model.strip():
        base["model"] = model.strip()
    align = raw.get("align")
    if align in ("keep_position", "bottom_center", "center"):
        base["align"] = align
    base["chroma"] = _color(raw.get("chroma"), base["chroma"])
    base["outline_color"] = _color(raw.get("outline_color"), base["outline_color"])
    base["hue"] = _clamp_int(raw.get("hue"), 1, 90, base["hue"])
    base["sat"] = _clamp_int(raw.get("sat"), 0, 255, base["sat"])
    base["val"] = _clamp_int(raw.get("val"), 0, 255, base["val"])
    base["feather"] = _clamp_int(raw.get("feather"), 0, 12, base["feather"])
    base["spill"] = _clamp_int(raw.get("spill"), 0, 100, base["spill"])
    base["choke"] = _clamp_int(raw.get("choke"), 0, 6, base["choke"])
    base["strip_green_strength"] = _clamp_int(
        raw.get("strip_green_strength"), 0, 100, base["strip_green_strength"]
    )
    base["min_alpha"] = _clamp_int(raw.get("min_alpha"), 0, 128, base["min_alpha"])
    base["despeckle"] = _clamp_int(raw.get("despeckle"), 0, 6, base["despeckle"])
    base["denoise_pixels"] = _clamp_int(raw.get("denoise_pixels"), 0, 48, base["denoise_pixels"])
    base["denoise_color"] = _clamp_int(raw.get("denoise_color"), 0, 100, base["denoise_color"])
    base["padding"] = _clamp_int(raw.get("padding"), 0, 64, base["padding"])
    base["height"] = _clamp_int(raw.get("height"), 16, 1024, base["height"])
    base["colors"] = _clamp_int(raw.get("colors"), 2, 64, base["colors"])
    base["frame_scale"] = _clamp_int(raw.get("frame_scale"), 10, 400, base["frame_scale"])
    base["fps"] = _clamp_float(raw.get("fps"), 1.0, 60.0, base["fps"])
    base["outline_width"] = _clamp_float(raw.get("outline_width"), 0.1, 32.0, base["outline_width"])
    base["outline_opacity"] = _clamp_float(
        raw.get("outline_opacity"), 0.0, 100.0, base["outline_opacity"]
    )
    base["outline_gradient"] = _clamp_float(
        raw.get("outline_gradient"), 0.0, 100.0, base["outline_gradient"]
    )
    for key in (
        "pixelate",
        "hard_alpha",
        "manual_key",
        "strip_green",
        "outline",
        "export_gif",
        "loop",
        "auto_prepare",
    ):
        base[key] = _as_bool(raw.get(key), bool(base[key]))
    out_dir = raw.get("out_dir")
    if isinstance(out_dir, str) and out_dir.strip():
        base["out_dir"] = out_dir.strip()
    return base


@dataclass
class ProfileStore:
    last: dict[str, object] | None = None
    profiles: list[dict[str, object]] = field(default_factory=list)

    def names(self) -> list[str]:
        return [str(item["name"]) for item in self.profiles]

    def get(self, name: str) -> dict[str, object] | None:
        for item in self.profiles:
            if item["name"] == name:
                settings = item["settings"]
                return dict(settings) if isinstance(settings, dict) else None
        return None

    def put(self, name: str, settings: dict[str, object]) -> None:
        for item in self.profiles:
            if item["name"] == name:
                item["settings"] = settings
                return
        self.profiles.append({"name": name, "settings": settings})

    def remove(self, name: str) -> None:
        self.profiles = [item for item in self.profiles if item["name"] != name]


def load_store() -> ProfileStore:
    path = store_path()
    if not path.is_file():
        return ProfileStore()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        _backup_broken(path)
        return ProfileStore()
    if not isinstance(raw, dict):
        _backup_broken(path)
        return ProfileStore()
    last_raw = raw.get("last")
    last = coerce_settings(last_raw) if isinstance(last_raw, dict) else None
    profiles: list[dict[str, object]] = []
    seen: set[str] = set()
    items = raw.get("profiles")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            name = clean_profile_name(item.get("name"))
            settings = coerce_settings(item.get("settings"))
            if name is None or settings is None or name in seen:
                continue
            seen.add(name)
            profiles.append({"name": name, "settings": settings})
    return ProfileStore(last=last, profiles=profiles)


def save_store(store: ProfileStore) -> None:
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "last": store.last, "profiles": store.profiles}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _backup_broken(path: Path) -> None:
    target = path.with_name(path.name + ".bak")
    try:
        if target.exists():
            target.unlink()
        path.replace(target)
    except OSError:
        return


def _color(value: object, fallback: object) -> list[int]:
    default = [int(channel) for channel in fallback] if isinstance(fallback, (list, tuple)) else [0, 0, 0]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return default
    try:
        return [max(0, min(255, int(channel))) for channel in value]
    except (TypeError, ValueError):
        return default


def _clamp_int(value: object, low: int, high: int, fallback: object) -> int:
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = int(fallback)  # type: ignore[arg-type]
    return max(low, min(high, number))


def _clamp_float(value: object, low: float, high: float, fallback: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        number = float(fallback)  # type: ignore[arg-type]
    if number != number:
        number = float(fallback)  # type: ignore[arg-type]
    return max(low, min(high, number))


def _as_bool(value: object, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    return fallback

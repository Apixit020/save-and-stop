from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_PROFILE_FIELDS = (
    "source_type",
    "source",
    "zone_width_m",
    "zone_length_m",
    "zone_points",
    "calibration_source",
    "screen_region",
)


def default_config_path() -> Path:
    root = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    return root / "SaveAndStop" / "settings.json"


def source_key(
    source_type: str,
    source: str,
    screen_region: dict[str, int] | None = None,
) -> str:
    value = source.strip()
    if source_type == "video" and value:
        try:
            value = str(Path(value).expanduser().resolve())
        except OSError:
            pass
    elif source_type == "screen":
        value = json.dumps(screen_region or {}, sort_keys=True)
    return f"{source_type}:{value}"


def _legacy_calibration() -> tuple[list[list[float]] | None, float]:
    path = PROJECT_DIR / "zone_points.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = data.get("cars.mp4", {})
        points = entry.get("points")
        size = entry.get("frame_size")
        if not points or len(points) != 4 or size != [640, 360]:
            return None, 10.0
        # The old test file stored BR, BL, TL, TR. Reorder to BL, BR, TR, TL.
        reordered = [points[1], points[0], points[3], points[2]]
        return [[float(x), float(y)] for x, y in reordered], 20.0
    except (OSError, ValueError, TypeError, KeyError):
        return None, 10.0


@dataclass
class AppConfig:
    source_type: str = "video"
    source: str = str(PROJECT_DIR / "cars.mp4")
    model_path: str = str(PROJECT_DIR / "yolov8n.pt")
    zone_width_m: float = 10.0
    zone_length_m: float = 30.0
    zone_points: list[list[float]] | None = None
    calibration_source: str = ""
    speed_warn_kmh: float = 40.0
    speed_limit_kmh: float = 50.0
    serial_enabled: bool = False
    serial_port: str = "auto"
    serial_baud: int = 9600
    screen_region: dict[str, int] | None = None
    source_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_sources: dict[str, str] = field(default_factory=dict)

    @classmethod
    def defaults(cls) -> "AppConfig":
        points, width = _legacy_calibration()
        source = str(PROJECT_DIR / "cars.mp4")
        region: dict[str, int] | None = None
        try:
            legacy_region = json.loads(
                (PROJECT_DIR / "capture_region.json").read_text(encoding="utf-8")
            )
            if all(key in legacy_region for key in ("left", "top", "width", "height")):
                region = {key: int(legacy_region[key]) for key in ("left", "top", "width", "height")}
        except (OSError, ValueError, TypeError):
            pass
        return cls(
            zone_width_m=width,
            zone_points=points,
            calibration_source=source_key("video", source) if points else "",
            screen_region=region,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        config = cls.defaults()
        allowed = set(asdict(config))
        for key in allowed.intersection(data):
            try:
                setattr(config, key, data[key])
            except (TypeError, ValueError):
                continue

        if config.source_type not in {"video", "camera", "rtsp", "screen"}:
            config.source_type = "video"
        config.source = str(config.source)
        config.model_path = str(config.model_path)
        try:
            config.zone_width_m = max(float(config.zone_width_m), 0.1)
        except (TypeError, ValueError):
            config.zone_width_m = 10.0
        try:
            config.zone_length_m = max(float(config.zone_length_m), 0.1)
        except (TypeError, ValueError):
            config.zone_length_m = 30.0
        try:
            config.speed_warn_kmh = max(float(config.speed_warn_kmh), 0.0)
        except (TypeError, ValueError):
            config.speed_warn_kmh = 40.0
        try:
            config.speed_limit_kmh = max(float(config.speed_limit_kmh), 0.0)
        except (TypeError, ValueError):
            config.speed_limit_kmh = 50.0
        config.serial_port = str(config.serial_port or "auto")
        try:
            config.serial_baud = max(int(config.serial_baud), 300)
        except (TypeError, ValueError):
            config.serial_baud = 9600
        if config.zone_points and len(config.zone_points) != 4:
            config.zone_points = None
            config.calibration_source = ""
        if config.zone_points:
            try:
                config.zone_points = [
                    [float(point[0]), float(point[1])]
                    for point in config.zone_points
                ]
            except (TypeError, ValueError, IndexError):
                config.zone_points = None
                config.calibration_source = ""
        if config.screen_region:
            try:
                config.screen_region = {
                    key: int(config.screen_region[key])
                    for key in ("left", "top", "width", "height")
                }
                if config.screen_region["width"] < 2 or config.screen_region["height"] < 2:
                    config.screen_region = None
            except (KeyError, TypeError, ValueError):
                config.screen_region = None
        profiles = data.get("source_profiles")
        if isinstance(profiles, dict):
            config.source_profiles = {
                str(key): dict(value)
                for key, value in profiles.items()
                if isinstance(value, dict)
            }
        last_sources = data.get("last_sources")
        if isinstance(last_sources, dict):
            config.last_sources = {
                str(key): str(value)
                for key, value in last_sources.items()
                if isinstance(value, str)
            }
        else:
            config.last_sources = {}
        active_key = source_key(config.source_type, config.source, config.screen_region)
        if active_key in config.source_profiles:
            _apply_profile(config, config.source_profiles[active_key])
        else:
            # Migrate the previous single active source into a profile on first load.
            remember_active_source(config)
        return config


def load_config() -> AppConfig:
    path = default_config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return AppConfig.from_dict(data)
    except (OSError, ValueError):
        pass
    return AppConfig.defaults()


def save_config(config: AppConfig) -> Path:
    remember_active_source(config)
    path = default_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def _profile_data(config: AppConfig) -> dict[str, Any]:
    return {name: getattr(config, name) for name in SOURCE_PROFILE_FIELDS}


def _apply_profile(config: AppConfig, profile: dict[str, Any]) -> None:
    source_type = str(profile.get("source_type", config.source_type))
    if source_type not in {"video", "camera", "rtsp", "screen"}:
        return
    config.source_type = source_type
    config.source = str(profile.get("source", config.source))
    try:
        config.zone_width_m = max(float(profile.get("zone_width_m", config.zone_width_m)), 0.1)
    except (TypeError, ValueError):
        pass
    try:
        config.zone_length_m = max(float(profile.get("zone_length_m", config.zone_length_m)), 0.1)
    except (TypeError, ValueError):
        pass
    config.calibration_source = str(profile.get("calibration_source", config.calibration_source))
    points = profile.get("zone_points", config.zone_points)
    try:
        config.zone_points = (
            [[float(point[0]), float(point[1])] for point in points]
            if points and len(points) == 4
            else None
        )
    except (TypeError, ValueError, IndexError):
        config.zone_points = None
        config.calibration_source = ""
    region = profile.get("screen_region", config.screen_region)
    try:
        config.screen_region = (
            {key: int(region[key]) for key in ("left", "top", "width", "height")}
            if region
            else None
        )
        if config.screen_region and (
            config.screen_region["width"] < 2 or config.screen_region["height"] < 2
        ):
            config.screen_region = None
    except (KeyError, TypeError, ValueError):
        config.screen_region = None


def remember_active_source(config: AppConfig) -> None:
    key = source_key(config.source_type, config.source, config.screen_region)
    config.source_profiles[key] = _profile_data(config)
    config.last_sources[config.source_type] = key
    menu_key = "camera_menu" if config.source_type in {"camera", "rtsp"} else config.source_type
    config.last_sources[menu_key] = key


def activate_source_profile(
    config: AppConfig,
    source_type: str,
    source: str,
    screen_region: dict[str, int] | None = None,
) -> AppConfig:
    """Switch source and restore its source-specific dimensions/calibration."""
    remember_active_source(config)
    next_config = AppConfig.from_dict(asdict(config))
    next_config.source_type = source_type
    next_config.source = source
    if screen_region is not None:
        next_config.screen_region = dict(screen_region)
    key = source_key(source_type, source, next_config.screen_region)
    profile = next_config.source_profiles.get(key)
    if profile is not None:
        _apply_profile(next_config, profile)
    else:
        defaults = AppConfig.defaults()
        next_config.zone_width_m = defaults.zone_width_m
        next_config.zone_length_m = defaults.zone_length_m
        next_config.zone_points = None
        next_config.calibration_source = ""
    remember_active_source(next_config)
    return next_config


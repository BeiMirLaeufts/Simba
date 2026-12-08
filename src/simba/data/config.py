"""Konfiguration laden (configs/sources.yaml, configs/pipeline.yaml). Siehe docs/02, docs/03."""
from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_USER_AGENT = "SimbaBot/0.1 (+https://github.com/BeiMirLaeufts/Simba)"
DEFAULT_QUALITY: dict[str, float] = {
    "min_chars": 200,
    "min_words": 50,
    "max_mean_word_len": 12,
    "min_alpha_ratio": 0.7,
    "max_duplicate_line_ratio": 0.3,
}


def find_configs_dir() -> Path | None:
    """Sucht configs/ ausgehend vom aktuellen Verzeichnis und vom Paketpfad."""
    starts = [Path.cwd(), Path(__file__).resolve()]
    for start in starts:
        for p in [start, *start.parents]:
            if (p / "configs" / "sources.yaml").is_file():
                return p / "configs"
    return None


def load_yaml(path: Path) -> dict[str, Any]:
    """Liest YAML; ohne PyYAML wird ein leeres Dict geliefert (Standardwerte greifen)."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except OSError:
        return {}


def load_sources_config(configs_dir: Path | None = None) -> dict[str, Any]:
    d = configs_dir or find_configs_dir()
    data = load_yaml(d / "sources.yaml") if d else {}
    data.setdefault("user_agent", DEFAULT_USER_AGENT)
    data.setdefault("rate_limit_per_host", 1.0)
    data.setdefault("sources", [])
    return data


def load_quality_config(configs_dir: Path | None = None) -> dict[str, float]:
    d = configs_dir or find_configs_dir()
    data = load_yaml(d / "pipeline.yaml") if d else {}
    q = dict(DEFAULT_QUALITY)
    q.update(data.get("quality") or {})
    return q

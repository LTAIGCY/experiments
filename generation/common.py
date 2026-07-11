"""Shared configuration and file utilities for generation scripts."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def load_configs(
    paths_file: Path, experiment_file: Path, allow_placeholders: bool = False
) -> tuple[dict[str, Path], dict[str, Any]]:
    raw_paths = load_yaml(paths_file)
    paths = {name: Path(value).expanduser() for name, value in raw_paths.items()}
    placeholders = [
        name
        for name, value in raw_paths.items()
        if str(value).replace("\\", "/").startswith("/path/to/")
    ]
    if placeholders and not allow_placeholders:
        joined = ", ".join(placeholders)
        raise ValueError(f"Replace placeholder paths in {paths_file}: {joined}")
    return paths, load_yaml(experiment_file)


def natural_key(value: str) -> list[object]:
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", value)
    ]


def list_images(root: Path, limit: int | None = None) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(root)
    images = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: natural_key(path.name),
    )
    if limit is not None and len(images) < limit:
        raise FileNotFoundError(
            f"Found {len(images)} images under {root}; need {limit}."
        )
    return images if limit is None else images[:limit]


def list_reference_images(root: Path, limit: int) -> list[Path]:
    """Prefer the paper's raw_* references over unrelated ComfyUI input files."""
    images = list_images(root)
    raw_images = [path for path in images if path.stem.lower().startswith("raw_")]
    selected = raw_images if len(raw_images) >= limit else images
    if len(selected) < limit:
        raise FileNotFoundError(
            f"Found {len(selected)} reference images under {root}; need {limit}."
        )
    return selected[:limit]


def reference_images_for_run(root: Path, limit: int, dry_run: bool) -> list[Path]:
    """Return real inputs, or deterministic placeholders for a configuration dry run."""
    if dry_run and not root.exists():
        return [root / f"raw_{index:03d}.png" for index in range(limit)]
    return list_reference_images(root, limit)


def selected_conditions(config: dict[str, Any], requested: str) -> list[str]:
    available = list(config["conditions"])
    if requested == "all":
        return available
    if requested not in available:
        raise ValueError(f"Unknown condition {requested!r}; choose from {available}")
    return [requested]


def create_archive(source: Path, destination: Path, overwrite: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Archive exists: {destination}. Use --overwrite-archive to replace it."
        )
    mode = "w"
    with zipfile.ZipFile(
        destination, mode, compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(source.parent))
    return destination

# Repository migration

The release replaces duplicated root-level wrappers with one portable implementation per task.

| Earlier location | Release location |
|---|---|
| Root ComfyUI wrapper | `generation/terrain_transfer/run_transfer.py` |
| Root Wan2.1 wrappers | `generation/video/run_wan.py` and `run_direct_wan.py` |
| Root baseline wrappers | `generation/video/run_i2vgen_xl.py` and `run_cogvideox.py` |
| `ComfyUI/` workflow copies | `generation/terrain_transfer/workflows/` |
| `data/` | `evaluation/data/` |
| `metrics/` | `evaluation/metrics/` |
| `downstream/` | `evaluation/downstream/` |
| Historical baseline and Wan scripts | `records/actual_runs/` |
| Machine-specific constants | `configs/paths.local.yaml` (ignored) |

Removed items include duplicate `00_...06_` wrappers, `config_main.py`, `desktop.ini`, and the large terminal log. The log was used only to recover lightweight run provenance and is not part of the public release.

Portable scripts support `--dry-run`, skip existing outputs, and avoid deleting source datasets or media.

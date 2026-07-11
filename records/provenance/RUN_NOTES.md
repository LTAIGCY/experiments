# Execution provenance

The files under `records/actual_runs/` preserve the logic and parameters of
the scripts used during the experiments. Machine-specific paths were replaced
with `/path/to/...` placeholders. The SHA-256 values in
`original_files.sha256.csv` refer to the unmodified private copies.

The main rainy, snowy, and foggy Wan2.1 runs used deterministic per-image seed
ranges recorded in `configs/experiment.yaml`. The early dusty-sandy main run
did not pass `--base_seed`; its complete generated seed list was not retained.
The public runner therefore uses a deterministic fallback range for new runs
and does not claim bitwise reproduction of the historical dusty-sandy videos.

Raw logs, model weights, media, datasets, credentials, and machine paths are
not distributed in this repository.

`run_registry.csv` records available output-archive modification times, clip
counts, seed rules, raw output shapes, and evaluation normalization. These
timestamps are completion evidence, not measured generation durations.

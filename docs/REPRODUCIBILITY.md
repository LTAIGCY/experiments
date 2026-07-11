# Reproducibility notes

## Scope

This repository separates three kinds of evidence:

1. Portable entry points under `generation/` and `evaluation/` for new runs.
2. Sanitized historical scripts under `records/actual_runs/` showing the original execution logic.
3. Lightweight provenance and reported values under `records/provenance/` and `results/`.

Raw datasets, model weights, generated media, checkpoints, large logs, machine paths, and credentials are deliberately excluded.

## Fixed generation protocol

- Four conditions: rainy-muddy, snowy-offroad, foggy-offroad, and dusty-sandy.
- Forty shared reference images for each approach.
- 160 generated clips per evaluated approach.
- Stage 1: SDXL image-to-image, DPM++ 2M Karras, 35 steps, condition-specific CFG/denoise/ControlNet strengths in `configs/experiment.yaml`.
- Stage 2: Wan2.1-I2V-14B, UniPC, 20 steps, shift 5.0, guidance 5.0, 16 fps.
- The Wan2.1 source revision and local negative-prompt patch are recorded in `records/provenance/versions.yaml`.

The workflow JSON files are authoritative for Stage 1 node parameters. Unit tests compare their KSampler and ControlNet strengths against `configs/experiment.yaml`.

## Evaluation protocol

- FID: all 49 frames from 160 ORFD real clips and 160 generated clips, yielding 7,840 frames per distribution; the four conditions are pooled.
- FVD: the same 160 real and 160 generated clips, 49 frames each, resized to 224 x 224 for Kinetics-400 I3D feature extraction.
- Static Rate: first 48 frames, 47 adjacent pairs, grayscale 256 x 144, Farneback parameters `0.5/3/15/3/5/1.2/0`, threshold `0.5332745841208925`.
- Downstream: snowy-offroad versus dusty-sandy; real 40/10/30 train/val/test images per class; optional 200 generated training images per class; seeds 0, 1, and 2.

Prepared generated material must be built separately for every approach. FVD feature caches must use distinct generated cache names to prevent cross-approach cache reuse.

## Historical normalization

- Main rainy, snowy, and foggy videos were already 49 frames at 1280 x 720 and 16 fps.
- Historical main dusty videos were 81 frames at 1104 x 816. Evaluation retained the first 49 frames and resized them to 1280 x 720.
- Historical I2VGen-XL videos were 24 frames at 8 fps and 1280 x 704. Evaluation resampled them to 48 frames at 16 fps and duplicated the last frame once.
- CogVideoX videos contained 49 frames and were spatially/temporally normalized to the common representation.

The early dusty main run did not provide an explicit base seed, and the full seed list was not retained. New runs use the deterministic fallback in `configs/experiment.yaml`; this reproduces the protocol, not the exact historical dusty pixels.

## Result records

- `results/paper_metrics.json`: reported FID, FVD, Static Rate, and downstream means.
- `results/downstream_runs.json`: per-seed downstream metrics and aggregate statistics.
- `results/downstream_selected_sha1.csv`: class, filename, and SHA-1 of the 400 curated generated images used in downstream training.
- `records/provenance/original_files.sha256.csv`: hashes of private unmodified workflow and execution-script sources.
- `records/provenance/run_registry.csv`: available completion timestamps, seed rules, clip counts, raw shapes, and normalization records.

The hashes make the released code auditable without exposing local paths or media.

## External components

External projects are installed separately and pinned to the revisions in `records/provenance/versions.yaml`. Upstream model weights and licenses are not redistributed here.

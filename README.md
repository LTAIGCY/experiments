# Real-Image-Guided Off-Road Video Generation

Anonymized implementation and evaluation code for **Real-Image-Guided Approach to Video Generation for Autonomous Off-Road Driving**.

The approach has two stages. First, a real off-road image is translated to a target terrain-weather appearance with SDXL, Depth Anything V2, Canny edges, and ControlNet. Second, the translated image initializes Wan2.1-I2V. The experiments cover four target conditions:

- `rainy_muddy`
- `snowy_offroad`
- `foggy_offroad`
- `dusty_sandy`

This repository contains portable generation entry points, the actual ComfyUI API workflows, baseline and ablation scripts, FID/FVD/Static Rate evaluation, and the binary downstream terrain-weather identification experiment. Datasets, model weights, generated images, videos, checkpoints, and large logs are not distributed.

## Repository layout

```text
configs/                         Experiment parameters and path templates
generation/terrain_transfer/    SDXL/ControlNet entry point and workflows
generation/video/               Wan2.1, I2VGen-XL, and CogVideoX entry points
evaluation/data/                ORFD and generated-video material builders
evaluation/metrics/             FID, FVD, Motion Score, and Static Rate
evaluation/downstream/          Image curation and ResNet-18 training
records/actual_runs/            Sanitized scripts used for historical runs
records/provenance/             Versions, source hashes, and run notes
results/                        Lightweight paper results and selected-image hashes
docs/                            Detailed reproducibility notes
patches/                         Wan2.1 negative-prompt patch
scripts/                         Environment check and optional result packaging
tests/                           Configuration and repository-integrity tests
```

The portable entry points under `generation/` and `evaluation/` should be used for new runs. `records/actual_runs/` is retained only to document the historical execution logic.

## Quick start

Generation was run on Linux with an NVIDIA RTX PRO 6000 (96 GB). The recorded environment used PyTorch `2.8.0+cu128`, Diffusers `0.31.0`, Transformers `4.46.3`, and Accelerate `1.1.1`.

```bash
git clone <anonymous-repository-url>
cd experiments
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-generation.txt

cp configs/paths.example.yaml configs/paths.local.yaml
# Edit configs/paths.local.yaml for this machine.
bash scripts/check_environment.sh configs/paths.local.yaml
```

The generation requirements use the PyTorch CUDA 12.8 wheel index to match the recorded `2.8.0+cu128` runtime.

Install these external projects and checkpoints outside this repository:

- [Wan2.1](https://github.com/Wan-Video/Wan2.1), checkpoint `Wan2.1-I2V-14B-720P`
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
- [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux)
- [I2VGen-XL](https://huggingface.co/ali-vilab/i2vgen-xl)
- [CogVideoX-5B-I2V](https://huggingface.co/THUDM/CogVideoX-5b-I2V)

The exact source revisions are:

| Component | Revision |
|---|---|
| Wan2.1 | `9737cba9c1c3c4d04b33fcad41c111989865d315` |
| ComfyUI | `138571da955d85935baa09371ac2b67ea8b7a8ca` |
| comfyui_controlnet_aux | `e8b689a513c3e6b63edc44066560ca5919c0576e` |
| PyTorch-FVD reference checkout | `431844ef10417f661dbe47832831ab0558acb340` |

The ComfyUI workflows reference:

```text
sd_xl_base_1.0.safetensors
diffusers_xl_depth_mid.safetensors
diffusers_xl_canny_mid.safetensors
depth_anything_v2_vitl.pth
```

Apply the negative-prompt patch to the recorded Wan2.1 revision:

```bash
git -C /path/to/Wan2.1 checkout 9737cba9c1c3c4d04b33fcad41c111989865d315
git -C /path/to/Wan2.1 apply /path/to/experiments/patches/wan2.1_offroad_negative_prompt.patch
```

## Shared inputs

All approaches use the same 40 real reference images and four target conditions. Put the images in the `raw_images` directory configured in `configs/paths.local.yaml`. Images are naturally sorted; files beginning with `raw_` are preferred.

```text
raw_images/
  raw_000.png
  ...
  raw_039.png
```

Every generation entry point supports `--dry-run`. It validates configuration and prints the intended inputs, outputs, commands, and seeds without loading a model or writing media.

## Stage 1: terrain-weather transfer

Start ComfyUI with API access at `http://127.0.0.1:8188`, then run:

```bash
# Full approach: Depth + Canny
python generation/terrain_transfer/run_transfer.py \
  --paths configs/paths.local.yaml --variant full --condition all --num 40

# Ablations
python generation/terrain_transfer/run_transfer.py \
  --paths configs/paths.local.yaml --variant without_depth --condition all --num 40
python generation/terrain_transfer/run_transfer.py \
  --paths configs/paths.local.yaml --variant without_canny --condition all --num 40
```

Actual workflow parameters used in the experiments:

| Condition | Steps | CFG | Denoise | Depth | Canny |
|---|---:|---:|---:|---:|---:|
| `rainy_muddy` | 35 | 6.5 | 0.80 | 0.65 | 0.25 |
| `snowy_offroad` | 35 | 8.5 | 0.80 | 0.75 | 0.15 |
| `foggy_offroad` | 35 | 9.0 | 0.85 | 0.80 | 0.45 |
| `dusty_sandy` | 35 | 6.0 | 0.80 | 0.75 | 0.60 |

The sampler is DPM++ 2M Karras. Depth and Canny preprocessing resolution is 512. The workflow JSON files under `generation/terrain_transfer/workflows/` are the authoritative node-level record.

## Stage 2: Wan2.1-I2V

Generate the full approach from translated initial frames:

```bash
python generation/video/run_wan.py \
  --paths configs/paths.local.yaml --variant full --condition all --num 40
```

Generate the structural ablations from their corresponding initial frames:

```bash
python generation/video/run_wan.py \
  --paths configs/paths.local.yaml --variant without_depth --condition all --num 40
python generation/video/run_wan.py \
  --paths configs/paths.local.yaml --variant without_canny --condition all --num 40
```

Wan2.1 uses `i2v-14B`, UniPC, 20 sampling steps, shift 5.0, guidance scale 5.0, and 16 fps. The portable runner produces 49 frames at 1280 x 720. Existing outputs are skipped.

Run Direct Wan2.1-I2V from the unmodified references:

```bash
python generation/video/run_direct_wan.py \
  --paths configs/paths.local.yaml --condition all --num 40
```

Run the public I2V baselines:

```bash
python generation/video/run_i2vgen_xl.py \
  --paths configs/paths.local.yaml --condition all --num 40
python generation/video/run_cogvideox.py \
  --paths configs/paths.local.yaml --condition all --num 40
```

The portable baseline runners use the condition-specific prompts and seed ranges recovered from the historical scripts:

| Condition | I2VGen-XL seed base | CogVideoX seed base |
|---|---:|---:|
| `rainy_muddy` | 830000 | 960000 |
| `snowy_offroad` | 820000 | 980000 |
| `foggy_offroad` | 810000 | 950000 |
| `dusty_sandy` | 840000 | 940000 |

The exact baseline prompts are stored in `configs/experiment.yaml`.

## Historical output normalization

The evaluation code converts historical outputs to one common 49-frame, 1280 x 720, 16-fps representation.

| Source | Historical raw output | Evaluation representation |
|---|---|---|
| Main rainy/snowy/foggy | 49 frames, 1280 x 720, 16 fps | unchanged |
| Main dusty | 81 frames, 1104 x 816, 16 fps | first 49 frames, resized to 1280 x 720 |
| I2VGen-XL | 24 frames, 1280 x 704, 8 fps | resampled to 48 frames at 16 fps, then last frame duplicated once |
| CogVideoX-5B-I2V | 49 frames | resized and normalized to 1280 x 720 at 16 fps |

The early main dusty run did not explicitly pass `--base_seed`, and its complete generated seed list was not retained. `configs/experiment.yaml` therefore supplies a deterministic fallback for new dusty runs but does not claim bitwise identity with those historical videos. Rainy, snowy, foggy, direct, and ablation seed bases are recorded in the same file.

## Evaluation material

### ORFD real clips

Only RGB `image_data` folders from the ORFD training and testing splits are read. Raw data is never modified.

```bash
python evaluation/data/build_orfd_real_materials.py \
  --orfd-root /path/to/ORFD_Dataset_ICRA2022_ZIP \
  --output-root prepared/orfd_real_49f_160 \
  --clip-count 160 --frames-per-clip 49 --fid-frame-mode all
```

This creates 160 non-overlapping real clips and 7,840 real frames.

### Generated clips

Copy `configs/generated_sources.example.json` to an ignored local file and set the four video directories:

```bash
cp configs/generated_sources.example.json configs/generated_sources.local.json
```

For Ours, Direct Wan2.1, the two ablations, or CogVideoX:

```bash
python evaluation/data/prepare_generated_videos.py \
  --sources-json configs/generated_sources.local.json \
  --output-root prepared/generated_49f \
  --frames-per-clip 49 --fps 16 --width 1280 --height 720 \
  --fid-frame-mode all
```

For historical I2VGen-XL outputs, add `--pad-short-clips` after temporal resampling:

```bash
python evaluation/data/prepare_generated_videos.py \
  --sources-json configs/generated_sources.local.json \
  --output-root prepared/i2vgenxl_49f \
  --frames-per-clip 49 --fps 16 --width 1280 --height 720 \
  --fid-frame-mode all --pad-short-clips
```

Each prepared approach must contain 160 clips and 7,840 FID frames.

## FID, FVD, and Static Rate

Use a separate evaluation environment if TensorFlow conflicts with the generation environment:

```bash
python -m venv .venv-eval
source .venv-eval/bin/activate
pip install -r requirements-evaluation.txt
```

FID pools all four conditions and compares 7,840 real frames with 7,840 generated frames using 2,048-dimensional InceptionV3 features:

```bash
python evaluation/metrics/compute_fid.py \
  prepared/orfd_real_49f_160/real_frames/all \
  prepared/generated_49f/generated_frames/all \
  --device cuda --output-json outputs/ours_fid.json
```

FVD compares 160 real clips with 160 generated clips using Kinetics-400 I3D features. Use a unique generated cache name for every approach:

```bash
python evaluation/metrics/compute_fvd.py \
  prepared/orfd_real_49f_160/real_clips \
  prepared/generated_49f/generated_clips \
  --frames-per-clip 49 --resize 224 \
  --generated-cache-name ours_i3d_tfhub_400d.npz \
  --output-json outputs/ours_fvd.json
```

Static Rate uses Farneback optical flow on the first 48 frames (47 adjacent pairs), after grayscale resizing to 256 x 144. The parameters are `0.5/3/15/3/5/1.2/0`. A clip is static when its Motion Score is below the ORFD 10th-percentile threshold `0.5332745841208925`.

```bash
python evaluation/metrics/compute_static_rate.py \
  prepared/generated_49f/generated_clips \
  --frames-per-clip 49 --pair-count 47 \
  --static-threshold 0.5332745841208925 \
  --output-json outputs/ours_static_rate.json \
  --clip-csv outputs/ours_static_clips.csv \
  --pair-csv outputs/ours_motion_pairs.csv
```

The script reports Motion Score, static clip count, and Static Rate. Lower Static Rate indicates fewer motion-collapsed clips.

## Downstream terrain-weather identification

The paper downstream experiment is binary: `snowy_offroad` versus `dusty_sandy`. Each class contains 40 real training images, 10 real validation images, and 30 real test images. The augmented setting adds 200 curated generated images per class to training only; validation and test remain entirely real.

Curate the generated initial-frame candidates deterministically:

```bash
python evaluation/downstream/curate_generated_images.py \
  --snowy-dir /path/to/snowy_candidates \
  --dusty-dir /path/to/dusty_candidates \
  --classes snowy_offroad dusty_sandy \
  --output-root prepared/generated_curated \
  --manifest-root outputs/manifests \
  --report-root outputs/curation \
  --preview-root outputs/review_sheets \
  --output-name snowy_dusty_top200 \
  --target-per-class 200 --min-phash-distance 5
```

The manifest records quality statistics, pHash, output SHA-1, and rejection reasons. `results/downstream_selected_sha1.csv` identifies the 400 images used in the reported run without distributing the images themselves.

Run ImageNet-pretrained ResNet-18 with AdamW (`lr=3e-4`, weight decay `1e-4`), 25 epochs, batch size 32, and seeds 0/1/2:

```bash
# Real only
python evaluation/downstream/train_resnet18.py \
  --real-root /path/to/real_binary_splits \
  --classes snowy_offroad dusty_sandy \
  --experiment-name real_only --epochs 25 --batch-size 32 \
  --lr 3e-4 --weight-decay 1e-4 --seeds 0 1 2

# Real + 400 generated images
python evaluation/downstream/train_resnet18.py \
  --real-root /path/to/real_binary_splits \
  --generated-root prepared/generated_curated/snowy_dusty_top200 \
  --classes snowy_offroad dusty_sandy \
  --experiment-name real_plus_generated --epochs 25 --batch-size 32 \
  --lr 3e-4 --weight-decay 1e-4 --seeds 0 1 2
```

The recorded three-seed mean accuracy is 89.44% for real-only training and 98.89% with generated augmentation. Per-seed metrics are provided in `results/downstream_runs.json`.

## Paper-to-code index

| Paper experiment | Entry point |
|---|---|
| Full terrain-weather transfer | `generation/terrain_transfer/run_transfer.py --variant full` |
| Without depth control | `generation/terrain_transfer/run_transfer.py --variant without_depth` |
| Without Canny control | `generation/terrain_transfer/run_transfer.py --variant without_canny` |
| Full video generation | `generation/video/run_wan.py --variant full` |
| Direct Wan2.1-I2V | `generation/video/run_direct_wan.py` |
| I2VGen-XL | `generation/video/run_i2vgen_xl.py` |
| CogVideoX-5B-I2V | `generation/video/run_cogvideox.py` |
| FID / FVD / Static Rate | `evaluation/metrics/` |
| Binary downstream identification | `evaluation/downstream/` |
| Reported numeric results | `results/paper_metrics.json` |
| Historical run provenance | `records/provenance/` |

## Verification

```bash
python -m compileall generation evaluation tests
python -m unittest discover -s tests -v
bash -n scripts/check_environment.sh
bash -n scripts/package_results.sh
```

See `docs/REPRODUCIBILITY.md` for protocol details, `docs/VALIDATION.md` for release checks, and `docs/MIGRATION.md` for the file migration map.

## Acknowledgements

This implementation builds on Wan2.1, ComfyUI, Stable Diffusion XL, ControlNet, Depth Anything V2, I2VGen-XL, CogVideoX, ORFD, PyTorch FID, and DeepMind I3D. Please follow the original projects' terms and cite their corresponding papers.

## Citation

The paper is under anonymous review. Temporary anonymous metadata is provided below and will be replaced after review.

```bibtex
@inproceedings{anonymous2026realimage,
  title  = {Real-Image-Guided Approach to Video Generation for Autonomous Off-Road Driving},
  author = {Anonymous Authors},
  year   = {2026}
}
```

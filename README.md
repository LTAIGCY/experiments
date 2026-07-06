# Real-Image-Guided Off-Road Video Generation

Official anonymized code for **Real-Image-Guided Approach to Video Generation for Autonomous Off-Road Driving**.

The approach first transfers a real off-road image to a target terrain-weather appearance with SDXL, Depth Anything V2, Canny edges, and ControlNet. The translated image is then used as the initial frame of Wan2.1-I2V. Experiments cover four long-tail conditions:

- `rainy_muddy`
- `snowy_offroad`
- `foggy_offroad`
- `dusty_sandy`

This repository contains generation entry points, ComfyUI API workflows, baseline scripts, FID/FVD/Static Rate evaluation, and downstream terrain-weather identification code. Datasets, model weights, generated images, and videos are not included.

## Repository structure

```text
.
|-- configs/
|   |-- experiment.yaml          # conditions, prompts, seeds, and video settings
|   `-- paths.example.yaml       # machine-specific path template
|-- scripts/
|   |-- generate_first_frames.py # SDXL + ControlNet terrain-weather transfer
|   |-- generate_wan_videos.py   # translated initial frame -> Wan2.1-I2V
|   |-- generate_direct_wan.py   # direct Wan2.1-I2V baseline
|   |-- generate_i2vgenxl.py     # I2VGen-XL baseline
|   |-- generate_cogvideox.py    # CogVideoX-5B-I2V baseline
|   |-- check_environment.sh
|   `-- package_results.sh
|-- workflows/
|   |-- full/                    # Depth + Canny
|   |-- without_depth/           # Canny only
|   `-- without_canny/           # Depth only
|-- patches/                     # minimal patch used with upstream Wan2.1
|-- evaluation/
|   |-- data/                    # ORFD and generated-video preparation
|   |-- metrics/                 # FID, FVD, and Static Rate
|   `-- downstream/              # curation and ResNet-18 experiments
|-- docs/REPRODUCIBILITY.md
`-- tests/
```

## Requirements

The generation code was designed for a Linux CUDA environment. The paper experiments used an NVIDIA RTX PRO 6000 GPU with 96 GB memory.

1. Clone this repository.

   ```bash
   git clone <anonymous-repository-url>
   cd experiments
   ```

2. Create an environment for the repository utilities.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements-generation.txt
   ```

3. Install the external generation projects separately:

   - [Wan2.1](https://github.com/Wan-Video/Wan2.1), using `Wan2.1-I2V-14B-720P`
   - [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
   - [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux)
   - [I2VGen-XL](https://huggingface.co/ali-vilab/i2vgen-xl)
   - [CogVideoX-5B-I2V](https://huggingface.co/THUDM/CogVideoX-5b-I2V)

   Wan2.1 and ComfyUI should be installed according to their upstream instructions. Their source code and weights are not copied into this repository.

   The supplied ComfyUI workflows reference these model files: `sd_xl_base_1.0.safetensors`, `diffusers_xl_depth_mid.safetensors`, `diffusers_xl_canny_mid.safetensors`, and `depth_anything_v2_vitl.pth`. Put them in the corresponding ComfyUI model directories before submitting API jobs.

   The experiments used Wan2.1 commit `9737cba9c1c3c4d04b33fcad41c111989865d315` with an off-road-specific negative prompt. Apply the included minimal patch after checking out that commit:

   ```bash
   git -C /path/to/Wan2.1 checkout 9737cba9c1c3c4d04b33fcad41c111989865d315
   git -C /path/to/Wan2.1 apply /path/to/this-repository/patches/wan2.1_offroad_negative_prompt.patch
   ```

4. Configure local paths.

   ```bash
   cp configs/paths.example.yaml configs/paths.local.yaml
   # Edit configs/paths.local.yaml for the current machine.
   bash scripts/check_environment.sh configs/paths.local.yaml
   ```

`configs/paths.local.yaml` is ignored by Git so that server paths and credentials cannot be committed accidentally.

## Input layout

Place the 40 shared real reference images in the directory configured as `raw_images`. The files are sorted naturally by filename and the first 40 are used by default. For ComfyUI generation, this directory should point to the ComfyUI `input` directory.

```text
raw_images/
|-- raw_000.png
|-- raw_001.png
|-- ...
`-- raw_039.png
```

All compared approaches use the same 40 references and the same four target conditions, producing 160 clips per approach.

## Terrain-weather transfer

Start ComfyUI with API access on `127.0.0.1:8188`, then run:

```bash
# Full approach: Depth + Canny
python scripts/generate_first_frames.py --variant full --condition all --num 40

# Ablation: remove depth control
python scripts/generate_first_frames.py --variant without_depth --condition all --num 40

# Ablation: remove Canny control
python scripts/generate_first_frames.py --variant without_canny --condition all --num 40
```

The API workflows in `workflows/` include the SDXL checkpoint names, ControlNet weights, condition prompts, denoising settings, and ControlNet strengths used for each condition. A command can be inspected without submitting jobs by adding `--dry-run`.

## Wan2.1 video generation

The following command is the main Wan2.1 generation entry point that was missing from the earlier repository release:

```bash
python scripts/generate_wan_videos.py \
  --variant full \
  --condition all \
  --num 40
```

It invokes the official Wan2.1 `generate.py` with the paper protocol:

```text
task                  i2v-14B
size                  1280*720
frame_num             49
sample_solver         unipc
sample_steps          20
sample_shift          5.0
sample_guide_scale    5.0
fps                   16 (when encoded)
```

Run structural ablations with the corresponding translated initial frames:

```bash
python scripts/generate_wan_videos.py --variant without_depth --condition all --num 40
python scripts/generate_wan_videos.py --variant without_canny --condition all --num 40
```

Run Direct Wan2.1-I2V, which bypasses terrain-weather transfer:

```bash
python scripts/generate_direct_wan.py --condition all --num 40
```

Existing outputs are skipped. Archiving is disabled by default and can be requested explicitly with `--archive`. An existing archive is never replaced unless `--overwrite-archive` is also supplied.

## Public I2V baselines

```bash
python scripts/generate_i2vgenxl.py --condition all --num 40
python scripts/generate_cogvideox.py --condition all --num 40
```

Both scripts use the same reference images and target prompts as the proposed approach. Their model outputs are converted to the common evaluation resolution. Install versions of Diffusers compatible with the respective upstream checkpoints.

## Preparing evaluation data

### ORFD real clips

Only RGB `image_data` folders from the ORFD training and testing splits are read. Raw files are not modified.

```bash
python evaluation/data/build_orfd_real_materials.py \
  --orfd-root /path/to/ORFD_Dataset_ICRA2022_ZIP \
  --output-root prepared/orfd_real_49f_160 \
  --clip-count 160 \
  --frames-per-clip 49 \
  --fid-frame-mode all
```

### Generated clips

Create a JSON object that maps each condition to its video directory:

```json
{
  "rainy_muddy": "/path/to/rainy_muddy/videos",
  "snowy_offroad": "/path/to/snowy_offroad/videos",
  "foggy_offroad": "/path/to/foggy_offroad/videos",
  "dusty_sandy": "/path/to/dusty_sandy/videos"
}
```

Then decode every video to the same 49-frame representation:

```bash
python evaluation/data/prepare_generated_videos.py \
  --sources-json configs/generated_sources.local.json \
  --output-root prepared/generated_videos_49f \
  --frames-per-clip 49 \
  --fps 16 \
  --width 1280 \
  --height 720 \
  --fid-frame-mode all
```

## Metrics

Use a separate evaluation environment if TensorFlow and the generation environment require incompatible CUDA packages.

```bash
pip install -r requirements-evaluation.txt
```

### FID

```bash
python evaluation/metrics/compute_fid.py \
  prepared/orfd_real_49f_160/real_frames/all \
  prepared/generated_videos_49f/generated_frames/all \
  --device cuda \
  --output-json outputs/fid_result.json
```

FID pools all four target conditions and compares 7,840 real frames with 7,840 generated frames.

### FVD

```bash
python evaluation/metrics/compute_fvd.py \
  prepared/orfd_real_49f_160/real_clips \
  prepared/generated_videos_49f/generated_clips \
  --frames-per-clip 49 \
  --resize 224 \
  --output-json outputs/fvd_result.json
```

FVD uses the TFHub DeepMind I3D Kinetics-400 feature extractor. Real and generated feature caches must use distinct names when evaluating multiple approaches.

### Static Rate

```bash
python evaluation/metrics/compute_static_rate.py \
  prepared/generated_videos_49f/generated_clips \
  --frames-per-clip 49 \
  --pair-count 47 \
  --static-threshold 0.5333 \
  --output-json outputs/static_rate_result.json
```

The script evaluates the first 48 frames of each clip. It reports both the mean Farneback Motion Score and the percentage of clips below the ORFD-derived threshold. Lower Static Rate is better.

## Downstream terrain-weather identification

Generated samples are used only for training augmentation. Validation and test splits must contain real images only.

```bash
python evaluation/downstream/curate_generated_images.py \
  --input-root /path/to/generated_initial_frames \
  --output-name curated_generated \
  --target-per-class 200 \
  --min-phash-distance 5
```

Run the real-only setting:

```bash
python evaluation/downstream/train_resnet18.py \
  --real-root /path/to/real_splits \
  --classes snowy_offroad dusty_sandy \
  --experiment-name real_only \
  --epochs 25 --batch-size 32 --seeds 0 1 2
```

Run real plus generated augmentation:

```bash
python evaluation/downstream/train_resnet18.py \
  --real-root /path/to/real_splits \
  --generated-root prepared/generated_curated/curated_generated \
  --classes snowy_offroad dusty_sandy \
  --experiment-name real_plus_generated \
  --epochs 25 --batch-size 32 --seeds 0 1 2
```

The training script reports accuracy, Macro-F1, class-wise F1, Worst-class F1, per-seed results, and a mean confusion matrix.

## Paper-to-code map

| Paper component | Reproduction entry point |
|---|---|
| Full terrain-weather transfer | `generate_first_frames.py --variant full` |
| Without depth control | `generate_first_frames.py --variant without_depth` |
| Without Canny control | `generate_first_frames.py --variant without_canny` |
| Proposed video generation | `generate_wan_videos.py --variant full` |
| Direct Wan2.1-I2V | `generate_direct_wan.py` |
| I2VGen-XL / CogVideoX baselines | `generate_i2vgenxl.py`, `generate_cogvideox.py` |
| FID / FVD / Static Rate | `evaluation/metrics/` |
| Downstream identification | `evaluation/downstream/` |

## Verification

```bash
python -m compileall scripts evaluation tests
python -m unittest discover -s tests -v
bash -n scripts/check_environment.sh
bash -n scripts/package_results.sh
```

## Acknowledgements

This code builds on the official releases of Wan2.1, ComfyUI, Stable Diffusion XL, ControlNet, Depth Anything V2, I2VGen-XL, CogVideoX, ORFD, PyTorch FID, and the DeepMind I3D feature extractor. Please cite the corresponding projects and papers when using this repository.

## Citation

The paper is currently under anonymous review. Citation metadata will be added after the review process.

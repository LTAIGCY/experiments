# Reproducibility Notes

## Fixed protocol

- Conditions: `rainy_muddy`, `snowy_offroad`, `foggy_offroad`, and `dusty_sandy`.
- Reference images: 40 shared images for every approach and condition.
- Output: 49 RGB frames at 1280 x 720 and 16 fps.
- Wan2.1: I2V-14B-720P, UniPC, 20 steps, shift 5.0, guidance scale 5.0.
- FID: all 49 frames from each of 160 real and 160 generated clips; four conditions pooled.
- FVD: 160 ORFD clips versus 160 generated clips, 49 frames per clip, I3D Kinetics-400 features.
- Static Rate: Farneback flow over the first 48 frames (47 pairs), resized to 256 x 144. A clip is static when its mean flow magnitude is below 0.5333.
- Downstream augmentation: generated images are added only to training; validation and test data remain real.

## External repositories

Clone external models outside this repository and point `configs/paths.local.yaml` to them:

- Wan2.1: https://github.com/Wan-Video/Wan2.1
- ComfyUI: https://github.com/comfyanonymous/ComfyUI
- ComfyUI ControlNet auxiliary preprocessors: https://github.com/Fannovel16/comfyui_controlnet_aux
- I2VGen-XL model: https://huggingface.co/ali-vilab/i2vgen-xl
- CogVideoX-5B-I2V model: https://huggingface.co/THUDM/CogVideoX-5b-I2V

Model weights, datasets, generated frames, and videos are intentionally not distributed in this repository.

The generation runs used Wan2.1 commit `9737cba9c1c3c4d04b33fcad41c111989865d315`. Apply `patches/wan2.1_offroad_negative_prompt.patch` to reproduce the off-road negative prompt used by the experiments.

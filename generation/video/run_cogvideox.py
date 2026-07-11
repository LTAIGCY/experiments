#!/usr/bin/env python3
"""Generate the CogVideoX-5B-I2V baseline from unmodified reference images."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from generation.common import (  # noqa: E402
    REPO_ROOT,
    load_configs,
    reference_images_for_run,
    selected_conditions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paths", type=Path, default=REPO_ROOT / "configs/paths.local.yaml"
    )
    parser.add_argument(
        "--experiment", type=Path, default=REPO_ROOT / "configs/experiment.yaml"
    )
    parser.add_argument("--condition", default="all")
    parser.add_argument("--num", type=int, default=40)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def convert_video(source: Path, destination: Path) -> None:
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-i",
            str(source),
            "-vf",
            "scale=1280:720,fps=16",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            str(destination),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    paths, experiment = load_configs(
        args.paths, args.experiment, allow_placeholders=args.dry_run
    )
    images = reference_images_for_run(paths["raw_images"], args.num, args.dry_run)
    if args.dry_run:
        for condition in selected_conditions(experiment, args.condition):
            condition_cfg = experiment["conditions"][condition]
            baseline = condition_cfg["baselines"]["cogvideox"]
            output_dir = paths["video_output_root"] / "cogvideox" / condition
            for index, image in enumerate(images):
                output = output_dir / f"CogVideoX-5B-I2V_{condition}_{index:03d}_3s.mp4"
                print(
                    f"[DRY RUN] {image} -> {output} "
                    f"(seed={baseline['seed_base'] + index}, frames=49, fps=16, native_size=720x480, "
                    "steps=50, guidance=6.0, normalized_size=1280x720)"
                )
        return

    import torch
    from diffusers import CogVideoXImageToVideoPipeline
    from diffusers.utils import export_to_video
    from PIL import Image

    pipeline = CogVideoXImageToVideoPipeline.from_pretrained(
        str(paths["cogvideox_model"]), torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipeline.enable_sequential_cpu_offload()
    pipeline.vae.enable_tiling()
    pipeline.vae.enable_slicing()
    for condition in selected_conditions(experiment, args.condition):
        condition_cfg = experiment["conditions"][condition]
        baseline = condition_cfg["baselines"]["cogvideox"]
        prompt = (
            condition_cfg["prompt"]
            if baseline.get("prompt_source") == "condition"
            else baseline["prompt"]
        )
        output_dir = paths["video_output_root"] / "cogvideox" / condition
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        generated = skipped = failed = 0
        for index, image_path in enumerate(images):
            output = output_dir / f"CogVideoX-5B-I2V_{condition}_{index:03d}_3s.mp4"
            temporary = output_dir / f".tmp_{index:03d}.mp4"
            if output.exists():
                skipped += 1
                continue
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB").resize(
                        (720, 480), Image.Resampling.LANCZOS
                    )
                result = pipeline(
                    image=image,
                    prompt=prompt,
                    num_videos_per_prompt=1,
                    num_inference_steps=50,
                    num_frames=49,
                    guidance_scale=6.0,
                    generator=torch.Generator(device="cuda").manual_seed(
                        baseline["seed_base"] + index
                    ),
                )
                export_to_video(result.frames[0], str(temporary), fps=16)
                convert_video(temporary, output)
                temporary.unlink(missing_ok=True)
                generated += 1
            except Exception as exc:
                failed += 1
                temporary.unlink(missing_ok=True)
                print(f"[ERROR] {condition} {index:03d}: {exc}")
        print(
            f"[SUMMARY] {condition}/CogVideoX: generated={generated}, skipped={skipped}, failed={failed}"
        )


if __name__ == "__main__":
    main()

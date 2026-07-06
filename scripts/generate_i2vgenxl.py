#!/usr/bin/env python3
"""Generate the I2VGen-XL baseline from unmodified reference images."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from common import REPO_ROOT, list_reference_images, load_configs, selected_conditions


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
            "ffmpeg",
            "-y",
            "-i",
            str(source),
            "-vf",
            "scale=1280:720,fps=8",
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
    paths, experiment = load_configs(args.paths, args.experiment)
    images = list_reference_images(paths["raw_images"], args.num)
    if args.dry_run:
        for condition in selected_conditions(experiment, args.condition):
            print(f"[DRY RUN] I2VGen-XL: {len(images)} images -> {condition}")
        return

    import torch
    from diffusers import I2VGenXLPipeline
    from diffusers.utils import export_to_video
    from PIL import Image, ImageOps

    pipeline = I2VGenXLPipeline.from_pretrained(
        str(paths["i2vgenxl_model"]),
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    pipeline.enable_model_cpu_offload()
    negative_prompt = (
        "vehicle, car, person, watermark, text, cartoon style, painting style, unrealistic image, "
        "overexposed image, camera shaking, sudden scene change, unrealistic motion"
    )

    for condition in selected_conditions(experiment, args.condition):
        prompt = experiment["conditions"][condition]["prompt"]
        output_dir = paths["video_output_root"] / "i2vgenxl" / condition
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        generated = skipped = failed = 0
        for index, image_path in enumerate(images):
            output = output_dir / f"I2VGen-XL_{condition}_{index:03d}_3s.mp4"
            temporary = output_dir / f".tmp_{index:03d}.mp4"
            if output.exists():
                skipped += 1
                continue
            try:
                with Image.open(image_path) as source:
                    image = ImageOps.fit(
                        source.convert("RGB"),
                        (1280, 704),
                        method=Image.Resampling.LANCZOS,
                    )
                result = pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=image,
                    height=704,
                    width=1280,
                    num_frames=24,
                    target_fps=8,
                    num_inference_steps=50,
                    guidance_scale=9.0,
                    generator=torch.Generator(device="cuda").manual_seed(
                        810000 + index
                    ),
                    decode_chunk_size=1,
                )
                export_to_video(result.frames[0], str(temporary), fps=8)
                convert_video(temporary, output)
                temporary.unlink(missing_ok=True)
                generated += 1
            except Exception as exc:
                failed += 1
                temporary.unlink(missing_ok=True)
                print(f"[ERROR] {condition} {index:03d}: {exc}")
        print(
            f"[SUMMARY] {condition}/I2VGen-XL: generated={generated}, skipped={skipped}, failed={failed}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate Wan2.1-I2V clips from terrain-weather-transferred initial frames."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from generation.common import (  # noqa: E402
    REPO_ROOT,
    create_archive,
    list_images,
    load_configs,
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
    parser.add_argument(
        "--variant", choices=("full", "without_depth", "without_canny"), default="full"
    )
    parser.add_argument("--condition", default="all")
    parser.add_argument("--num", type=int, default=40)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--overwrite-archive", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def wan_command(
    python: str,
    wan_root: Path,
    checkpoint: Path,
    image: Path,
    output: Path,
    prompt: str,
    seed: int,
    video: dict,
) -> list[str]:
    return [
        python,
        str(wan_root / "generate.py"),
        "--task",
        "i2v-14B",
        "--size",
        str(video["size"]),
        "--frame_num",
        str(video["frames"]),
        "--ckpt_dir",
        str(checkpoint),
        "--offload_model",
        str(bool(video["offload_model"])),
        "--ulysses_size",
        str(video["ulysses_size"]),
        "--ring_size",
        str(video["ring_size"]),
        "--image",
        str(image),
        "--prompt",
        prompt,
        "--save_file",
        str(output),
        "--sample_solver",
        str(video["sample_solver"]),
        "--sample_steps",
        str(video["sample_steps"]),
        "--sample_shift",
        str(video["sample_shift"]),
        "--sample_guide_scale",
        str(video["sample_guide_scale"]),
        "--base_seed",
        str(seed),
    ]


def main() -> None:
    args = parse_args()
    paths, experiment = load_configs(
        args.paths, args.experiment, allow_placeholders=args.dry_run
    )
    variant = experiment["variants"][args.variant]
    video = experiment["video"]
    wan_root = paths["wan_root"]
    checkpoint = paths["wan_checkpoint"]
    if not args.dry_run and not (wan_root / "generate.py").exists():
        raise FileNotFoundError(wan_root / "generate.py")

    for condition in selected_conditions(experiment, args.condition):
        cfg = experiment["conditions"][condition]
        source_dir = paths["first_frames_root"] / variant["output_label"] / condition
        suffix = variant["filename_suffix"]
        if args.dry_run and not source_dir.exists():
            selected = [
                source_dir
                / f"{cfg['first_prefix']}{suffix}_{index:03d}.png"
                for index in range(args.start_index, args.start_index + args.num)
            ]
        else:
            images = list_images(source_dir)
            selected = images[args.start_index : args.start_index + args.num]
        if len(selected) < args.num:
            raise RuntimeError(
                f"Only {len(selected)} source frames selected for {condition}; need {args.num}."
            )
        output_dir = (
            paths["video_output_root"] / "wan" / variant["output_label"] / condition
        )
        if not args.dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "prompt.txt").write_text(cfg["prompt"], encoding="utf-8")
        generated = skipped = failed = 0

        for offset, image in enumerate(selected, start=args.start_index):
            output = output_dir / f"Wan2.1_{condition}{suffix}_{offset:03d}_3s.mp4"
            if output.exists():
                skipped += 1
                continue
            command = wan_command(
                sys.executable,
                wan_root,
                checkpoint,
                image,
                output,
                cfg["prompt"],
                cfg["seed_bases"][args.variant] + offset,
                video,
            )
            if args.dry_run:
                print(shlex.join(command))
                continue
            env = os.environ.copy()
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            try:
                subprocess.run(command, cwd=wan_root, check=True, env=env)
                if not output.exists():
                    raise RuntimeError(
                        "Wan2.1 finished without creating the requested output."
                    )
                generated += 1
            except Exception as exc:
                failed += 1
                print(f"[ERROR] {condition} {offset:03d}: {exc}")
        print(
            f"[SUMMARY] {condition}/{args.variant}: generated={generated}, skipped={skipped}, failed={failed}"
        )

        if args.archive:
            archive = (
                paths["archive_root"]
                / f"Wan2.1_{condition}_{variant['output_label']}_{args.num}_clips.zip"
            )
            create_archive(output_dir, archive, args.overwrite_archive)
            print(f"[ARCHIVE] {archive}")


if __name__ == "__main__":
    main()

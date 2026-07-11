#!/usr/bin/env python3
"""Generate the Direct Wan2.1-I2V baseline from unmodified reference images."""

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
    load_configs,
    reference_images_for_run,
    selected_conditions,
)
from generation.video.run_wan import wan_command  # noqa: E402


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
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--overwrite-archive", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths, experiment = load_configs(
        args.paths, args.experiment, allow_placeholders=args.dry_run
    )
    raw_images = reference_images_for_run(paths["raw_images"], args.num, args.dry_run)
    wan_root = paths["wan_root"]
    checkpoint = paths["wan_checkpoint"]
    if not args.dry_run and not (wan_root / "generate.py").exists():
        raise FileNotFoundError(wan_root / "generate.py")

    for condition in selected_conditions(experiment, args.condition):
        cfg = experiment["conditions"][condition]
        output_dir = paths["video_output_root"] / "wan" / "direct" / condition
        if not args.dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "prompt.txt").write_text(cfg["prompt"], encoding="utf-8")
        generated = skipped = failed = 0
        for index, image in enumerate(raw_images):
            output = output_dir / f"Wan2.1_{condition}_{index:03d}_3s.mp4"
            if output.exists():
                skipped += 1
                continue
            seed = cfg["seed_bases"]["direct"] + index
            command = wan_command(
                sys.executable,
                wan_root,
                checkpoint,
                image,
                output,
                cfg["prompt"],
                seed,
                experiment["video"],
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
                print(f"[ERROR] {condition} {index:03d}: {exc}")
        print(
            f"[SUMMARY] {condition}/direct: generated={generated}, skipped={skipped}, failed={failed}"
        )
        if args.archive:
            archive = (
                paths["archive_root"]
                / f"Wan2.1_{condition}_direct_{args.num}_clips.zip"
            )
            create_archive(output_dir, archive, args.overwrite_archive)
            print(f"[ARCHIVE] {archive}")


if __name__ == "__main__":
    main()

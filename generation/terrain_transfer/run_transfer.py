#!/usr/bin/env python3
"""Generate terrain-weather-transferred initial frames through the ComfyUI API."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from urllib import parse, request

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
    parser.add_argument(
        "--variant", choices=("full", "without_depth", "without_canny"), required=True
    )
    parser.add_argument("--condition", default="all")
    parser.add_argument("--num", type=int, default=40)
    parser.add_argument("--api-base", default="http://127.0.0.1:8188")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_workflow(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def find_node(workflow: dict, class_type: str, input_name: str) -> str:
    for node_id, node in workflow.items():
        if node.get("class_type") == class_type and input_name in node.get(
            "inputs", {}
        ):
            return node_id
    raise RuntimeError(f"Cannot find {class_type} node with input {input_name!r}.")


def api_json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with request.urlopen(req, timeout=30) as response:
        return json.loads(response.read())


def wait_for_result(api_base: str, prompt_id: str, timeout: int) -> dict:
    started = time.time()
    while time.time() - started <= timeout:
        history = api_json(f"{api_base}/history/{prompt_id}")
        if prompt_id in history:
            return history[prompt_id]
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for ComfyUI prompt {prompt_id}")


def first_output_image(history: dict) -> dict:
    for node_output in history.get("outputs", {}).values():
        images = node_output.get("images", [])
        if images:
            return images[0]
    raise RuntimeError("ComfyUI completed without an image output.")


def download_output(api_base: str, image: dict, destination: Path) -> None:
    query = parse.urlencode(
        {
            "filename": image["filename"],
            "subfolder": image.get("subfolder", ""),
            "type": image.get("type", "output"),
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with request.urlopen(f"{api_base}/view?{query}", timeout=120) as response:
        destination.write_bytes(response.read())


def main() -> None:
    args = parse_args()
    paths, experiment = load_configs(
        args.paths, args.experiment, allow_placeholders=args.dry_run
    )
    raw_images = reference_images_for_run(paths["raw_images"], args.num, args.dry_run)
    variant = experiment["variants"][args.variant]
    workflow_root = REPO_ROOT / variant["workflow_dir"]

    if not args.dry_run:
        api_json(f"{args.api_base}/system_stats")

    for condition in selected_conditions(experiment, args.condition):
        condition_cfg = experiment["conditions"][condition]
        workflow_path = workflow_root / condition_cfg["workflows"][args.variant]
        workflow_template = load_workflow(workflow_path)
        load_node = find_node(workflow_template, "LoadImage", "image")
        save_node = find_node(workflow_template, "SaveImage", "filename_prefix")
        output_dir = paths["first_frames_root"] / variant["output_label"] / condition
        generated = skipped = failed = 0

        for index, source in enumerate(raw_images):
            suffix = variant["filename_suffix"]
            destination = (
                output_dir / f"{condition_cfg['first_prefix']}{suffix}_{index:03d}.png"
            )
            if not args.dry_run and destination.exists():
                skipped += 1
                continue
            workflow = copy.deepcopy(workflow_template)
            workflow[load_node]["inputs"]["image"] = source.name
            workflow[save_node]["inputs"]["filename_prefix"] = (
                f"{condition}_{args.variant}_{index:03d}"
            )
            if args.dry_run:
                transfer = condition_cfg["transfer"]
                active_controls = []
                if args.variant != "without_depth":
                    active_controls.append(f"depth={transfer['depth_strength']}")
                if args.variant != "without_canny":
                    active_controls.append(f"canny={transfer['canny_strength']}")
                print(
                    f"[DRY RUN] {source} -> {destination} using {workflow_path} "
                    f"(steps={transfer['steps']}, cfg={transfer['cfg']}, "
                    f"denoise={transfer['denoise']}, controls={'+'.join(active_controls)}, "
                    "workflow_seed=123456)"
                )
                continue
            try:
                prompt_id = api_json(f"{args.api_base}/prompt", {"prompt": workflow})[
                    "prompt_id"
                ]
                history = wait_for_result(args.api_base, prompt_id, args.timeout)
                download_output(args.api_base, first_output_image(history), destination)
                generated += 1
            except Exception as exc:
                failed += 1
                print(f"[ERROR] {condition} {index:03d}: {exc}")
        print(
            f"[SUMMARY] {condition}/{args.variant}: generated={generated}, skipped={skipped}, failed={failed}"
        )


if __name__ == "__main__":
    main()

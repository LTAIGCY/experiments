from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".md",
    ".patch",
    ".py",
    ".sh",
    ".txt",
    ".yaml",
    ".yml",
}


class RepositoryIntegrityTests(unittest.TestCase):
    def test_required_entry_points_exist(self) -> None:
        required = [
            "generation/terrain_transfer/run_transfer.py",
            "generation/video/run_wan.py",
            "generation/video/run_direct_wan.py",
            "generation/video/run_i2vgen_xl.py",
            "generation/video/run_cogvideox.py",
            "evaluation/data/build_orfd_real_materials.py",
            "evaluation/data/prepare_generated_videos.py",
            "evaluation/metrics/compute_fid.py",
            "evaluation/metrics/compute_fvd.py",
            "evaluation/metrics/compute_static_rate.py",
            "evaluation/downstream/curate_generated_images.py",
            "evaluation/downstream/train_resnet18.py",
            "results/paper_metrics.json",
            "results/downstream_runs.json",
            "results/downstream_selected_sha1.csv",
        ]
        missing = [relative for relative in required if not (ROOT / relative).is_file()]
        self.assertEqual(missing, [])

    def test_ablation_workflows_remove_the_intended_control(self) -> None:
        root = ROOT / "generation" / "terrain_transfer" / "workflows"
        for variant, expected_models in {
            "full": {"depth", "canny"},
            "without_depth": {"canny"},
            "without_canny": {"depth"},
        }.items():
            for path in (root / variant).glob("*.json"):
                workflow = json.loads(path.read_text(encoding="utf-8"))
                models = {
                    node["inputs"]["control_net_name"].lower()
                    for node in workflow.values()
                    if node.get("class_type") == "ControlNetLoader"
                }
                labels = {
                    label
                    for label in ("depth", "canny")
                    if any(label in model for model in models)
                }
                self.assertEqual(labels, expected_models, path.name)

    def test_reported_results_and_counts(self) -> None:
        metrics = json.loads(
            (ROOT / "results" / "paper_metrics.json").read_text(encoding="utf-8")
        )
        self.assertAlmostEqual(
            metrics["generation_metrics"]["Ours"]["fid"], 86.55550630753808
        )
        self.assertAlmostEqual(
            metrics["generation_metrics"]["Ours"]["fvd"], 779.4034712680113
        )
        self.assertAlmostEqual(
            metrics["downstream_binary"]["real_only"]["accuracy_percent"],
            89.44444444444444,
        )
        self.assertAlmostEqual(
            metrics["downstream_binary"]["real_plus_400_generated"][
                "accuracy_percent"
            ],
            98.88888888888889,
        )
        rows = (ROOT / "results" / "downstream_selected_sha1.csv").read_text(
            encoding="utf-8-sig"
        ).splitlines()
        self.assertEqual(len(rows) - 1, 400)

    def test_no_private_markers_or_large_artifacts(self) -> None:
        forbidden = [
            "Co" + "dex",
            "AI_" + "Experiments",
            "C:" + "\\Users\\" + "Gcy",
            "/root/" + "autodl-tmp",
            "connect." + "westb.seetacloud.com",
        ]
        violations: list[str] = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or any(
                part
                in {
                    ".git",
                    ".venv",
                    ".ruff_cache",
                    "__pycache__",
                    "outputs",
                    "prepared",
                    "archives",
                }
                for part in path.parts
            ):
                continue
            relative = path.relative_to(ROOT)
            if relative.as_posix() in {
                "configs/paths.local.yaml",
                "configs/generated_sources.local.json",
            }:
                continue
            if path.stat().st_size > 1_000_000:
                violations.append(f"large file: {relative}")
            if path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".pt", ".pth"}:
                violations.append(f"prohibited artifact: {relative}")
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            for marker in forbidden:
                if marker in text:
                    violations.append(f"private marker in {relative}: {marker}")
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from generation.common import create_archive, load_yaml, selected_conditions
from generation.video.run_wan import wan_command


ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = load_yaml(ROOT / "configs" / "experiment.yaml")

    def test_conditions_and_stage_one_parameters(self) -> None:
        expected = {
            "rainy_muddy": (35, 6.5, 0.8, 0.65, 0.25),
            "snowy_offroad": (35, 8.5, 0.8, 0.75, 0.15),
            "foggy_offroad": (35, 9.0, 0.85, 0.80, 0.45),
            "dusty_sandy": (35, 6.0, 0.8, 0.75, 0.60),
        }
        self.assertEqual(list(self.experiment["conditions"]), list(expected))
        for condition, values in expected.items():
            transfer = self.experiment["conditions"][condition]["transfer"]
            observed = (
                transfer["steps"],
                transfer["cfg"],
                transfer["denoise"],
                transfer["depth_strength"],
                transfer["canny_strength"],
            )
            self.assertEqual(observed, values)

    def test_full_workflows_match_declared_parameters(self) -> None:
        workflow_root = ROOT / "generation" / "terrain_transfer" / "workflows" / "full"
        for condition, condition_cfg in self.experiment["conditions"].items():
            workflow = json.loads(
                (workflow_root / condition_cfg["workflows"]["full"]).read_text(
                    encoding="utf-8"
                )
            )
            sampler = next(
                node for node in workflow.values() if node.get("class_type") == "KSampler"
            )
            controls = [
                node
                for node in workflow.values()
                if node.get("class_type") == "ControlNetApplyAdvanced"
            ]
            strengths = sorted(node["inputs"]["strength"] for node in controls)
            declared = condition_cfg["transfer"]
            self.assertEqual(sampler["inputs"]["steps"], declared["steps"])
            self.assertEqual(sampler["inputs"]["cfg"], declared["cfg"])
            self.assertEqual(sampler["inputs"]["denoise"], declared["denoise"])
            self.assertEqual(
                strengths,
                sorted([declared["depth_strength"], declared["canny_strength"]]),
            )

    def test_video_and_evaluation_protocol(self) -> None:
        video = self.experiment["video"]
        self.assertEqual(video["size"], "1280*720")
        self.assertEqual(video["frames"], 49)
        self.assertEqual(video["fps"], 16)
        self.assertEqual(video["sample_solver"], "unipc")
        self.assertEqual(video["sample_steps"], 20)
        self.assertEqual(video["sample_shift"], 5.0)
        self.assertEqual(video["sample_guide_scale"], 5.0)
        static = self.experiment["evaluation"]["static_rate"]
        self.assertEqual(static["evaluated_frames"], 48)
        self.assertEqual(static["adjacent_pairs"], 47)
        self.assertEqual(static["resize"], [256, 144])
        self.assertAlmostEqual(static["threshold"], 0.5332745841208925)

    def test_historical_baseline_seed_ranges(self) -> None:
        expected = {
            "rainy_muddy": (830000, 960000),
            "snowy_offroad": (820000, 980000),
            "foggy_offroad": (810000, 950000),
            "dusty_sandy": (840000, 940000),
        }
        for condition, (i2vgen_seed, cog_seed) in expected.items():
            baselines = self.experiment["conditions"][condition]["baselines"]
            self.assertEqual(baselines["i2vgen_xl"]["seed_base"], i2vgen_seed)
            self.assertEqual(baselines["cogvideox"]["seed_base"], cog_seed)

    def test_downstream_protocol(self) -> None:
        downstream = self.experiment["downstream"]
        self.assertEqual(downstream["classes"], ["snowy_offroad", "dusty_sandy"])
        self.assertEqual(downstream["real_per_class"], {"train": 40, "val": 10, "test": 30})
        self.assertEqual(downstream["generated_train_per_class"], 200)
        self.assertEqual(downstream["seeds"], [0, 1, 2])

    def test_condition_selection(self) -> None:
        self.assertEqual(
            selected_conditions(self.experiment, "snowy_offroad"), ["snowy_offroad"]
        )
        self.assertEqual(len(selected_conditions(self.experiment, "all")), 4)

    def test_wan_command_matches_protocol(self) -> None:
        command = wan_command(
            "python",
            Path("/wan"),
            Path("/checkpoint"),
            Path("input.png"),
            Path("output.mp4"),
            "prompt",
            7,
            self.experiment["video"],
        )
        joined = " ".join(command)
        for fragment in (
            "--task i2v-14B",
            "--size 1280*720",
            "--frame_num 49",
            "--sample_solver unipc",
            "--sample_steps 20",
            "--sample_shift 5.0",
            "--sample_guide_scale 5.0",
            "--base_seed 7",
        ):
            self.assertIn(fragment, joined)

    def test_archive_does_not_delete_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            item = source / "result.json"
            item.write_text("{}", encoding="utf-8")
            archive = create_archive(source, root / "archive.zip")
            self.assertTrue(archive.exists())
            self.assertTrue(item.exists())


if __name__ == "__main__":
    unittest.main()

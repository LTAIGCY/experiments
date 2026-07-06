from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import create_archive, load_yaml, selected_conditions  # noqa: E402
from generate_wan_videos import wan_command  # noqa: E402


class ConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.experiment = load_yaml(ROOT / "configs" / "experiment.yaml")

    def test_paper_conditions_and_video_shape(self) -> None:
        self.assertEqual(
            list(self.experiment["conditions"]),
            ["rainy_muddy", "snowy_offroad", "foggy_offroad", "dusty_sandy"],
        )
        self.assertEqual(self.experiment["video"]["size"], "1280*720")
        self.assertEqual(self.experiment["video"]["frames"], 49)
        self.assertEqual(self.experiment["video"]["fps"], 16)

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
        self.assertIn("--task i2v-14B", joined)
        self.assertIn("--size 1280*720", joined)
        self.assertIn("--frame_num 49", joined)
        self.assertIn("--sample_steps 20", joined)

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

    def test_image_discovery_does_not_enter_subdirectories(self) -> None:
        from common import list_images, list_reference_images

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw_000.png").write_bytes(b"top-level")
            nested = root / "examples"
            nested.mkdir()
            (nested / "example.png").write_bytes(b"nested")
            self.assertEqual([path.name for path in list_images(root)], ["raw_000.png"])
            (root / "frame000.png").write_bytes(b"unrelated")
            self.assertEqual(
                [path.name for path in list_reference_images(root, 1)],
                ["raw_000.png"],
            )


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_results as er  # noqa: E402


class ExportPathScrubTests(unittest.TestCase):
    def test_redacts_complete_path_fields_including_windows_paths_with_spaces(self):
        payload = {
            "data_dir": r"C:\Users\Example User\project\data\processed",
            "nested": {
                "output_dir": "/Users/example name/project/outputs",
            },
        }

        scrubbed = er.scrub(payload)

        self.assertEqual(scrubbed["data_dir"], "<local>")
        self.assertEqual(scrubbed["nested"]["output_dir"], "<local>")

    def test_redacts_separate_and_equals_style_command_path_arguments(self):
        command = [
            "train_models.py",
            "--data-dir",
            r"C:\Users\Example User\project\data",
            "--output-dir=/home/example name/project/outputs",
        ]

        self.assertEqual(
            er.scrub_command(command),
            [
                "train_models.py",
                "--data-dir",
                "<local>",
                "--output-dir=<local>",
            ],
        )

    def test_preserves_non_path_metadata(self):
        payload = {
            "dataset_builder_commit": "fd7b4c3",
            "command": ["train_models.py", "--model", "C"],
        }

        self.assertEqual(er.scrub(payload), payload)


if __name__ == "__main__":
    unittest.main()

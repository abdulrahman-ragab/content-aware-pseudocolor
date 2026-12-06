import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from src.dataImport.dataset_manager import DatasetManager
from test_dataset_gdrive import prepared_zip


def write_kaggle_fixture(directory: Path) -> None:
    with ZipFile(directory / "data.zip", "w") as archive:
        archive.writestr(
            "Data_Entry_2017.csv",
            "Image Index,Patient ID,Follow-up #\na.png,1,0\nb.png,1,1\nc.png,2,0\n",
        )
        archive.writestr(
            "BBox_List_2017.csv", "Image Index,Finding Label\na.png,Mass\n"
        )
        for name in "abc":
            archive.writestr(f"images_001/images/{name}.png", name)


class DatasetManagerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "my_dataset"

    def test_drive_ensure_installs_cached_zip_then_reuses_dataset(self):
        archive = self.root / "my_dataset.zip"
        archive.write_bytes(prepared_zip())
        manager = DatasetManager("drive", self.output, archive=archive)
        with patch("src.dataImport.dataset_gdrive.requests.Session") as session:
            first = manager.ensure()
            with patch.object(manager, "fetch") as fetch:
                second = manager.ensure()
        session.assert_not_called()
        fetch.assert_not_called()
        self.assertEqual(first, second)
        self.assertEqual(first["one_per_patient_images"], 2)

    def test_kaggle_ensure_downloads_extracts_and_builds(self):
        manager = DatasetManager(
            "kaggle", self.output,
            archive=self.root / "dl" / "data.zip",
            extracted_dir=self.root / "extracted",
        )
        with patch(
            "src.dataImport.dataset_download._download_from_kaggle",
            side_effect=write_kaggle_fixture,
        ):
            summary = manager.ensure()
        self.assertEqual(summary["bounding_box_images"], 1)
        self.assertEqual(summary["one_per_patient_images"], 2)
        self.assertEqual(manager.validate(), summary)

    def test_invalid_requests_fail_before_any_download(self):
        with self.assertRaisesRegex(ValueError, "drive source"):
            DatasetManager("kaggle", self.output, drive_url="1AbCdEfGhIjKlMnOp")
        with self.assertRaisesRegex(ValueError, "Google Drive"):
            DatasetManager("drive", self.output, drive_url="https://example.com/file")
        overlapping = DatasetManager(
            "kaggle", self.output,
            archive=self.root / "dl" / "data.zip",
            extracted_dir=self.output / "extracted",
        )
        with patch("src.dataImport.dataset_download._download_from_kaggle") as download:
            with self.assertRaisesRegex(ValueError, "overlap"):
                overlapping.ensure()
        download.assert_not_called()

    def test_prepare_never_overwrites_existing_output(self):
        self.output.mkdir()
        manager = DatasetManager("drive", self.output, archive=self.root / "x.zip")
        with self.assertRaises(FileExistsError):
            manager.prepare()

    def test_cli_works_when_only_src_is_shipped(self):
        project_root = Path(__file__).resolve().parents[1]
        shutil.copytree(
            project_root / "src", self.root / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        drive_archive = self.root / "drive.zip"
        drive_archive.write_bytes(prepared_zip())
        kaggle_dir = self.root / "kaggle"
        kaggle_dir.mkdir()
        write_kaggle_fixture(kaggle_dir)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("MY_DATASET_DRIVE_URL", None)

        def run_cli(invocation, *args):
            result = subprocess.run(
                [sys.executable, *invocation, *args],
                cwd=self.root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        script = [str(self.root / "src" / "main.py")]
        module = ["-m", "src.main"]
        drive_output = self.root / "drive_dataset"
        kaggle_output = self.root / "kaggle_dataset"
        run_cli(
            script, "dataset", "prepare", "--source", "drive",
            "--archive", str(drive_archive), "--output-dir", str(drive_output),
        )
        run_cli(module, "dataset", "validate", "--dataset-dir", str(drive_output))
        run_cli(
            module, "dataset", "prepare", "--source", "kaggle",
            "--archive", str(kaggle_dir / "data.zip"),
            "--extracted-dir", str(self.root / "extracted"),
            "--output-dir", str(kaggle_output),
        )
        run_cli(script, "dataset", "validate", "--dataset-dir", str(kaggle_output))
        self.assertTrue((drive_output / "one_per_patient" / "images" / "c.png").is_file())
        self.assertTrue((kaggle_output / "one_per_patient" / "images" / "c.png").is_file())
        run_cli(
            ["-m", "src.dataImport.dataset_gdrive"],
            "--archive", str(drive_archive), "--output-dir", str(self.root / "drive_module"),
        )
        for stage in ("dataset_download", "dataset_extract", "dataset_build"):
            run_cli([str(self.root / "src" / "dataImport" / (stage + ".py"))], "--help")
            run_cli(["-m", "src.dataImport." + stage], "--help")


if __name__ == "__main__":
    unittest.main()

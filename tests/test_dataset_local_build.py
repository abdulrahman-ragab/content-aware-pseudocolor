import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile

from src.dataImport.dataset_download import download_dataset
from dataset_local_build import build_local_dataset


class LocalDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "download" / "data.zip"
        self.extracted = self.root / "extracted"
        self.output = self.root / "my_dataset"

    def write_fixture(self, directory):
        with ZipFile(directory / "data.zip", "w") as archive:
            archive.writestr(
                "Data_Entry_2017.csv",
                "Image Index,Patient ID,Follow-up #,Finding Labels\n"
                "a.png,1,0,Mass\n"
                "b.png,1,1,No Finding\n"
                "c.png,2,0,Nodule\n"
                "d.png,3,2,No Finding\n"
                "e.png,3,1,No Finding\n",
            )
            archive.writestr(
                "BBox_List_2017.csv",
                "Image Index,Finding Label,x,y,w,h\n"
                "a.png,Mass,1,2,3,4\n"
                "a.png,Nodule,5,6,7,8\n"
                "c.png,Nodule,1,2,3,4\n",
            )
            for name in "abcde":
                archive.writestr(f"images_001/images/{name}.png", name.encode())

    def test_pipeline_downloads_extracts_and_builds_on_small_fixture(self):
        with patch(
            "src.dataImport.dataset_download._download_from_kaggle",
            side_effect=self.write_fixture,
        ) as download:
            summary = build_local_dataset(self.archive, self.extracted, self.output)
        download.assert_called_once()
        self.assertEqual(summary["bounding_box_images"], 2)
        self.assertEqual(summary["bounding_box_annotation_rows"], 3)
        self.assertEqual(summary["one_per_patient_images"], 2)
        self.assertEqual(summary["patients_without_non_bbox_image"], 1)
        self.assertEqual(summary["cohort_overlap"], 0)
        self.assertEqual(
            {p.name for p in (self.output / "one_per_patient/images").iterdir()},
            {"b.png", "e.png"},
        )
        self.assertEqual(
            (self.output / "one_per_patient/images/e.png").read_bytes(), b"e"
        )
        metadata = self.output / "bounding_box_images/metadata/BBox_List_2017.csv"
        with metadata.open(newline="", encoding="utf-8") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 3)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["summary"], summary)

    def test_existing_archive_is_reused_without_authentication(self):
        self.archive.parent.mkdir()
        self.write_fixture(self.archive.parent)
        with patch("src.dataImport.dataset_download._download_from_kaggle") as download:
            first = build_local_dataset(self.archive, self.extracted, self.output)
            second = build_local_dataset(
                self.archive, self.extracted, self.root / "second_dataset"
            )
        download.assert_not_called()
        self.assertEqual(first, second)
        self.assertEqual(
            (self.output / "manifest.json").read_bytes(),
            (self.root / "second_dataset/manifest.json").read_bytes(),
        )

    def test_existing_dataset_fails_before_download_or_extraction(self):
        self.output.mkdir()
        with patch("src.dataImport.dataset_manager.download_dataset") as download:
            with self.assertRaises(FileExistsError):
                build_local_dataset(self.archive, self.extracted, self.output)
        download.assert_not_called()
        self.assertFalse(self.extracted.exists())

    def test_overlapping_paths_fail_before_download(self):
        with patch("src.dataImport.dataset_manager.download_dataset") as download:
            with self.assertRaises(ValueError):
                build_local_dataset(
                    self.archive, self.extracted, self.extracted / "dataset"
                )
        download.assert_not_called()

    def test_missing_manifest_summary_reports_error(self):
        self.output.mkdir()
        (self.output / "manifest.json").write_text("{}", encoding="utf-8")
        with patch("src.dataImport.dataset_manager.DatasetManager.create", return_value={}):
            with self.assertRaisesRegex(ValueError, "manifest"):
                build_local_dataset(self.archive, self.extracted, self.output)

    def test_invalid_cached_archive_is_not_silently_replaced(self):
        self.archive.parent.mkdir()
        self.archive.write_bytes(b"incomplete")
        with patch("src.dataImport.dataset_download._download_from_kaggle") as download:
            with self.assertRaises(BadZipFile):
                download_dataset(self.archive)
        download.assert_not_called()
        self.assertEqual(self.archive.read_bytes(), b"incomplete")

    def test_failed_download_does_not_publish_partial_archive(self):
        def fail(directory):
            (directory / "data.zip").write_bytes(b"partial")
            raise OSError("download interrupted")

        with patch(
            "src.dataImport.dataset_download._download_from_kaggle", side_effect=fail
        ):
            with self.assertRaisesRegex(OSError, "interrupted"):
                download_dataset(self.archive)
        self.assertFalse(self.archive.exists())
        self.assertEqual(list(self.archive.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

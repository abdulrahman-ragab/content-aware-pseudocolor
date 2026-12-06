import csv
import tempfile
import unittest
from pathlib import Path

from src.dataImport.dataset_build import build_dataset


class DatasetBuildTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.image_dir = self.source / "images_001" / "images"
        self.image_dir.mkdir(parents=True)
        self.entry_path = self.source / "Data_Entry_2017.csv"
        self.bbox_path = self.source / "BBox_List_2017.csv"
        self.output = self.root / "my_dataset"

        self.entries = [
            ("p1_box.png", "1", "0", "Effusion"),
            ("p1_normal.png", "1", "1", "No Finding"),
            ("p2_normal.png", "2", "0", "No Finding"),
            ("p3_box.png", "3", "0", "Mass"),
            ("p4_box.png", "4", "0", "Nodule"),
            ("p4_normal.png", "4", "2", "No Finding"),
        ]
        with self.entry_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["Image Index", "Patient ID", "Follow-up #", "Finding Labels"]
            )
            for filename, patient, followup, label in self.entries:
                writer.writerow([filename, patient, followup, label])
                (self.image_dir / filename).write_bytes(filename.encode())

        with self.bbox_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Image Index", "Finding Label", "x", "y", "w", "h"])
            writer.writerow(["p1_box.png", "Effusion", 1, 2, 3, 4])
            writer.writerow(["p3_box.png", "Mass", 5, 6, 7, 8])
            writer.writerow(["p4_box.png", "Nodule", 9, 10, 11, 12])

    def test_builds_disjoint_cohorts_and_filtered_metadata(self):
        result = build_dataset(self.source, self.output)
        bbox_images = {
            path.name
            for path in (self.output / "bounding_box_images" / "images").glob("*.png")
        }
        patient_images = {
            path.name
            for path in (self.output / "one_per_patient" / "images").glob("*.png")
        }

        self.assertEqual(bbox_images, {"p1_box.png", "p3_box.png", "p4_box.png"})
        self.assertEqual(
            patient_images, {"p1_normal.png", "p2_normal.png", "p4_normal.png"}
        )
        self.assertFalse(bbox_images & patient_images)
        self.assertEqual(result["patients_without_non_bbox_image"], 1)

        patient_csv = self.output / "one_per_patient" / "metadata" / "Data_Entry_2017.csv"
        with patient_csv.open(encoding="utf-8", newline="") as stream:
            patient_rows = list(csv.DictReader(stream))
        self.assertEqual(
            {row["Patient ID"] for row in patient_rows}, {"1", "2", "4"}
        )

        bbox_csv = self.output / "bounding_box_images" / "metadata" / "BBox_List_2017.csv"
        with bbox_csv.open(encoding="utf-8", newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 3)

    def test_refuses_to_overwrite_existing_output(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            build_dataset(self.source, self.output)


if __name__ == "__main__":
    unittest.main()

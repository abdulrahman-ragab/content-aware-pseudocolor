import tempfile
import unittest
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

from src.dataImport.dataset_extract import extract_archive


class DatasetExtractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.archive_path = self.root / "sample.zip"
        self.output = self.root / "extracted"

    def create_archive(self, members):
        with ZipFile(self.archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for name, content in members.items():
                archive.writestr(name, content)

    def test_extracts_nested_files_and_resumes_after_corruption(self):
        contents = {
            "metadata/dataset.csv": b"image,patient\nimage.png,1\n",
            "images_001/images/image.png": b"sample image data",
            "empty.txt": b"",
        }
        self.create_archive(contents)

        self.assertEqual(extract_archive(self.archive_path, self.output), 3)
        for name, expected in contents.items():
            self.assertEqual((self.output / name).read_bytes(), expected)

        image_path = self.output / "images_001" / "images" / "image.png"
        image_path.write_bytes(b"X" * len(contents["images_001/images/image.png"]))
        self.assertEqual(extract_archive(self.archive_path, self.output), 3)
        self.assertEqual(
            image_path.read_bytes(), contents["images_001/images/image.png"]
        )

    def test_rejects_parent_traversal_without_writing_outside_destination(self):
        self.create_archive({"../outside.txt": b"do not write"})
        with self.assertRaisesRegex(ValueError, "Unsafe ZIP member path"):
            extract_archive(self.archive_path, self.output)
        self.assertFalse((self.root / "outside.txt").exists())

    def test_rejects_windows_style_paths(self):
        for unsafe in [r"..\outside.txt", r"C:\outside.txt"]:
            with self.subTest(member=unsafe):
                self.create_archive({unsafe: b"do not write"})
                with self.assertRaisesRegex(ValueError, "Unsafe ZIP member path"):
                    extract_archive(self.archive_path, self.output)

    def test_rejects_symlink_members(self):
        with ZipFile(self.archive_path, "w") as archive:
            member = ZipInfo("link")
            member.create_system = 3
            member.external_attr = (0o120777 << 16)
            archive.writestr(member, "target")
        with self.assertRaisesRegex(ValueError, "symlink"):
            extract_archive(self.archive_path, self.output)

    def test_missing_and_invalid_archives_report_errors(self):
        with self.assertRaises(FileNotFoundError):
            extract_archive(self.root / "missing.zip", self.output)

        self.archive_path.write_bytes(b"not a zip")
        with self.assertRaises(BadZipFile):
            extract_archive(self.archive_path, self.output)


if __name__ == "__main__":
    unittest.main()

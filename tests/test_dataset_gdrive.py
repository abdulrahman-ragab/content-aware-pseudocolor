import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from src.dataImport.dataset_gdrive import (
    download_drive_archive,
    parse_drive_file_id,
    prepare_from_drive,
)
from src.dataImport.dataset_validate import validate_prepared_dataset
from src.main import main


FILE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
CONFIRM_PAGE = (
    '<html><form id="download-form" action="https://drive.usercontent.google.com/download">'
    f'<input type="hidden" name="id" value="{FILE_ID}">'
    '<input type="hidden" name="export" value="download">'
    '<input type="hidden" name="confirm" value="t">'
    '<input type="hidden" name="uuid" value="abc"></form></html>'
)


class FakeResponse:
    def __init__(self, body: bytes, content_type: str, status: int = 200):
        self.status_code = status
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
        self.text = body.decode("utf-8", "replace")
        self._body = body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise AssertionError("unexpected HTTP error")

    def iter_content(self, size):
        stream = io.BytesIO(self._body)
        return iter(lambda: stream.read(size), b"")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def prepared_zip(prefix: str = "my_dataset/", skip: str | None = None) -> bytes:
    files = {
        "bounding_box_images/metadata/Data_Entry_2017.csv":
            "Image Index,Patient ID,Follow-up #\na.png,1,0\n",
        "bounding_box_images/metadata/BBox_List_2017.csv":
            "Image Index,Finding Label,x\na.png,Mass,1\na.png,Nodule,2\n",
        "one_per_patient/metadata/Data_Entry_2017.csv":
            "Image Index,Patient ID,Follow-up #\nb.png,1,1\nc.png,2,0\n",
        "bounding_box_images/images/a.png": "a",
        "one_per_patient/images/b.png": "b",
        "one_per_patient/images/c.png": "c",
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            if name != skip:
                archive.writestr(prefix + name, content)
    return buffer.getvalue()


class DriveDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "download" / "my_dataset.zip"
        self.output = self.root / "my_dataset"

    def mock_session(self, *responses):
        session = MagicMock()
        session.get.side_effect = list(responses)
        session.__enter__.return_value = session
        return patch("src.dataImport.dataset_gdrive.requests.Session", return_value=session), session

    def test_file_id_is_parsed_from_share_links_and_bare_ids(self):
        for value in [
            f"https://drive.google.com/file/d/{FILE_ID}/view?usp=sharing",
            f"https://drive.google.com/open?id={FILE_ID}",
            f"https://drive.google.com/uc?export=download&id={FILE_ID}",
            FILE_ID,
        ]:
            with self.subTest(value=value):
                self.assertEqual(parse_drive_file_id(value), FILE_ID)
        with self.assertRaises(ValueError):
            parse_drive_file_id(f"https://example.com/file/d/{FILE_ID}/view")

    def test_large_file_confirmation_is_followed_and_dataset_installed(self):
        patcher, session = self.mock_session(
            FakeResponse(CONFIRM_PAGE.encode(), "text/html; charset=utf-8"),
            FakeResponse(prepared_zip(), "application/zip"),
        )
        with patcher:
            summary = prepare_from_drive(
                f"https://drive.google.com/file/d/{FILE_ID}/view", self.archive, self.output
            )
        confirm_call = session.get.call_args_list[1]
        self.assertEqual(confirm_call.args[0], "https://drive.usercontent.google.com/download")
        self.assertEqual(confirm_call.kwargs["params"]["confirm"], "t")
        self.assertEqual(summary["bounding_box_images"], 1)
        self.assertEqual(summary["bounding_box_annotation_rows"], 2)
        self.assertEqual(summary["one_per_patient_images"], 2)
        self.assertEqual((self.output / "one_per_patient/images/c.png").read_text(), "c")
        acquisition = json.loads((self.output / "acquisition.json").read_text())
        self.assertEqual(acquisition["drive_file_id"], FILE_ID)
        self.assertTrue(self.archive.is_file())
        self.assertEqual(
            [p.name for p in self.root.iterdir() if p.name.startswith(".")], []
        )

    def test_unshared_file_fails_with_sharing_hint_and_publishes_nothing(self):
        patcher, _ = self.mock_session(FakeResponse(b"not found", "text/html", 404))
        with patcher, self.assertRaisesRegex(RuntimeError, "Anyone with the link"):
            download_drive_archive(FILE_ID, self.archive)
        self.assertEqual(list(self.archive.parent.iterdir()), [])

    def test_prepare_from_drive_uses_environment_link(self):
        patcher, session = self.mock_session(FakeResponse(prepared_zip(), "application/zip"))
        with patch.dict("os.environ", {"MY_DATASET_DRIVE_URL": FILE_ID}), patcher:
            prepare_from_drive(None, self.archive, self.output)
        self.assertEqual(session.get.call_args.kwargs["params"]["id"], FILE_ID)
        acquisition = json.loads((self.output / "acquisition.json").read_text())
        self.assertEqual(acquisition["drive_file_id"], FILE_ID)

    def test_archive_without_prepared_layout_is_rejected(self):
        patcher, _ = self.mock_session(
            FakeResponse(
                prepared_zip(skip="one_per_patient/metadata/Data_Entry_2017.csv"),
                "application/zip",
            )
        )
        with patcher, self.assertRaisesRegex(ValueError, "not a prepared my_dataset"):
            prepare_from_drive(FILE_ID, self.archive, self.output)
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.output.exists())

    def test_validation_detects_missing_images(self):
        with ZipFile(io.BytesIO(prepared_zip(prefix="", skip="one_per_patient/images/c.png"))) as z:
            z.extractall(self.output)
        with self.assertRaisesRegex(ValueError, "1 listed images missing"):
            validate_prepared_dataset(self.output)

    def test_cli_installs_cached_archive_without_network(self):
        self.archive.parent.mkdir()
        self.archive.write_bytes(prepared_zip(prefix=""))
        with patch("src.dataImport.dataset_gdrive.requests.Session") as session:
            code = main([
                "dataset", "prepare", "--source", "drive",
                "--archive", str(self.archive), "--output-dir", str(self.output),
            ])
        self.assertEqual(code, 0)
        session.assert_not_called()
        self.assertTrue((self.output / "bounding_box_images/images/a.png").is_file())
        # A second run reuses the validated dataset rather than failing or overwriting.
        self.assertEqual(main(["dataset", "validate", "--dataset-dir", str(self.output)]), 0)

    def test_cli_drive_route_requires_link_or_cached_archive(self):
        with patch.dict("os.environ", {}, clear=False) as environment:
            environment.pop("MY_DATASET_DRIVE_URL", None)
            code = main([
                "dataset", "prepare", "--source", "drive",
                "--archive", str(self.archive), "--output-dir", str(self.output),
            ])
        self.assertEqual(code, 1)
        self.assertFalse(self.output.exists())

    def test_prepare_from_drive_refuses_existing_dataset_before_download(self):
        with ZipFile(io.BytesIO(prepared_zip(prefix=""))) as archive:
            archive.extractall(self.output)
        with patch("src.dataImport.dataset_gdrive.requests.Session") as session:
            for link in (FILE_ID, "invalid"):
                with self.subTest(link=link), self.assertRaises(FileExistsError):
                    prepare_from_drive(link, self.archive, self.output)
        session.assert_not_called()


if __name__ == "__main__":
    unittest.main()

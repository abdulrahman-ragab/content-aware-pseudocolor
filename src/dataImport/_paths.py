"""Default paths shared by dataset acquisition and preparation."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "my_dataset"
DEFAULT_ARCHIVE = PROJECT_ROOT / "data" / "dataset" / "nih_chest_xray" / "data.zip"
DEFAULT_EXTRACTED = DEFAULT_ARCHIVE.parent / "extracted"
DEFAULT_DRIVE_ARCHIVE = PROJECT_ROOT / "data" / "dataset" / "my_dataset.zip"


def require_new_output(output_dir: Path) -> None:
    """Refuse to replace an existing dataset path."""
    if output_dir.exists():
        raise FileExistsError(
            f"Dataset already exists: {output_dir}. "
            "Choose a new output folder; existing data is never overwritten."
        )

"""Private paths relative to the repository root. Imports never create files."""

from pathlib import Path

PRIVATE = Path("internal-docs")
ARTIFACTS = PRIVATE / "artifacts"
RECONSTRUCTION = ARTIFACTS / "reconstruction"
SIGNALS = ARTIFACTS / "signals"
ANNOTATIONS = ARTIFACTS / "annotations"
TURNS = ARTIFACTS / "turns"
ARCHIVED_SOURCE = PRIVATE / "archive" / "source" / "reconstruction"
DATASET = ARTIFACTS / "dataset"

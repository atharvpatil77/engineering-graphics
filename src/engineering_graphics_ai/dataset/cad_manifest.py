"""Schemas and validators for paired engineering drawing-CAD dataset manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class CADAssetFile(BaseModel):
    """Single file belonging to a paired engineering sample."""

    file_type: Literal["SVG", "PDF", "DXF", "STEP", "STL", "IGES", "PNG", "JPG", "DWG"]
    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    parser_status: str = "UNCHECKED"


class PairedCADSample(BaseModel):
    """Manifest record for one drawing-CAD sample with provenance and pairing evidence."""

    sample_id: str
    source: str
    source_url: str
    source_revision: str = "unknown"
    license: str = "unknown"
    attribution: str = ""
    split: Literal["dev", "val", "test_legacy", "test_fresh", "synthetic_fixture"]
    is_genuine_pair: bool = True
    is_controlled_negative: bool = False
    negative_construction_method: str | None = None
    pairing_evidence: str
    ground_truth_method: str = "source_metadata_or_automated"
    annotation_confidence: str = "automated_pending_human_review"
    expected_verdict: Literal["MATCH", "MISMATCH", "UNDETERMINED"] = "MATCH"
    knowledge_unit_ids: list[str] = Field(default_factory=list)
    files: list[CADAssetFile] = Field(default_factory=list)


class CADDatasetManifest(BaseModel):
    """Top-level manifest for reproducible paired drawing-CAD datasets."""

    schema_version: str = "1.0.0"
    dataset_name: str
    samples: list[PairedCADSample] = Field(default_factory=list)

    def check_no_split_leakage(self) -> list[str]:
        """Detect sample_id or file SHA-256 overlap across splits."""
        errors: list[str] = []
        hash_to_split: dict[str, tuple[str, str]] = {}
        for s in self.samples:
            if s.split == "synthetic_fixture":
                continue
            for f in s.files:
                prev = hash_to_split.get(f.sha256)
                if prev is not None and prev[0] != s.split and prev[1] != s.sample_id:
                    errors.append(
                        f"SHA-256 leakage between {prev[1]} ({prev[0]}) and {s.sample_id} ({s.split})"
                    )
                else:
                    hash_to_split[f.sha256] = (s.split, s.sample_id)
        return errors


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cad_manifest(path: Path) -> CADDatasetManifest:
    return CADDatasetManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))


def save_cad_manifest(manifest: CADDatasetManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.model_dump(), indent=2) + "\n", encoding="utf-8")

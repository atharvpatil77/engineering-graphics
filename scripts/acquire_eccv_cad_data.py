"""Idempotent selective acquisition script for ECCV 2026 CAD Challenge paired data.

Queries repository metadata via Hugging Face Hub API without cloning full large datasets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "jingwei-xu-00/eccv2026-cad-challenge-data"
TARGET_DIR = Path("data/raw/eccv2026_cad_challenge")


def main(max_pairs: int = 18) -> int:
    api = HfApi()
    try:
        info = api.dataset_info(REPO_ID)
    except Exception as exc:
        print(f"BLOCKED_OR_UNAVAILABLE: Could not inspect {REPO_ID}: {exc}")
        return 1

    print(f"Dataset: {info.id}")
    print(f"Revision (sha): {info.sha}")
    siblings = [s.rfilename for s in (info.siblings or [])]
    print(f"Total listed files: {len(siblings)}")

    # Group files by stem when SVG/PDF/DXF/STEP coexist
    by_stem: dict[str, dict[str, str]] = {}
    for fname in siblings:
        p = Path(fname)
        ext = p.suffix.lower()
        if ext in {".svg", ".pdf", ".dxf", ".step", ".stp"}:
            stem = str(p.with_suffix(""))
            by_stem.setdefault(stem, {})[ext.lstrip(".").replace("stp", "step")] = fname

    paired = {k: v for k, v in by_stem.items() if "dxf" in v and "step" in v}
    print(f"Complete DXF+STEP pairs found: {len(paired)}")

    meta = {
        "repo_id": REPO_ID,
        "revision": info.sha,
        "total_files": len(siblings),
        "paired_dxf_step_count": len(paired),
        "sample_filenames": siblings[:25],
    }
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    (TARGET_DIR / "repo_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    selected = list(sorted(paired.items()))[:max_pairs]
    downloaded = 0
    for stem, exts in selected:
        for ext, rel in exts.items():
            hf_hub_download(
                repo_id=REPO_ID,
                filename=rel,
                repo_type="dataset",
                revision=info.sha,
                local_dir=str(TARGET_DIR),
            )
            downloaded += 1
    print(f"Downloaded {downloaded} files across {len(selected)} paired sample(s).")
    return 0


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 18
    raise SystemExit(main(n))

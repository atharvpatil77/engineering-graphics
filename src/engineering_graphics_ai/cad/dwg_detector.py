"""DWG format header detection and honest conversion guidance.

Never claims that a recognized DWG header constitutes successful geometry parsing.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

DWG_VERSION_MAP: dict[bytes, str] = {
    b"AC1006": "R10",
    b"AC1009": "R11/R12",
    b"AC1012": "R13",
    b"AC1014": "R14",
    b"AC1015": "AutoCAD 2000/2000i/2002",
    b"AC1018": "AutoCAD 2004/2005/2006",
    b"AC1021": "AutoCAD 2007/2008/2009",
    b"AC1024": "AutoCAD 2010/2011/2012",
    b"AC1027": "AutoCAD 2013/2014/2015/2016/2017",
    b"AC1032": "AutoCAD 2018-2026",
}


def detect_dwg(data: bytes, filename: str = "upload.dwg") -> dict[str, Any]:
    """Inspect a DWG binary header without claiming geometry extraction."""
    header = data[:6]
    version = DWG_VERSION_MAP.get(header)
    converter = find_dwg_converter()
    return {
        "filename": filename,
        "format": "DWG",
        "header_magic": header.decode("ascii", errors="replace"),
        "dwg_header_recognized": version is not None,
        "dwg_version": version or "UNKNOWN",
        "geometry_parsed": False,
        "parser_status": "HEADER_ONLY_UNSUPPORTED_GEOMETRY",
        "converter_available": converter is not None,
        "converter_path": converter,
        "conversion_instructions": (
            "Native DWG geometry parsing is not bundled in this runtime. "
            "Export the file to DXF (R2018 ASCII DXF recommended) using AutoCAD "
            "(SAVEAS -> DXF), LibreCAD, or ODA File Converter, then upload the DXF."
        ),
    }


def find_dwg_converter() -> str | None:
    """Return path to a legitimate installed DWG->DXF converter if available."""
    for exe in ("ODAFileConverter", "dwg2dxf", "qcad"):
        found = shutil.which(exe)
        if found:
            return found
    common_paths = [
        Path(r"C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe"),
    ]
    for path in common_paths:
        if path.is_file():
            return str(path)
    return None

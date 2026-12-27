"""CAD parsing package for DXF, DWG detection, STEP, STL, and IGES."""

from engineering_graphics_ai.cad.dwg_detector import detect_dwg, find_dwg_converter
from engineering_graphics_ai.cad.dxf_analyzer import analyze_dxf_bytes
from engineering_graphics_ai.cad.iges_analyzer import analyze_iges_bytes
from engineering_graphics_ai.cad.step_analyzer import analyze_step_bytes, has_opencascade_backend
from engineering_graphics_ai.cad.stl_analyzer import analyze_stl_bytes

__all__ = [
    "analyze_dxf_bytes",
    "analyze_iges_bytes",
    "analyze_step_bytes",
    "analyze_stl_bytes",
    "detect_dwg",
    "find_dwg_converter",
    "has_opencascade_backend",
]

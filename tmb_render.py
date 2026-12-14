"""Run maps_main for a location, tolerating an empty/in-progress working-tree map_layers.py.

If the local map_layers.py lacks ElevationLayer (e.g. mid-refactor), the last committed
version is loaded from git into sys.modules instead. Nothing on disk is modified.

Usage:
    python tmb_render.py "Mont Blanc TMB"
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _ensure_map_layers():
    try:
        import map_layers
        if hasattr(map_layers, "ElevationLayer"):
            return
    except Exception:
        pass
    src = subprocess.run(["git", "-C", str(HERE), "show", "HEAD:map_layers.py"],
                         check=True, capture_output=True, text=True).stdout
    tmp = Path(tempfile.mkdtemp()) / "map_layers.py"
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location("map_layers", tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["map_layers"] = mod
    spec.loader.exec_module(mod)
    print("[tmb_render] working-tree map_layers.py has no ElevationLayer; using HEAD version")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    _ensure_map_layers()
    import maps_main
    sys.exit(maps_main.main())

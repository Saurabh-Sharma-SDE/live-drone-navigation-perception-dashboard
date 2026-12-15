import os
import tempfile
import sys
from pathlib import Path

# Force dependency-free backends so tests never download models or need a GPU.
os.environ["DETECTOR_BACKEND"] = "blob"
os.environ["DEPTH_BACKEND"] = "heuristic"
os.environ["DEFAULT_SOURCE"] = "demo"
os.environ["CALIB_PATH"] = os.path.join(tempfile.mkdtemp(), "depth_calibration.json")   # never touch the project's file
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

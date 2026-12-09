"""Log software / hardware versions for the README (writes versions.json)."""
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import save_json  # noqa: E402

pk = {}
for name in ["sionna-rt", "mitsuba", "drjit", "torch", "scikit-learn", "numpy", "osmnx", "geopandas", "trimesh", "shapely", "gymnasium", "stable-baselines3", "matplotlib"]:
    try:
        pk[name] = version(name)
    except PackageNotFoundError:
        pk[name] = None
gpu = None
try:
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=20).stdout.strip()
except Exception:  # noqa: BLE001
    pass
cuda = None
try:
    import torch
    cuda = torch.version.cuda
except Exception:  # noqa: BLE001
    pass
info = {"python": sys.version.split()[0], "os": platform.platform(), "gpu": gpu, "torch_cuda": cuda, "packages": pk}
save_json(info, "versions.json")
print(info)

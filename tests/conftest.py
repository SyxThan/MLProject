import sys
from pathlib import Path

# On Windows, torch must be imported before pandas/pyarrow or its DLLs fail to load
# (WinError 1114). Harmless elsewhere; skipped when torch is not installed.
try:
    import torch  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

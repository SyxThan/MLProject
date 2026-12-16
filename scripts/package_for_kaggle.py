"""Bundle src/ + config/ into dist/atm-code.zip for upload as a Kaggle Dataset."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "dist" / "atm-code.zip"
out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ("src", "config", "tests"):
        for f in (ROOT / sub).rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(ROOT))
print(out, round(out.stat().st_size / 1024, 1), "KB")

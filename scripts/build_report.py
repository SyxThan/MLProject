"""Assemble docs/report/BaoCao_BTL.md from docs/report/parts/*.md (in chapter order).
Edit the parts, then run: python scripts/build_report.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "docs" / "report" / "parts"
OUT = ROOT / "docs" / "report" / "BaoCao_BTL.md"
ORDER = ["ch0_front", "ch1_intro", "ch2_theory", "ch2_related", "ch3_data", "ch4_method",
         "ch5_results_ml", "ch6_results_ops", "ch7_conclusion", "refs_decisions"]


def main() -> None:
    chunks = []
    for name in ORDER:
        text = (PARTS / f"{name}.md").read_text(encoding="utf-8").strip()
        chunks.append(text)
    OUT.write_text("\n\n---\n\n".join(chunks).replace("---\n\n---", "---") + "\n", encoding="utf-8")
    print(OUT, sum(len(c.splitlines()) for c in chunks), "lines")


if __name__ == "__main__":
    main()

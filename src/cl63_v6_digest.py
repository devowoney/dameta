"""
Grid v6 digest (pilot 2026-12-16): one compact table per setting from the per-case CSVs of the v6 report
(src/cl63_v4_report.py), test split. Rows = Table-2 architectures (rollout row = the variant selected on the sel split,
read from m10v6_tables_test.md) + Delta-H-xkgm + references; columns = IC, forecast RMSE, C1 ‖a5‖ / ‖a6‖ (t = 0),
C2 slow→fast (t = 40), model runs / case. Means over the pooled cases (std in the full tables).
    M10_GRID=v6 python src/cl63_v6_digest.py   -> tmp/results/m10v6/m10v6_digest_test.md
"""
import os
import re
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("M10_GRID", "v6")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))
from cl63_v4_report import LABEL, REFS, RES, SETTINGS, TEACHER, load_setting  # noqa: E402

COLS = [("ic", "IC"), ("fc", "fcst"), ("a5_0", "‖a5‖ t0"), ("a6_0", "‖a6‖ t0"), ("s2f40", "slow→fast 40"),
        ("runs", "runs")]


def selected_rollouts(md: str) -> dict:
    """{section title: selected rollout cell} from the Table-2 rows of the full tables."""
    out, title = {}, None
    for line in md.splitlines():
        if line.startswith("## ") and "Appendix" not in line:
            title = line[3:].strip()
        m = re.match(r"\| rollout \| ([A-Z]{2}-x\w*)", line)
        if m and title:
            out[title] = m.group(1)
    return out


def main(split="test"):
    sel = selected_rollouts((RES / f"m10v6_tables_{split}.md").read_text())
    lines = [f"# M10 grid v6 — digest ({split} split)", "",
             "Means over the pooled cases (std in m10v6_tables_test.md). IC = ‖x₀ − x_true(0)‖; fcst = forecast RMSE "
             "(500 leads after the window); ‖a5‖ / ‖a6‖ = slow-stable / fast-stable CLV part of the IC error at t0 (C1); "
             "slow→fast 40 = fast error at t = 40 caused by the slow IC error (C2); runs = model runs per case. "
             "Rollout row = variant selected on the sel split (fcst at cost ≤ teacher).", ""]
    for sc, label, probs, cons, _ in SETTINGS:
        for con in cons:
            title = f"{sc} — {label} — {con}"
            df = load_setting(probs, con, split)
            rows = [(f"rollout ({sel.get(title, '?')})", sel.get(title)), ("Delta-H-xkgo", "DH-xkgo"),
                    ("Delta-H-xkgm", "DH-xkgm"), ("LG-S-local", "LG-L"), (LABEL[TEACHER], TEACHER)]
            rows += [(lab, k) for k, lab in REFS.items() if k == "x_b"]
            n = int((df.learner == TEACHER).sum())
            lines += [f"## {title} ({n} cases)", "", "| method | " + " | ".join(c for _, c in COLS) + " |",
                      "|---|" + "---|" * len(COLS)]
            for lab, key in rows:
                g = df[df.learner == key]
                cells = []
                for c, _ in COLS:
                    v = g[c].to_numpy(float)
                    v = v[np.isfinite(v)]
                    cells.append("·" if v.size == 0 else f"{v.mean():.3g}")
                lines.append(f"| {lab} | " + " | ".join(cells) + " |")
            lines.append("")
    out = RES / f"m10v6_digest_{split}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")

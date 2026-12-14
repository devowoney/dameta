"""Compact summary of the M10 grid-v5 tables (one row per setting).

Reads tmp/results/m10v5/m10v5_tables_<split>.md (written by cl63_v4_report.py) and writes
tmp/results/m10v5/m10v5_summary_<split>.md with
  A  trajectory SR (ST) vs SR: per family the input with the lowest median fcst RMSE on the sel split
     among cells with runs <= teacher (Table-2 rule restricted to the family; appendix of the tables);
  B  Delta-H memory: -xkgo vs -xkgm (Table 3).
Cells are copied from the tables (mean ± std over cases); nothing is recomputed.
"""
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "tmp/results/m10v5"
FAMS = ["SR", "ST", "SI", "UR"]
T1_COLS = ["IC", "fcst", "a6", "a6share", "rff", "rfs", "cost"]


def short(title):
    t = title.replace("OSSE — ", "OSSE ").replace("OSE — ", "OSE ")
    t = t.replace("model approximation — ", "").replace("model specification — ", "spec ")
    t = re.sub(r"\s*\(.*?\)", "", t)
    t = t.replace("perfect model", "perfect").replace(" emulators", " emu").replace(" emulator", " emu")
    t = t.replace(" — strong", " · S").replace(" — weak", " · W").replace(" — ", " ")
    return t


def rows(lines, i):
    """Table rows (lists of cells) starting at the header line i."""
    out = []
    for ln in lines[i + 2:]:
        if not ln.startswith("|"):
            break
        out.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return out


def find(lines, start, stop, prefix):
    for i in range(start, stop):
        if lines[i].startswith(prefix):
            return i
    return None


def parse(path):
    lines = path.read_text().splitlines()
    heads = [i for i, l in enumerate(lines) if l.startswith("## ")]
    app = next(i for i in heads if "Appendix" in lines[i])
    settings = []
    for a, b in zip(heads, heads[1:]):
        if a >= app:
            break
        title = lines[a][3:].strip()
        t1 = rows(lines, find(lines, a, b, "| input |"))
        t1 = {r[0]: r for r in t1}
        t3 = {r[0]: r for r in rows(lines, find(lines, a, b, "| learner |"))}
        settings.append(dict(title=title, t1=t1, t3=t3))
    # appendix: per setting, sel ranking
    sub = [i for i, l in enumerate(lines) if l.startswith("### ") and i > app] + [len(lines)]
    sel = {}
    for a, b in zip(sub, sub[1:]):
        r = rows(lines, find(lines, a, b, "| rollout cell |"))
        sel[lines[a][4:].strip()] = {c[0]: (float(c[1]), c[3] == "yes") for c in r}
    return settings, sel


def t1_cell(s, fam, inp, col):
    key = next(k for k in s["t1"] if k.startswith(inp + " ") or k == inp)
    return s["t1"][key][1 + FAMS.index(fam) * len(T1_COLS) + T1_COLS.index(col)]


def best_input(sel, fam):
    c = {k: v for k, v in sel.items() if k.startswith(fam + "-") and v[1]}
    return min(c, key=lambda k: c[k][0]).split("-", 1)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    settings, sel = parse(RES / f"m10v5_tables_{args.split}.md")

    o = [f"# M10 grid v5 — summary ({args.split} split)", "",
         f"Source: m10v5_tables_{args.split}.md (src/cl63_v5_summary.py). Cells: mean ± std over the pooled "
         "cases (200 OSE / 400 OSSE). IC = IC error at t0, fcst = forecast RMSE, a6 share = fast-stable "
         "CLV-6 share of the IC error (physical balance; lower = less fast-stable imbalance).", "",
         "## A — trajectory SR (ST) vs SR", "",
         "Per family the input with the lowest median fcst RMSE on the sel split (runs <= teacher); input "
         "in brackets. ST loss = state error at t0 and the 4 obs times; SR loss = IC error only.", "",
         "| setting | SR IC | ST IC | SR fcst | ST fcst | SR a6 share | ST a6 share | L-BFGS IC | L-BFGS fcst "
         "| L-BFGS a6 share | no DA IC | no DA fcst |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in settings:
        sl = sel[s["title"]]
        bi = {f: best_input(sl, f) for f in ("SR", "ST")}
        tag = {f: "-" + bi[f] for f in bi}
        c = lambda f, col: t1_cell(s, f, "-" + bi[f], col)
        ref = lambda name, col: t1_cell(s, "SR", name, col)
        o.append("| " + " | ".join([
            short(s["title"]),
            f"{c('SR', 'IC')} [{tag['SR']}]", f"{c('ST', 'IC')} [{tag['ST']}]",
            c("SR", "fcst"), c("ST", "fcst"), c("SR", "a6share"), c("ST", "a6share"),
            ref("L-BFGS", "IC"), ref("L-BFGS", "fcst"), ref("L-BFGS", "a6share"),
            ref("no DA", "IC"), ref("no DA", "fcst")]) + " |")

    o += ["", "## B — Delta-H memory: -xkgo vs -xkgm", "",
          "-xkgm = -xkgo inputs + 10 own L-BFGS (s, y) pairs, L-BFGS base direction (M9 UO-E law); "
          "runs = mean model runs per case (Table 3).", "",
          "| setting | xkgo IC | xkgm IC | L-BFGS IC | xkgo fcst | xkgm fcst | L-BFGS fcst | xkgo a6 share "
          "| xkgm a6 share | L-BFGS a6 share | xkgo runs | xkgm runs | L-BFGS runs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in settings:
        t3 = s["t3"]
        g, m, t = t3["Delta-H-xkgo"], t3["Delta-H-xkgm"], t3["L-BFGS teacher"]
        idx = {"IC": 1, "fcst": 2, "a6share": 4, "runs": 7}
        o.append("| " + " | ".join([short(s["title"])] + [r[idx[k]] for k in idx for r in (g, m, t)]) + " |")

    out = RES / f"m10v5_summary_{args.split}.md"
    out.write_text("\n".join(o) + "\n")
    print(out)


if __name__ == "__main__":
    main()

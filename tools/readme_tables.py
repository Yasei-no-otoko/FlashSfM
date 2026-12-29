"""Fills the result tables of README.md from results/.   .venv/bin/python tools/readme_tables.py [results folder]"""

import json, os, re, sys, numpy as np

H = os.path.abspath(os.path.dirname(__file__) + "/..")
R = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else H + "/results"
sys.path[:0] = [H, H + "/benchmarks/sfm"]
from data import scenes

J = lambda p: json.load(open(f"{R}/{p}.json")) if os.path.exists(f"{R}/{p}.json") else {}
BASELINES = dict(glomap="GLOMAP", fastmap="FastMap", instantsfm="InstantSfM", vggtmu_ref="VGGT-μ, refined", vggtmu_raw="VGGT-μ")
NV = scenes("m360") + scenes("nvs4")


def sec(t):
    return f"{t:.2f} s" if t < 9.995 else f"{t:.1f} s" if t < 99.95 else f"{t:.0f} s"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(r) + " |" for r in rows])


def seconds(m, e, whole):
    t = e["time"]
    if not whole:
        return t["sfm"] if m.startswith("ours") else t["solver"]
    return t["total"] if "total" in t else t["features"] + t["matching"] + t["solver"]


def poses():
    sets = (("m360", "Mip-NeRF 360 (9)", True), ("tnt", "Tanks and Temples (21)", False), ("eth3d", "ETH3D (25)", True))
    rows = []
    for m, name in dict(ours_fastest="**Ours, `fastest`**", ours_fine="**Ours, `fine`**", **BASELINES).items():
        D, r = J("sfm/" + m), [name]
        for s, _, whole in sets:
            ks = scenes(s)
            if any(k not in D for k in ks):
                r += ["running", ""]
                continue
            a = [np.mean([np.mean([e[q] for e in D[k]]) for k in ks]) for q in ("auc1", "auc5")]
            # refined VGGT-mu reports no separate solver time
            t = [np.median([seconds(m, e, whole or m == "vggtmu_ref") for e in D[k]]) for k in ks if D[k][0]["time"]]
            r += [f"{a[0]:.1f} / {a[1]:.1f}", sec(np.mean(t)) + ("" if whole or m != "vggtmu_ref" else " (total)")]
        rows.append(r)
    return table(["", *(x for _, n, w in sets for x in (n, "time" if w else "solver time"))], rows)


def views():
    E, rows = J("end_to_end"), []
    for v in ("fastest", "fine"):
        d = E[v]
        ms = np.mean([np.median(x["ms"], 0) for x in d.values()], 0) / 1e3
        q = [np.mean([np.mean(x[k]) for x in d.values()]) for k in ("psnr", "ssim", "lpips")]
        rows.append([f"**Ours, `{v}`**", sec(ms[0]), sec(ms[1] + ms[2]), f"**{sec(ms[3])}**", f"{q[0]:.2f}", f"{q[1]:.3f}", f"{q[2]:.3f}"])
    for m, name in dict(reference="Reference poses", **BASELINES).items():
        d = J("nvs/instantgs_" + m)
        g = lambda q: np.mean([np.mean([e[q] for e in d[k.split("/", 1)[1]]]) for k in NV])
        D = J("sfm/" + m)
        c = np.mean([np.median([seconds(m, e, True) for e in D[k]]) for k in NV]) if D else None
        rows.append([name + " + InstantGS", sec(c) if c else "not counted", sec(g("sec")), sec(c + g("sec")) if c else "", f"{g('psnr'):.2f}", f"{g('ssim'):.3f}", f"{g('lpips'):.3f}"])
    return table(["", "cameras", "training", "total", "PSNR", "SSIM", "LPIPS"], rows)


if __name__ == "__main__":
    s = open(H + "/README.md").read()
    for n, f in (("POSES", poses), ("VIEWS", views)):
        s = re.sub(rf"(<!-- {n} -->\n).*?(\n<!-- /{n} -->)", lambda x: x[1] + f() + x[2], s, flags=re.S)
    open(H + "/README.md", "w").write(s)

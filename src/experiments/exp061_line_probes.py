"""
Experiment 061: probes along the candidate's line through the centre (issue #37)
=================================================================================
Exp 060 left a gap on BSDS500 disagreement patches: 28.1% gross error for the Exp 057
probes against an 11.6% candidate oracle, and most of it under occlusion (58.1% vs
28.9%). Two failure modes: probes tied to the candidate's direction keep any edge of
that direction, wherever it is; the centre window fails where the occluder covers it.

New opt-in probe kind (``ImagePatch.PROBE_LINE``, src/image_medium/medium.py)
  line ±d   the patch faded to its mean outside an isotropic Gaussian window (σ
            ``LINE_SIGMA``) centred d pixels either side of the centre along the
            candidate. A true boundary runs through the centre, so it is still there
            along its line, also where an occluder hides the centre; an occluder's edge
            of the same direction usually is not on that line. The window favours no
            direction, only its position depends on the candidate.

Probe sets are chosen on the synthetic patches (Exp 044), BSDS500 is held out, as in
Exp 057/060 (same disagreement patches, baselines, group-bootstrap CIs and
unoriented-patch AUC).

Occluder control. The Exp 045 occluder is a flat, axis-aligned rectangle; a rule could
gain by spotting flatness or 0°/90° edges. Held out: the same BSDS500 base patches with a
rotated rectangle of texture cut from a patch of another image (same area, 25%). The
probe sets and baselines are re-run on it.

Confirmation. The two sets that beat the default on BSDS500 test were picked after
seeing it, so they are frozen and re-run, with the default and the baselines, on the
BSDS500 val split (100 images the probe experiments never used; only Exp 058's learned
lens, not in this pool, was tuned on it).

Run:  python src/experiments/exp061_line_probes.py   (needs the Exp 045, 046 and 052
      caches in data/processed; about 30 minutes)
      python src/experiments/exp061_line_probes.py confirm   (only the val confirmation,
      added to an existing summary)
Outputs: results/exp061_line_probes.png, results/exp061_summary.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(ROOT, "src"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp044_image_disagreement as e44  # noqa: E402
import exp045_real_data as e45  # noqa: E402
import exp046_quorum as e46  # noqa: E402
import exp057_probing_in_core as e57  # noqa: E402

OUT_JSON = os.path.join(ROOT, "results", "exp061_summary.json")
OUT_PNG = os.path.join(ROOT, "results", "exp061_line_probes.png")
NONE = {"PROBE_BLUR": (), "PROBE_ROTATE": ()}
DEFAULT = {"PROBE_BLUR": (1.5, 3.0), "PROBE_ROTATE": (30.0, 60.0)}
SETS = {
    "exp057 default (blur 1.5, 3 + rotate 30, 60)": DEFAULT,
    "line 12 (σ 6)": {**NONE, "PROBE_LINE": (12.0,), "LINE_SIGMA": 6.0},
    "line 18 (σ 6)": {**NONE, "PROBE_LINE": (18.0,), "LINE_SIGMA": 6.0},
    "line 12, 24 (σ 6)": {**NONE, "PROBE_LINE": (12.0, 24.0), "LINE_SIGMA": 6.0},
    "line 16 (σ 9)": {**NONE, "PROBE_LINE": (16.0,), "LINE_SIGMA": 9.0},
    "line 12, 24 (σ 6) + rotate 30, 60": {**NONE, "PROBE_ROTATE": (30.0, 60.0), "PROBE_LINE": (12.0, 24.0),
                                           "LINE_SIGMA": 6.0},
    "default + line 12, 24 (σ 6)": {**DEFAULT, "PROBE_LINE": (12.0, 24.0), "LINE_SIGMA": 6.0},
}


# ──────────────────────────────────────────────────────────────────────────────
# Textured occluder (held-out control)
# ──────────────────────────────────────────────────────────────────────────────

def textured_occlude(x, donor, fraction, rng):
    """A rectangle of the same area as ``e44.occlude`` (before clipping at the border),
    rotated by a random angle, filled with the donor patch's pixels at the same place."""
    n = x.shape[0]
    h = n * np.sqrt(fraction) * rng.uniform(0.8, 1.25)
    w = n * n * fraction / h
    angle = np.radians(rng.uniform(0.0, 180.0))
    cy, cx = rng.uniform(h / 2 - 8, n - h / 2 + 8), rng.uniform(w / 2 - 8, n - w / 2 + 8)
    yy, xx = np.mgrid[:n, :n].astype(float)
    u = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
    v = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
    mask = (np.abs(u) <= w / 2) & (np.abs(v) <= h / 2)
    return np.where(mask, donor, x)


def textured_rows():
    patches = e46.cached("exp045_bsds_patches", None)
    analyzer = e44.make_image_analyzer()
    n = len(patches)
    rows, X = [], []
    for k, (iid, theta, patch) in enumerate(patches):
        j = (k + n // 2) % n
        while patches[j][0] == iid:
            j = (j + 1) % n
        rng = e45.rng_for("img", iid, k, "textured occlusion", 0.25)
        x = textured_occlude(patch, patches[j][2], 0.25, rng)
        rows.append(e44.patch_row(analyzer, x, theta, {
            "variant": "bsds", "signal": "photo", "family": "textured occlusion", "severity": 0.25,
            "seed": 0, "group": iid}))
        X.append(x)
    return rows, np.array(X)


def textured_data():
    rows, X = e46.cached("exp061_textured_occlusion", textured_rows)
    _, _, N = e57.image_data("bsds")              # the synthetic unoriented patches, as for BSDS500
    keep = [i for i, r in enumerate(rows) if not r["empty"]]
    return [rows[i] for i in keep], X[keep], N


# ──────────────────────────────────────────────────────────────────────────────
# Confirmation on BSDS500 val (never used by the probe experiments)
# ──────────────────────────────────────────────────────────────────────────────

#: Frozen after the test-split run: the default and the two sets that beat it there.
CONFIRM = ["exp057 default (blur 1.5, 3 + rotate 30, 60)", "default + line 12, 24 (σ 6)",
           "line 12, 24 (σ 6) + rotate 30, 60"]


def val_rows():
    patches = e46.cached("exp061_bsds_val_patches", lambda: e45.bsds_patches(split="val"))
    rows = e45.collect_images(patches)
    X = np.array([fn(patch, e45.rng_for("img", iid, k, family, severity))
                  for k, (iid, theta, patch) in enumerate(patches) for family, severity, fn in e45.IMAGE_CONDITIONS])
    return rows, X


def val_data():
    rows, X = e46.cached("exp061_bsds_val_rows", val_rows)
    _, _, N = e57.image_data("bsds")
    keep = [i for i, r in enumerate(rows) if not r["empty"]]
    return [rows[i] for i in keep], X[keep], N


def confirm():
    print("BSDS500 val (confirmation, sets frozen)")
    return e57.image_run("bsds", {k: SETS[k] for k in CONFIRM}, data=val_data())


# ──────────────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────────────

def main():
    if sys.argv[1:] == ["confirm"]:                # add the confirmation to an existing summary
        s = json.load(open(OUT_JSON))
        s["val"] = confirm()
        with open(OUT_JSON, "w") as f:
            json.dump(s, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
        report(s)
        plot(s)
        return
    s = {"sets": {k: {a: list(v) if isinstance(v, tuple) else v for a, v in d.items()} for k, d in SETS.items()}}
    print("synthetic")
    s["synthetic"] = e57.image_run("synthetic", SETS)
    syn = s["synthetic"]["sets"]
    s["chosen_on_synthetic"] = min(syn, key=lambda k: syn[k]["gross"])
    print("BSDS500 (held out)")
    s["bsds"] = e57.image_run("bsds", SETS)
    print("BSDS500, textured rotated occluder (held out)")
    s["textured"] = e57.image_run("bsds", SETS, data=textured_data())
    s["val"] = confirm()
    with open(OUT_JSON, "w") as f:
        json.dump(s, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    report(s)
    plot(s)
    print(f"\nSaved {OUT_JSON}\nSaved {OUT_PNG}")


def report(s):
    print(f"\nchosen on synthetic: {s['chosen_on_synthetic']}")
    for name in ("synthetic", "bsds", "textured", "val"):
        d = s[name]
        g = d["gross"]
        print(f"\n=== {name}: {d['n_disagree']} disagreement patches of {d['n_rows']}; best lens {d['best_lens']}; "
              f"reading mismatch {d['reading_mismatch_checked']}")
        print(f"  consensus {g['legacy']:.1%}, quorum {g['q2']:.1%}, best lens {g['best_lens']:.1%}, oracle {g['oracle']:.1%}")
        for k, v in d["sets"].items():
            b = v["vs_best_lens"]
            f = v["vs_first_set"]
            print(f"  {k:46s} {v['gross']:6.1%}  vs best lens {b['diff']:+6.1%} [{b['ci95'][0]:+.1%}, {b['ci95'][1]:+.1%}]"
                  f"  vs default {f['diff']:+6.1%} [{f['ci95'][0]:+.1%}, {f['ci95'][1]:+.1%}]"
                  f"  AUC unoriented {v['auc_score_oriented_vs_unoriented']:.3f}  {v['seconds']:.0f} s")
        fams = list(d["by_family"])
        print("  by condition: " + ", ".join(f"{f} ({d['n_by_family'][f]})" for f in fams))
        for k in ["best_lens", "oracle"] + list(d["sets"]):
            print(f"    {k[:46]:46s} " + " ".join(f"{d['by_family'][f][k]:6.1%}" for f in fams))


def plot(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (("synthetic", "synthetic (sets chosen here)"), ("bsds", "BSDS500 (held out)"),
              ("textured", "BSDS500, textured rotated occluder"), ("val", "BSDS500 val (confirmation)"))
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))
    for ax, (name, title) in zip(axes, panels):
        d = s[name]
        keys = list(d["sets"])
        v = np.array([d["sets"][k]["gross"] for k in keys])
        ci = np.array([d["sets"][k]["vs_best_lens"]["ci95"] for k in keys])
        best = d["gross"]["best_lens"]
        y = np.arange(len(keys))
        cols = ["#4a7fd4" if k.startswith("exp057") else ("#d4724a" if "line" in k else "#999999") for k in keys]
        lo, hi = best + ci[:, 0], best + ci[:, 1]
        ax.barh(y, v, color=cols, xerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], ecolor="k", capsize=2)
        for val, lab, st in ((best, f"best lens ({d['best_lens']})", "-"), (d["gross"]["legacy"], "consensus", "--"),
                             (d["gross"]["oracle"], "oracle", ":")):
            ax.axvline(val, color="k", ls=st, lw=0.9)
            ax.annotate(lab, (val, len(keys) - 0.4), fontsize=7, rotation=90, xytext=(2, 0), textcoords="offset points")
        ax.set_yticks(y, keys, fontsize=7)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("gross error on disagreement patches (bars: CI of the difference to the best lens)", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.invert_yaxis()
    fig.suptitle("Exp 061: probes along the candidate's line through the centre", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()

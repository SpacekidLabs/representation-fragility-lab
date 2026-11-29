"""
Compare a re-run against the recorded results and write the report (issue #38).

Used by `python -m src.experiments.rerun_all compare`. The claims live in
src/experiments/rerun_claims.py; see that file for the schema.

Status per claim
  holds     the new value is within tolerance of the recorded one (relation: still true)
  changed   the experiment ran but the value moved outside tolerance (relation: now false)
  broken    the experiment failed, timed out, or the value could not be read from its output
  can't run the experiment needs something this machine lacks (dataset, optional deps)

Status per experiment: the worst of its claims (broken > changed > can't run > holds).
"""

import json
import math
import os
import re
import subprocess
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

EXP_DIR = os.path.join(project_root, "src", "experiments")
RERUN = os.path.join(project_root, "results", "rerun")
SLOW_SECONDS = 600
ORDER = {"broken": 3, "changed": 2, "can't run": 1, "holds": 0}


class Unreadable(Exception):
    pass


# ---------------------------------------------------------------- reading values

def walk(obj, key, key_path=None):
    """Follow a dot path (or an explicit list of segments, for keys that contain dots).
    Dict keys are matched as strings first, so a dict key "4" is not taken as an index."""
    for part in (key_path if key_path is not None else key.split(".")):
        if isinstance(obj, dict) and str(part) in obj:
            obj = obj[str(part)]
        elif isinstance(obj, list):
            try:
                obj = obj[int(part)]
            except (ValueError, IndexError):
                raise Unreadable(f"no index {part!r} in {key}")
        else:
            raise Unreadable(f"no key {part!r} in {key}")
    if isinstance(obj, bool):
        return float(obj)
    if not isinstance(obj, (int, float)):
        try:
            return float(obj)
        except (TypeError, ValueError):
            raise Unreadable(f"{key} is not a number: {obj!r}")
    return float(obj)


def summary_json(exp_id, recorded):
    """The summary JSON of an experiment: recorded (git HEAD) or from the re-run."""
    names = [f for f in os.listdir(os.path.join(project_root, "results"))
             if f.startswith(f"exp{exp_id}_") and f.endswith("summary.json")]
    if not names:
        raise Unreadable(f"exp {exp_id} has no recorded summary JSON")
    name = names[0]
    if recorded:
        out = subprocess.run(["git", "show", f"HEAD:results/{name}"], cwd=project_root,
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise Unreadable(f"results/{name} is not in git")
        return json.loads(out.stdout)
    path = os.path.join(RERUN, name)
    if not os.path.exists(path):
        raise Unreadable(f"the re-run did not write {name}")
    with open(path) as f:
        return json.load(f)


def log_text(exp_id):
    path = os.path.join(RERUN, "logs", f"exp{exp_id}.log")
    if not os.path.exists(path):
        raise Unreadable("no log")
    with open(path, errors="replace") as f:
        return f.read()


def read_value(exp_id, spec, recorded):
    """A number for a value spec; recorded=True reads the recorded result."""
    if "const" in spec:
        return float(spec["const"])
    if spec["source"] == "json":
        return walk(summary_json(exp_id, recorded), spec["key"], spec.get("key_path"))
    if spec["source"] == "log":
        if recorded:
            if "recorded" not in spec:
                raise Unreadable("log claim without a recorded value")
            return float(spec["recorded"])
        matches = re.findall(spec["pattern"], log_text(exp_id), flags=re.MULTILINE)
        if not matches:
            raise Unreadable(f"pattern not found in log: {spec['pattern']}")
        last = matches[-1]
        if isinstance(last, tuple):
            last = last[0]
        try:
            return float(last.replace(",", "").rstrip("%"))
        except ValueError:
            raise Unreadable(f"not a number: {last!r}")
    raise ValueError(f"unknown source {spec['source']!r}")


OPS = {"<": lambda a, b: a < b, ">": lambda a, b: a > b,
       "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    if math.isnan(x):
        return "nan"
    if x == int(x) and abs(x) >= 10:
        return str(int(x))
    return f"{x:.4g}"


def check_claim(c, run):
    """(status, recorded text, new text, detail) for one claim given its experiment's run."""
    exp_id = c["exp"]
    kind = c.get("kind", "value")

    if run is None:
        return "broken", "", "", "not run"
    if run.get("cant_run"):
        return "can't run", "", "", run["cant_run"]
    if run["exit"] != 0:
        return "broken", "", "", f"exit {run['exit']}"
    if run.get("skipped_datasets") and c.get("dataset") in run["skipped_datasets"]:
        return "can't run", "", "", f"{c['dataset']} missing"

    if kind == "runs":
        return "holds", "runs", "runs", ""

    try:
        if kind == "relation":
            l_new = read_value(exp_id, c["left"], recorded=False)
            r_new = read_value(exp_id, c["right"], recorded=False)
            ok = OPS[c["op"]](l_new, r_new)
            rec = f"{c['op']} holds"
            new = f"{fmt(l_new)} {c['op']} {fmt(r_new)}"
            return ("holds" if ok else "changed"), rec, new, ""
        new = read_value(exp_id, c, recorded=False)
        rec = read_value(exp_id, c, recorded=True)
    except Unreadable as e:
        return "broken", "", "", str(e)
    if math.isnan(new) and math.isnan(rec):
        return "holds", "nan", "nan", ""
    if math.isnan(new) or math.isnan(rec):
        return "changed", fmt(rec), fmt(new), ""
    tol = float(c.get("tol", 0.0))
    status = "holds" if abs(new - rec) <= tol + 1e-12 else "changed"
    return status, fmt(rec), fmt(new), (f"Δ {new - rec:+.4g} (tol {tol:g})" if status == "changed" else "")


# ---------------------------------------------------------------- what an experiment needs

def experiment_scripts():
    out = {}
    for name in sorted(os.listdir(EXP_DIR)):
        m = re.match(r"exp(\d{3})_.*\.py$", name)
        if m:
            out[m.group(1)] = os.path.join(EXP_DIR, name)
    hp = os.path.join(EXP_DIR, "hpss_reconcile.py")
    if os.path.exists(hp):
        out["hpss"] = hp
    return out


def needs(exp_id, scripts, seen=None):
    """Set of things an experiment needs, following imports of other experiments."""
    seen = seen or set()
    if exp_id in seen or exp_id not in scripts:
        return set()
    seen.add(exp_id)
    with open(scripts[exp_id]) as f:
        text = f.read()
    out = set()
    for tag, pattern in [("vocadito", r"vocadito"), ("MDB-stem-synth", r"mdb_stem_synth|MDB-stem"),
                         ("BSDS500", r"bsds|BSDS"), ("MIT-BIH", r"mitdb|nstdb"),
                         ("Clean_vocal.wav", r"Clean_vocal"),
                         ("torch", r"\btorch\b|torchcrepe|learned import|import learned|CREPE"),
                         ("cache", r"data/processed|\"processed\"|'processed'|PROCESSED")]:
        if re.search(pattern, text):
            out.add(tag)
    for other in re.findall(r"src\.experiments\.exp(\d{3})", text):
        out |= needs(other, scripts, seen)
    return out


# ---------------------------------------------------------------- report

def compare_and_report(runs_json, report_path):
    from src.experiments import rerun_claims
    CLAIMS = rerun_claims.CLAIMS
    tickets = getattr(rerun_claims, "TICKETS", {})
    notes = getattr(rerun_claims, "NOTES", "")

    runs = {}
    if os.path.exists(runs_json):
        with open(runs_json) as f:
            runs = json.load(f)
    scripts = experiment_scripts()

    rows, per_exp = [], {}
    for c in CLAIMS:
        status, rec, new, detail = check_claim(c, runs.get(c["exp"]))
        ticket = c.get("ticket") or (tickets.get(c["exp"], "") if status != "holds" else "")
        rows.append(dict(c, status=status, rec=rec, new=new, detail=detail, ticket=ticket))
        prev = per_exp.get(c["exp"], "holds")
        per_exp[c["exp"]] = status if ORDER[status] > ORDER[prev] else prev

    for exp_id in scripts:
        if exp_id not in per_exp:      # an experiment with no claim must still show up
            per_exp[exp_id] = "broken"
            rows.append(dict(exp=exp_id, claim="(no claim recorded in rerun_claims.py)",
                             readme=False, status="broken", rec="", new="", detail="no claim"))

    counts = {s: sum(1 for r in rows if r["status"] == s) for s in ORDER}
    exp_counts = {s: sum(1 for v in per_exp.values() if v == s) for s in ORDER}

    L = []
    L.append("# Re-run report (issue #38)\n")
    L.append("Generated by `python -m src.experiments.rerun_all compare` from the last run in "
             "`results/rerun/runs.json`. Do not edit by hand; edit "
             "`src/experiments/rerun_claims.py` and re-run.\n")
    L.append("**Experiments:** " + ", ".join(f"{exp_counts[s]} {s}" for s in
             ["holds", "changed", "broken", "can't run"]) + f" (of {len(per_exp)}).  ")
    L.append("**Claims:** " + ", ".join(f"{counts[s]} {s}" for s in
             ["holds", "changed", "broken", "can't run"]) + f" (of {len(rows)}).\n")
    if notes:
        L.append(notes)
    L.append("Statuses: *holds* = within tolerance of the recorded number (or the relation "
             "still true); *changed* = ran, but moved outside tolerance; *broken* = failed, "
             "timed out, or the number could not be read; *can't run* = needs a dataset or "
             "optional dependency this machine lacks.\n")
    L.append("Needs: `cache` = reads cached rows in `data/processed/`, so the re-run checks the "
             "analysis but not the feature extraction behind the cache (rerun with `--fresh` to "
             "check that too); `torch` = optional learned lenses (`requirements-learned.txt`); "
             "dataset names = `data/raw/` (see `data/README.md`); `Clean_vocal.wav` is local "
             f"and untracked. *slow* = over {SLOW_SECONDS // 60} min.\n")

    L.append("## Experiments\n")
    L.append("| Exp | Status | Ticket | Time | Needs | Exit |")
    L.append("|---|---|---|---|---|---|")
    for exp_id in sorted(per_exp, key=lambda e: (e == "hpss", e)):
        run = runs.get(exp_id, {})
        secs = run.get("seconds")
        t = "—" if secs is None else (f"{secs / 60:.1f} min" if secs >= 60 else f"{secs:.0f} s")
        if secs and secs > SLOW_SECONDS:
            t += " *slow*"
        nd = ", ".join(sorted(needs(exp_id, scripts))) or "—"
        if run.get("fresh"):
            nd += " (fresh)"
        tk = tickets.get(exp_id, "") if per_exp[exp_id] != "holds" else ""
        L.append(f"| {exp_id} | {per_exp[exp_id]} | {tk} | {t} | {nd} | {run.get('exit', '—')} |")

    L.append("\n## Claims\n")
    L.append("| Exp | Claim | README | Recorded | New | Status | Ticket | Detail |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["exp"] == "hpss", r["exp"])):
        claim = r["claim"].replace("|", "\\|")
        detail = str(r.get("detail", "")).replace("|", "\\|")
        L.append(f"| {r['exp']} | {claim} | {'✓' if r.get('readme') else ''} | {r['rec']} | "
                 f"{r['new']} | {r['status']} | {r.get('ticket', '')} | {detail} |")

    readme_rows = [r for r in rows if r.get("readme")]
    L.append("\n## README headline results\n")
    L.append("| Exp | Claim | Status | Ticket |")
    L.append("|---|---|---|---|")
    for r in readme_rows:
        L.append(f"| {r['exp']} | {r['claim'].replace('|', chr(92) + '|')} | {r['status']} | "
                 f"{r.get('ticket', '')} |")

    with open(report_path, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {os.path.relpath(report_path, project_root)}: experiments "
          + ", ".join(f"{exp_counts[s]} {s}" for s in ORDER))
    bad = counts["changed"] + counts["broken"]
    return 1 if bad else 0

"""
Re-run every experiment and flag what no longer holds (issue #38)
================================================================

    python -m src.experiments.rerun_all                 # run Exp 001-061, then compare
    python -m src.experiments.rerun_all run --only 042,045
    python -m src.experiments.rerun_all compare         # compare the last run only

Run phase
  Each experiment script runs in its own process from the project root, with a
  headless matplotlib backend and a timeout. Experiments write into results/ as they
  always have; afterwards every file the run changed or created there is moved to
  results/rerun/ (the same name) and the recorded version is restored from git, so
  the recorded results are never overwritten. Logs go to results/rerun/logs/ and the
  run record (exit code, seconds, files written) to results/rerun/runs.json.

  The run refuses to start if results/ has uncommitted changes, because restoring
  the recorded files would discard them.

  Experiments that read caches in data/processed/ use them, as they do when run by
  hand. A re-run then checks the analysis but not the feature extraction behind the
  cache; the report marks those experiments. Pass --fresh to hide data/processed/
  for the run (slow: the real-data experiments re-extract everything).

Compare phase
  Every claim in src/experiments/rerun_claims.py is checked against the new run:
  the new number is read from the re-run summary JSON or from the log, the recorded
  number from the summary JSON in git or from the claim table (for experiments that
  never wrote a summary). The report goes to docs/RERUN_REPORT.md and the exit code
  is non-zero if any claim changed or broke.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.append(project_root)

EXP_DIR = os.path.join(project_root, "src", "experiments")
RESULTS = os.path.join(project_root, "results")
RERUN = os.path.join(RESULTS, "rerun")
LOGS = os.path.join(RERUN, "logs")
RUNS_JSON = os.path.join(RERUN, "runs.json")
REPORT = os.path.join(project_root, "docs", "RERUN_REPORT.md")
PROCESSED = os.path.join(project_root, "data", "processed")

DEFAULT_TIMEOUT = 3 * 3600        # seconds per experiment
SLOW_SECONDS = 600                # marked "slow" in the report

# Signs in a failed run's log that the experiment could not run here (rather than broke).
CANT_RUN_PATTERNS = [
    (r"No module named '(torch|torchcrepe|torchvision)'", "optional deps (requirements-learned.txt)"),
    (r"FileNotFoundError.*data/raw", "dataset missing under data/raw"),
    (r"FileNotFoundError.*Clean_vocal\.wav", "Clean_vocal.wav missing (not tracked)"),
    (r"Skipping \S+: not found under data/raw", "dataset missing under data/raw"),
]


def experiments():
    """(id, path) for every experiment script, in order; hpss_reconcile runs last."""
    out = []
    for path in sorted(glob.glob(os.path.join(EXP_DIR, "exp[0-9][0-9][0-9]_*.py"))):
        out.append((os.path.basename(path)[3:6], path))
    extra = os.path.join(EXP_DIR, "hpss_reconcile.py")
    if os.path.exists(extra):
        out.append(("hpss", extra))
    return out


def git(*args):
    return subprocess.run(["git", *args], cwd=project_root, capture_output=True,
                          text=True, check=False)


def results_changes():
    """Paths under results/ (outside results/rerun/) that differ from git: (modified, new)."""
    out = git("status", "--porcelain", "--untracked-files=all", "--", "results")
    modified, new = [], []
    for line in out.stdout.splitlines():
        code, path = line[:2], line[3:].strip().strip('"')
        if path.startswith("results/rerun/"):
            continue
        (new if code == "??" else modified).append(path)
    return modified, new


def results_mtimes():
    out = {}
    for dirpath, dirnames, filenames in os.walk(RESULTS):
        if os.path.abspath(dirpath).startswith(RERUN):
            dirnames[:] = []
            continue
        for name in filenames:
            path = os.path.join(dirpath, name)
            out[path] = os.stat(path).st_mtime_ns
    return out


def collect_outputs(before):
    """Move what the run wrote to results/rerun/ and restore the recorded files.

    A file the run rewrote byte for byte is invisible to git, so it is found by its
    modification time instead and copied (it already is the recorded file)."""
    moved = []
    for path, mtime in results_mtimes().items():
        if before.get(path) != mtime and before.get(path) is not None:
            rel = os.path.relpath(path, RESULTS)
            dst = os.path.join(RERUN, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(path, dst)
            moved.append(rel)
    modified, new = results_changes()
    for path in modified + new:
        src = os.path.join(project_root, path)
        if not os.path.exists(src):          # deleted by the experiment
            continue
        rel = os.path.relpath(src, RESULTS)
        dst = os.path.join(RERUN, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        if rel not in moved:
            moved.append(rel)
    if modified:
        git("checkout", "--", *modified)
    return sorted(moved)


def classify_failure(log_text):
    for pattern, why in CANT_RUN_PATTERNS:
        if re.search(pattern, log_text):
            return why
    return None


def run_one(exp_id, path, timeout):
    log_path = os.path.join(LOGS, f"exp{exp_id}.log")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0", PYTHONUNBUFFERED="1")
    before = results_mtimes()
    t0 = time.time()
    with open(log_path, "w") as log:
        try:
            proc = subprocess.run([sys.executable, path], cwd=project_root, env=env,
                                  stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    seconds = round(time.time() - t0, 1)
    with open(log_path) as f:
        text = f.read()
    cant_run = classify_failure(text) if code != 0 else None
    # Exp 045 and later skip a missing dataset and still exit 0: record that too.
    skipped = sorted(set(re.findall(r"Skipping (\S+): not found under data/raw", text)))
    return {"exp": exp_id, "script": os.path.relpath(path, project_root), "exit": code,
            "seconds": seconds, "cant_run": cant_run, "skipped_datasets": skipped,
            "outputs": collect_outputs(before)}


def cmd_run(args):
    modified, new = results_changes()
    if modified or new:
        sys.exit("results/ has uncommitted changes; commit or stash them first:\n  "
                 + "\n  ".join(modified + new))
    os.makedirs(LOGS, exist_ok=True)
    runs = {}
    if os.path.exists(RUNS_JSON):
        with open(RUNS_JSON) as f:
            runs = json.load(f)
    todo = experiments()
    if args.only:
        wanted = {x.strip().zfill(3) if x.strip().isdigit() else x.strip()
                  for x in args.only.split(",")}
        todo = [e for e in todo if e[0] in wanted]

    hidden = None
    if args.fresh and os.path.isdir(PROCESSED):
        hidden = PROCESSED + ".hidden-by-rerun"
        os.rename(PROCESSED, hidden)
        os.makedirs(PROCESSED)
    try:
        for exp_id, path in todo:
            print(f"[rerun] exp {exp_id} ...", flush=True)
            r = run_one(exp_id, path, args.timeout)
            r["fresh"] = bool(args.fresh)
            runs[exp_id] = r
            print(f"[rerun] exp {exp_id}: exit {r['exit']} in {r['seconds']} s"
                  + (f" (can't run: {r['cant_run']})" if r["cant_run"] else ""), flush=True)
            with open(RUNS_JSON, "w") as f:
                json.dump(runs, f, indent=2, sort_keys=True)
    finally:
        if hidden:
            # Keep caches the fresh run rebuilt in their own folder, put the originals back.
            rebuilt = PROCESSED + ".rebuilt-by-rerun"
            if os.path.exists(rebuilt):
                shutil.rmtree(rebuilt)
            os.rename(PROCESSED, rebuilt)
            os.rename(hidden, PROCESSED)


def cmd_compare(args):
    from src.experiments.rerun_compare import compare_and_report
    return compare_and_report(RUNS_JSON, REPORT)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="cmd")
    pr = sub.add_parser("run")
    pa = sub.add_parser("all")
    for q in (p, pr, pa):
        q.add_argument("--only", help="comma-separated experiment ids, e.g. 001,042,hpss")
        q.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
        q.add_argument("--fresh", action="store_true", help="hide data/processed caches")
    sub.add_parser("compare")
    args = p.parse_args()
    if args.cmd in (None, "all", "run"):
        cmd_run(args)
    if args.cmd in (None, "all", "compare"):
        sys.exit(cmd_compare(args))


if __name__ == "__main__":
    main()

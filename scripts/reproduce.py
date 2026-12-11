#!/usr/bin/env python
"""Reproduce the whole spatio-flux test suite from the investigation.

Reruns + grades every study through the shared reproducibility spine (the same
canonical-run execution, now with grading, a run-derived verdict, and an
env/version stamp), then builds the report from the fresh charts. One code path,
shared with ``vwb reproduce`` and the gate. This REPLACES the retired
``spatio_flux/experiments/test_suite.py`` — the investigation + its studies are
now the single source of truth.

The studies are independent — each ``reproduce_study`` runs its canonical runner
in its own subprocess, writing only to ``studies/<slug>/`` (the one shared write,
the append-only run registry, is O_APPEND single-line and therefore atomic across
writers). So we run them CONCURRENTLY across ``--jobs`` workers and print a line
as each finishes. The old sequential + silent path blew the deploy's timeout with
no clue which study was running; this cuts wall-time to roughly the longest study
plus the tail, and every study announces its slug + elapsed as it lands.

Usage (from workspace root):
    python scripts/reproduce.py                 # all studies + report
    python scripts/reproduce.py --jobs 1        # force sequential
    python scripts/reproduce.py --only monod_kinetics
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ensure the repo root is importable so `from scripts.build_report import ...`
# works when invoked as `python scripts/reproduce.py` (which puts scripts/ on
# sys.path, not the repo root).
if REPO not in sys.path:
    sys.path.insert(0, REPO)
INVESTIGATION = os.path.join("investigations", "spatio-flux-test-suite", "investigation.yaml")


def study_slugs(ws_root="."):
    with open(os.path.join(ws_root, INVESTIGATION)) as f:
        return yaml.safe_load(f)["studies"]


def _default_jobs():
    """Parallel workers: $REPRODUCE_JOBS, else the CPU count capped at 4.

    The runs are CPU-bound subprocesses (dFBA LP solves, particle physics, FVM
    diffusion), so there is no point oversubscribing past the core count; 4 keeps
    peak memory bounded on a 16 GB CI runner while covering its vCPUs."""
    env = os.environ.get("REPRODUCE_JOBS")
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    return min(4, os.cpu_count() or 1)


def main(only=None, out="report/index.html", jobs=None):
    slugs = [only] if only else study_slugs()
    jobs = jobs or _default_jobs()
    jobs = max(1, min(jobs, len(slugs)))

    from vivarium_workbench.lib import reproduce as spine

    print(f"reproducing {len(slugs)} studies with {jobs} worker(s)…", flush=True)
    t0 = time.time()

    def _one(slug):
        s = time.time()
        res = spine.reproduce_study(".", slug)
        return slug, res.to_dict(), time.time() - s

    results = []
    if jobs == 1:
        for slug in slugs:
            sl, res, dt = _one(slug)
            results.append(res)
            print(f"  [{len(results)}/{len(slugs)}] {res['reconcile']:>11}  "
                  f"{dt:6.1f}s  {sl}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = {pool.submit(_one, slug): slug for slug in slugs}
            for fut in as_completed(futs):
                sl, res, dt = fut.result()
                results.append(res)
                print(f"  [{len(results)}/{len(slugs)}] {res['reconcile']:>11}  "
                      f"{dt:6.1f}s  {sl}", flush=True)

    # Roll the per-study results into the same pass/fail the spine's
    # reproduce_workspace would (regressed/errored fail the gate; changed /
    # no-baseline are reported but don't fail the non-strict deploy).
    regressed = [r["slug"] for r in results if r["reconcile"] == "regressed"]
    errored = [r["slug"] for r in results if r["reconcile"] == "error"]
    reproduced = sum(1 for r in results if r["reproduced"])

    from scripts.build_report import main as build_report
    build_report(out)

    failed = regressed + errored
    print(f"\nreproduced {reproduced}/{len(slugs)} in {time.time() - t0:.0f}s", flush=True)
    if failed:
        print(f"⚠️  {len(failed)} studies failed to reproduce: {failed}")
        return 1
    print(f"✅ report → {out}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None, help="run a single study slug")
    p.add_argument("--out", default="report/index.html")
    p.add_argument("--jobs", type=int, default=None,
                   help="parallel workers (default: $REPRODUCE_JOBS or min(4, cpus))")
    a = p.parse_args()
    sys.exit(main(only=a.only, out=a.out, jobs=a.jobs))

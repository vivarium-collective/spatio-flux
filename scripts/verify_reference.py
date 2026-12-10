#!/usr/bin/env python
"""Reproducible gate for the spatio-flux-test-suite — a thin wrapper over the
shared reproducibility spine (vivarium-workbench ``vwb reproduce``).

Reruns each study's canonical command, regrades it with the study's own tests
(including this workspace's ``artifacts_present`` structural check, registered via
``spatio_flux.evaluators.register_evaluators``), and checks the fresh verdict
reproduces the one recorded in ``study.yaml``. The rerun + evaluate + outcome-write
this script used to hand-roll now live once in ``vivarium_workbench.lib.reproduce``
(``vwb reproduce``), so every workspace's reproducibility gate is the same code
path. Only the spatio-flux-specific ``--baseline`` schema-snapshot stays here.

The spine grades the SAME ``artifacts_present`` check this script used to call
directly, plus the study's quantitative tests — so the gate is at least as strict
as before; it writes ``study.yaml`` identically to the old hand-rolled path.

Usage (from the repo root)::

    python scripts/verify_reference.py                 # rerun + grade + gate all studies
    python scripts/verify_reference.py monod_kinetics  # restrict to given slugs
    python scripts/verify_reference.py --strict        # fail on ANY non-reproduction
    python scripts/verify_reference.py --baseline      # rerun, then (re)snapshot references

Exit code is non-zero if any study fails to reproduce, so it works as a CI gate.
"""
import argparse
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from scaffold_studies import STUDIES
from vivarium_workbench.lib import reproduce as spine


def _baseline(slug):
    """Snapshot the (deterministic) composite schema as the regression reference."""
    sdir = os.path.join(REPO, "studies", slug)
    ref_dir = os.path.join(sdir, "reference")
    os.makedirs(ref_dir, exist_ok=True)
    schema = f"{slug}_schema.json"
    shutil.copyfile(os.path.join(sdir, "charts", schema), os.path.join(ref_dir, schema))
    return schema


def _mark(result):
    if result["reproduced"]:
        return "PASS"
    if result["reconcile"] in ("regressed", "error"):
        return "FAIL"
    return result["reconcile"].upper()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", action="store_true",
                    help="rerun, then (re)snapshot studies/<slug>/reference/<slug>_schema.json")
    ap.add_argument("--strict", action="store_true",
                    help="fail on any non-reproduction (changed/new), not just regressions/errors")
    ap.add_argument("slugs", nargs="*", help="restrict to these study slugs")
    args = ap.parse_args(argv)

    os.chdir(REPO)  # the canonical runners write to relative studies/<slug>/ paths
    slugs = args.slugs or [e["slug"] for e in STUDIES]

    report = spine.reproduce_workspace(REPO, slugs=slugs, strict=args.strict)

    if args.baseline:
        # The reruns above produced fresh charts/<slug>_schema.json; snapshot them
        # as the new references (the gate verdicts are moot while re-baselining).
        for slug in slugs:
            print(f"baselined {slug}: reference/{_baseline(slug)}")
        print(f"\nbaselined {len(slugs)} schema references.")
        return 0

    for r in report["results"]:
        print(f"{_mark(r)}  {r['slug']}: {r['detail']}")

    b, s = report["badge"], report["summary"]
    print(f"\nreproduces: {b['message']} [{b['color']}]")
    if s["regressed"]:
        print(f"REGRESSED: {', '.join(s['regressed'])}")
    if s["errored"]:
        print(f"ERRORED:   {', '.join(s['errored'])}")
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

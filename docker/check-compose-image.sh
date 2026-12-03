#!/usr/bin/env bash
# The checks this workspace's compose-api image (docker/compose.Dockerfile) passes before it is pushed: what compose-api
# does with the image, done here first. .github/workflows/compose-image.yml runs it on every build; viva-template's CI
# runs it on a workspace rendered from the template.
#
#   bash docker/check-compose-image.sh <image> <commit> [<document.pbg> ...]
#
# 1. The entrypoint is compose-api's runner, run directly, so it is the container's first process and compose-api's
#    SIGTERM (a time limit, scancel) reaches it: with COMPOSE_CHECKPOINT_SECONDS above 0 (compose-api's deployment sets
#    it) and an emitter that keeps its rows in memory (RAMEmitter), the runner writes the rows it reached before it
#    exits. A shell in between would take the signal instead, and the runner would never see it.
# 2. The org.opencontainers.image.revision label is <commit>: compose-api and vivarium-workbench find an image by its
#    sha-<commit> tag, which can be moved, and trust it only when this label, inside the image's digest, agrees.
# 3. The image's process-bigraph core, the one compose-api's runner builds, has what the workspace's composites need
#    (docker/check_core.py, run in the image): no vivarium_workbench; every Process and Step class of the workspace's
#    package under its dotted name, the address vivarium-workbench sends compose-api (local:<module>.<class>); a warning
#    for a module the image cannot import and for a type a Catalog module registers only in its own build_core.
# 4. compose-api's job command, as a user that is not root: a document with no processes, then each <document.pbg>,
#    in docker, and, when apptainer is installed, the way compose-api's job runs it (apptainer run --compat, the image
#    read-only, the experiment directory bound at /experiment, the job's environment file: event sinks under
#    /experiment/events, periodic result writes on). Each run must write its results and its final state.
set -euo pipefail

usage="usage: check-compose-image.sh <image> <commit> [<document.pbg> ...]"
image=${1:?$usage}
commit=${2:?$usage}
shift 2
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
steps=3

entrypoint=$(docker image inspect --format '{{json .Config.Entrypoint}}' "$image")
test "$entrypoint" = '["/opt/venv/bin/python","/opt/runner.py"]' \
  || { echo "the entrypoint is $entrypoint, not compose-api's runner run directly"; exit 1; }
echo "entrypoint: $entrypoint"

revision=$(docker image inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$image")
test "$revision" = "$commit" || { echo "the revision label is '$revision', not $commit"; exit 1; }
echo "org.opencontainers.image.revision: $revision"

project=$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["project"]["name"])' \
  "$root/pyproject.toml")
# check_core.py runs in the image, given on stdin: no file of this checkout is mounted into it.
docker run --rm -i --entrypoint /opt/venv/bin/python "$image" - "$project" "$(cat "$root/workspace.yaml")" \
  < "$here/check_core.py"

work=$(mktemp -d)
volume="compose-check-$$"
cleanup() {
  docker volume rm -f "$volume" > /dev/null 2>&1 || true
  rm -rf "$work"
}
trap cleanup EXIT
mkdir -p "$work/documents"
# No processes, one emitter: compose-api's runner writes a results file only when an emitter emitted.
cat > "$work/documents/no-processes.pbg" <<'PBG'
{"state": {"level": 1.0, "emitter": {"_type": "step", "address": "local:RAMEmitter",
  "config": {"emit": {"level": "float"}}, "inputs": {"level": ["level"]}}}}
PBG
# What compose_api/simulation/job_script.py writes to the job's pbg.env, less its trace identifiers.
cat > "$work/pbg.env" <<'ENV'
PBG_EVENT_TAGS=backend=check
PBG_EVENT_SINKS=file:/experiment/events/engine-{source}.jsonl
COMPOSE_CHECKPOINT_SECONDS=60
ENV
for document in "$@"; do
  cp "$document" "$work/documents/"
done

# Each run's output: results_<date>[<tz>#<time>].pber (JSON) and state_<date>#<time>.pbg (compose-api's runner).
check_output() {
  local output=$1 what=$2 results
  results=$(find "$output" -maxdepth 1 -name 'results_*.pber' | head -n 1)
  test -n "$results" || { echo "$what wrote no results file"; ls -la "$output"; exit 1; }
  python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$results" \
    || { echo "$what wrote results that are not JSON"; exit 1; }
  find "$output" -maxdepth 1 -name 'state_*.pbg' | grep -q . || { echo "$what wrote no final state"; exit 1; }
  echo "$what: $(basename "$results")"
}

# Docker, through a volume rather than a bind mount, so the same steps run on any Docker host: the documents go in
# and the output comes out as tar streams, and the job command itself goes through the image's own entrypoint.
docker volume create "$volume" > /dev/null
tar -C "$work/documents" -cf - . | docker run --rm -i --user 0 -v "$volume:/experiment" --entrypoint /bin/sh "$image" \
  -c 'tar -xf - -C /experiment && mkdir -p /experiment/events && chmod -R a+rwX /experiment'
for path in "$work"/documents/*.pbg; do
  document=$(basename "$path")
  docker run --rm -v "$volume:/experiment" --entrypoint /bin/sh "$image" -c 'rm -rf /experiment/output'
  docker run --rm --user 1000:1000 --env-file "$work/pbg.env" -v "$volume:/experiment" "$image" \
    run "/experiment/$document" -o /experiment/output -n "$steps"
  rm -rf "$work/docker-output" && mkdir -p "$work/docker-output"
  docker run --rm -v "$volume:/experiment" --entrypoint /bin/sh "$image" -c 'tar -cf - -C /experiment/output .' \
    | tar -xf - -C "$work/docker-output"
  check_output "$work/docker-output" "docker, as user 1000, $document"
done

if ! command -v apptainer > /dev/null; then
  echo "apptainer is not installed: the docker runs above are the only job-command checks"
  exit 0
fi
test "$(id -u)" != 0 || { echo "run the apptainer check as a user that is not root, as compose-api's jobs run"; exit 1; }
apptainer build "$work/image.sif" "docker-daemon://$image"
for path in "$work"/documents/*.pbg; do
  document=$(basename "$path")
  rm -rf "$work/experiment" "$work/apptainer-work" && mkdir -p "$work/experiment/events" "$work/apptainer-work"
  cp "$path" "$work/experiment/"
  # compose_api/simulation/job_script.py: singularity run --compat --workdir <w> --env-file <pbg.env> --bind <dir>:/experiment
  apptainer run --compat --workdir "$work/apptainer-work" --env-file "$work/pbg.env" \
    --bind "$work/experiment:/experiment" "$work/image.sif" \
    run "/experiment/$document" -o /experiment/output -n "$steps"
  check_output "$work/experiment/output" "apptainer --compat, as $(id -un), $document"
done

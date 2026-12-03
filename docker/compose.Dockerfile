# This workspace's image for compose-api (a prebuilt environment): its package and runtime dependencies, and
# compose-api's own runner (docker/runner.py, vendored) as the entrypoint, answering compose-api's job command
#
#   singularity run --compat --workdir <w> --bind <dir>:/experiment <image> run /experiment/<doc> -o <out> -n <t>
#
# .github/workflows/compose-image.yml builds, checks (docker/check-compose-image.sh) and pushes it. Build it yourself
# from the repository root (linux/amd64 is the cluster's architecture):
#
#   docker build --platform linux/amd64 -f docker/compose.Dockerfile --build-arg REVISION="$(git rev-parse HEAD)" .
#
# The image holds what the package needs to run its processes, not the dashboard: `uv sync --no-default-groups` leaves
# out pyproject.toml's default `workbench` group. The package is installed as a wheel, not editable, because
# process-bigraph's discovery (allocate_core, which the runner uses) skips editable installs. With a committed uv.lock
# the build installs exactly it (--locked fails when it is out of date with pyproject.toml).
# Python 3.12: pyproject.toml requires-python is ">=3.11,<3.13".
ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM ${PYTHON_IMAGE} AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /src
COPY . /src
RUN if [ -f uv.lock ]; then locked=--locked; else locked=; fi \
    && uv sync --no-default-groups --no-editable $locked

# One base image in both stages: the venv's Python is the base image's.
FROM ${PYTHON_IMAGE}
ARG REVISION=unknown
ARG SOURCE=
# compose-api and vivarium-workbench trust an image found by its sha-<commit> tag only when this label, inside the
# image's digest, is that commit.
LABEL org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.source="${SOURCE}"
# libexpat1: the SBML family of wheels (python-libsbml, -libsedml, -libnuml, -libcombine; cobra, amici and tellurium
# import them) links libexpat.so.1 without bundling it, and the slim image has none.
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
COPY docker/runner.py /opt/runner.py
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
# The runner itself is the container's first process, so compose-api's SIGTERM (a time limit, scancel) reaches it: with
# COMPOSE_CHECKPOINT_SECONDS above 0 (compose-api's deployment sets it) and an emitter that keeps its rows in memory
# (RAMEmitter), the runner writes the rows it reached before it exits. A shell in between would take the signal instead.
ENTRYPOINT ["/opt/venv/bin/python", "/opt/runner.py"]

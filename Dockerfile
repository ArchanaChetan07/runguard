# syntax=docker/dockerfile:1.7
# RunGuard CLI and library on a CPU PyTorch: verify, replay, report and dashboard audit logs,
# or use it as a base for a training job. CUDA: build with TORCH_INDEX pointing at a CUDA wheel
# index on a CUDA base image (docs/container_installation.md). TorchFT is not included
# (optional: `pip install runguard-train[torchft]` on Linux), nor is a TorchFT lighthouse.
#
#   docker build -t runguard:dev .
#   docker run --rm -v "$PWD/audit:/data/audit" runguard:dev verify /data/audit/run.jsonl

# python:3.12-slim-trixie, pinned by digest (multi-arch index): rebuilds start from the same base
ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ${PYTHON_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip install "build==1.6.1" && python -m build --wheel --outdir /dist

FROM ${PYTHON_IMAGE}
ARG TORCH_VERSION=2.10.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.title="runguard" \
      org.opencontainers.image.description="Detect, diagnose and recover failing PyTorch training runs, with an auditable recovery report" \
      org.opencontainers.image.source="https://github.com/ArchanaChetan07/runguard" \
      org.opencontainers.image.documentation="https://github.com/ArchanaChetan07/runguard/blob/master/docs/container_installation.md" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    RUNGUARD_AUDIT_DIR=/data/audit \
    RUNGUARD_CHECKPOINT_DIR=/data/checkpoints
COPY docker/requirements.txt /opt/runguard/requirements.txt
COPY --from=build /dist/ /tmp/dist/
# torch from the CPU wheel index first, so the package's `torch` requirement is already met and
# no CUDA wheel is pulled; then the pinned direct dependencies and RunGuard's own wheel. The full
# resolved set is written to /opt/runguard/requirements.lock (and is in the image's SBOM).
RUN python -m pip install --index-url "${TORCH_INDEX}" "torch==${TORCH_VERSION}" \
 && python -m pip install -r /opt/runguard/requirements.txt \
 && python -m pip install --no-deps /tmp/dist/*.whl \
 && python -m pip check \
 && python -m pip freeze > /opt/runguard/requirements.lock \
 && rm -rf /tmp/dist \
 && useradd --uid 10001 --user-group --create-home --shell /usr/sbin/nologin runguard \
 && mkdir -p /data/audit /data/checkpoints \
 && chown -R 10001:10001 /data
USER 10001:10001
WORKDIR /data
VOLUME ["/data/audit", "/data/checkpoints"]
HEALTHCHECK --interval=60s --timeout=10s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import runguard, torch; assert runguard.__version__"]
ENTRYPOINT ["runguard"]
CMD ["--help"]

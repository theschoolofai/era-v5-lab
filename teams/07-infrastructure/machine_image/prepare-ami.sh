#!/bin/bash
# prepare-ami.sh
# EC2 user data, run once as root on first boot. launch-ec2.sh prepends the
# GITHUB_REPO and DOCKER_DIR exports, so both must be set when this runs.
# DOCKER_DIR is the repo-relative directory holding Dockerfile, requirements-pinned.txt
# and nccl_test.py. Its parent directory is the v5prod tree.
#
# Steps: build the Docker image, then run the multi-GPU NCCL test in it.
#
# Log: /var/log/prepare-ami.log (cloud-init output is also in /var/log/cloud-init-output.log).
# The instance is a spot instance and cannot be stopped. The script prints a result marker
# (PREPARE_AMI_RESULT=SUCCESS or FAILED) to the console. launch-ec2.sh reads it from the
# console output, then terminates the instance itself and snapshots the root volume.
# On success this script stops Docker, syncs the disk and waits to be terminated.
# On failure the instance stays running so the log can be inspected.

set -Eeuo pipefail

LOG_FILE=/var/log/prepare-ami.log
CLONE_DIR=/opt/app
TAG="${TAG:-v5prod-train:dev}"

exec > >(tee -a "$LOG_FILE") 2>&1
log() { echo "[$(date -u +%FT%TZ)] $*"; }
# Printed to stdout and to the serial console, where launch-ec2.sh looks for it.
marker() { echo "PREPARE_AMI_RESULT=$1"; echo "PREPARE_AMI_RESULT=$1" > /dev/console 2>/dev/null || true; }
trap 'log "ERROR: failed at line $LINENO (exit $?). Instance left running for inspection."; marker FAILED' ERR

log "prepare-ami starting"
: "${GITHUB_REPO:?GITHUB_REPO not set}"
: "${DOCKER_DIR:?DOCKER_DIR not set}"

export DEBIAN_FRONTEND=noninteractive
# The Deep Learning Base AMI already ships Docker and the NVIDIA container toolkit.
missing=()
for tool in git rsync; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
if (( ${#missing[@]} )); then
  log "Installing ${missing[*]}"
  apt-get update -y
  apt-get install -y "${missing[@]}"
fi

log "Checking GPU and Docker NVIDIA runtime"
nvidia-smi
docker info --format '{{json .Runtimes}}' | grep -q nvidia || { log "ERROR: Docker has no nvidia runtime"; exit 1; }

log "Cloning $GITHUB_REPO into $CLONE_DIR"
rm -rf "$CLONE_DIR"
git clone --depth 1 "$GITHUB_REPO" "$CLONE_DIR"

HERE="$CLONE_DIR/$DOCKER_DIR"
[[ -f "$HERE/Dockerfile" ]] || { log "ERROR: no Dockerfile in $HERE"; exit 1; }

log "Assembling build context from $HERE"
CTX="$(mktemp -d)"
rsync -a --exclude "__pycache__" --exclude "*.bak*" --exclude "cache/" --exclude "_v4_ref/" \
  --exclude ".git" --exclude "docker/" \
  "$HERE/../" "$CTX/v5prod/"
cp "$HERE/Dockerfile" "$HERE/requirements-pinned.txt" "$HERE/nccl_test.py" "$CTX/"

log "Docker image build started: $TAG"
docker build -t "$TAG" "$CTX"
log "Docker image build finished: $TAG"

# Multi-GPU NCCL test. A GPU is not available during `docker build`, so it runs here against
# the built image. torchrun is the entrypoint and nccl_test.py needs only torch.
# The script is the copy baked into the image (/opt/nccl_test.py).
NGPU="$(nvidia-smi -L | wc -l)"
log "NCCL multi-GPU test started ($NGPU GPUs)"
(( NGPU >= 2 )) || log "WARNING: only $NGPU GPU on this instance, the NCCL test is not multi-GPU"
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  -e NCCL_DEBUG=WARN \
  --entrypoint torchrun "$TAG" --standalone --nproc_per_node="$NGPU" /opt/nccl_test.py
log "NCCL multi-GPU test finished"

rm -rf "$CTX"

log "Preparation complete. Stopping Docker and syncing so the root volume is consistent."
systemctl stop docker.socket docker || true
sync
log "Waiting for launch-ec2.sh to terminate this instance"
marker SUCCESS
sleep infinity

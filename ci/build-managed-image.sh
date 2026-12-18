#!/usr/bin/env bash
# Run only in the credential-free Linux builder for a reviewed source tag.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_RUNTIME:?supply a reviewed base image by digest}"
: "${TRANSFER:?supply the Linux amd64 transfer client}"
: "${TRANSFER_SHA256:?supply its approved SHA-256}"
: "${RELEASE_TAG:?supply the source tag}"
: "${SOURCE_SHA:?supply the release commit}"
: "${CUDA_BASE_DIR:?supply the approved OCI base manifest and config directory}"
out=${1:?fresh absolute private bundle directory}
[[ "$out" =~ ^/[a-zA-Z0-9_./-]+$ && ! -e "$out" && ! -L "$out" ]] || exit 1
[[ "$SOURCE_SHA" =~ ^[a-f0-9]{40}$ && "$RELEASE_TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || exit 1
[[ "$CUDA_RUNTIME" =~ ^[a-zA-Z0-9./:_-]+@sha256:[0-9a-f]{64}$ ]] || exit 1
[[ "$TRANSFER_SHA256" =~ ^[a-f0-9]{64}$ ]] || exit 1
[[ "$(git rev-parse HEAD)" == "$SOURCE_SHA" && "$(git rev-parse "refs/tags/$RELEASE_TAG^{commit}")" == "$SOURCE_SHA" ]] || exit 1
status=$(git status --porcelain --untracked-files=all)
test -z "$status"
# Resolve the toolkit from the same compiler Cargo will use. Validate the
# pinned base and transfer client before compilation or any BuildKit step.
CUDA_PATH=$(python3 -B scripts/managed/check_build.py)
export CUDA_PATH
base="$CUDA_RUNTIME"
options=(--network none --platform linux/amd64 --pull=false --provenance=false --sbom=false)
cuda_build=(cargo)
if [[ ${TRAINER_CPU_BUILD:-0} == 1 ]]; then
  # No driver on the host. Pass the link stub only to the CUDA build, and
  # mount it for one loader check in BuildKit. Never copy it into runtime/.
  stub="$CUDA_PATH/probe/libcuda.so.1"
  test -f "$stub" && test "$stub" -ef "$CUDA_PATH/lib64/stubs/libcuda.so" || exit 1
  test -d "$CUDA_BASE_DIR/layout"
  cuda_build=(env "LIBRARY_PATH=$CUDA_PATH/lib64/stubs" cargo)
  base=trainer-base
  options+=(--build-context "trainer-base=oci-layout://$CUDA_BASE_DIR/layout@${CUDA_RUNTIME#*@}"
           --secret "id=driver,src=$stub" --no-cache)
fi
umask 077
mkdir "$out"
export CARGO_NET_OFFLINE=true
cargo build --offline --locked --release --target-dir "$out/control" --manifest-path trainer/Cargo.toml --features restore-test
"${cuda_build[@]}" build --offline --locked --release --target-dir "$out/cuda" --manifest-path trainer/Cargo.toml --features cuda
cargo build --offline --locked --release --target-dir "$out/cuda" --bin nnue-eval
install -m 0555 -- "$TRANSFER" "$out/cuda/release/jaws-gpu-transfer"
test "$(sha256sum "$out/cuda/release/jaws-gpu-transfer" | cut -d' ' -f1)" = "$TRANSFER_SHA256"
python3 -B scripts/managed/package_device.py stage "$out/stage" --bin-dir "$out/cuda/release" \
  --control "$out/control/release/braveheart-trainer"
mkdir "$out/context"
cp -a "$out/stage/runtime" "$out/context/"
descriptor=$(sha256sum "$out/stage/descriptor.json" | cut -d' ' -f1)
# Single-platform OCI manifest. The separate record carries source and lock provenance.
docker buildx build \
  "${options[@]}" --build-arg "CUDA_RUNTIME=$base" --file scripts/managed/Containerfile \
  --label "org.opencontainers.image.revision=$SOURCE_SHA" --label "org.opencontainers.image.version=$RELEASE_TAG" \
  --label "io.braveheart.trainer.descriptor.sha256=$descriptor" \
  --metadata-file "$out/build.json" --output "type=oci,oci-mediatypes=true,compression=gzip,dest=$out/image.oci.tar" "$out/context"
python3 -B scripts/managed/image_record.py "$out"

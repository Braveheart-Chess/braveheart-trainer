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
umask 077
mkdir "$out"
export CARGO_NET_OFFLINE=true
cargo build --offline --locked --release --target-dir "$out/control" --manifest-path trainer/Cargo.toml --features restore-test
cargo build --offline --locked --release --target-dir "$out/cuda" --manifest-path trainer/Cargo.toml --features cuda
cargo build --offline --locked --release --target-dir "$out/cuda" --bin nnue-eval
install -m 0555 -- "$TRANSFER" "$out/cuda/release/jaws-gpu-transfer"
test "$(sha256sum "$out/cuda/release/jaws-gpu-transfer" | cut -d' ' -f1)" = "$TRANSFER_SHA256"
python3 -B scripts/managed/package_device.py stage "$out/stage" --bin-dir "$out/cuda/release" \
  --control "$out/control/release/braveheart-trainer"
mkdir "$out/context"
cp -a "$out/stage/runtime" "$out/context/"
descriptor=$(sha256sum "$out/stage/descriptor.json" | cut -d' ' -f1)
# Single-platform OCI manifest. The separate record carries source and lock provenance.
docker buildx build --network none --platform linux/amd64 --pull=false --provenance=false --sbom=false \
  --build-arg "CUDA_RUNTIME=$CUDA_RUNTIME" --file scripts/managed/Containerfile \
  --label "org.opencontainers.image.revision=$SOURCE_SHA" --label "org.opencontainers.image.version=$RELEASE_TAG" \
  --label "io.braveheart.trainer.descriptor.sha256=$descriptor" \
  --metadata-file "$out/build.json" --output "type=oci,oci-mediatypes=true,compression=gzip,dest=$out/image.oci.tar" "$out/context"
python3 -B scripts/managed/image_record.py "$out"

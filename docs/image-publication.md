# Managed image publication

The [project declaration](../.jaws/project.hcl) requests a private Development repository and three independent jobs. The owner grants the repository and maps the jobs to publishing, restore qualification and training. Its `publish` job grants only registry publication. The [fixed experiment](../experiments/restore-small.json) is tracked separately from the older CPU example.

The [workflow example](../ci/publish-managed-image.yml.example) is inactive. It proposes automatic publication on a stable Trainer release. It has no production destination and never requests a GPU or updates a service. Existing source releases remain unchanged.

## Adoption

1. The example pins the [Core v0.41.0 action](https://github.com/Jaws-Platform/core/tree/7d8181fda34a4834979cabfac3afdf40fc65e312/.github/actions/publish-image) at its full release commit. Verify the source and release before updating that pin. A service publishing binding cannot be substituted.
2. Have the owner validate the platform and this project together. Review one private `braveheart-trainer` repository and its `publish` job in Development. Bind the exact GitHub repository and protected `publish` environment, restrict access to protected release tags and verify immutable tags and retention. Keep the two Core output documents as the `repository` and `publisher` objects of `JAWS_IMAGE_BINDING`. Retain prior image versions for recovery.
3. The example assumes separate isolated ephemeral Linux amd64 runners with private artifact storage. Never expose either runner to pull requests, forks or unrelated repositories. Restrict runner groups to the approved release workflow. Protect the build inputs and output store from other runs. Seal the builder's output before exposing an owner-controlled read-only snapshot at `/private-builds/<run-id>-<build-attempt>` on the publisher. Only the archive, record and stage descriptor are needed there. Preserve the complete private build for the independent reviewer. Keep the archive, control and descriptor out of public Actions artifacts and logs.
4. The builder needs Python 3.10+, jq, Git, a pinned Rust and CUDA toolchain, cached locked sources and an isolated Buildx builder with a cached base. Set `CUDA_RUNTIME` to a reviewed base by digest with the [required runtime layout](managed-gpu.md#cuda-build-boundary). Use a single-platform OCI base with gzip or uncompressed layers, a configured PATH, no build triggers, volumes or health check, and an unused `/opt/braveheart`. Place its exact raw manifest and config at `/opt/jaws/cuda-base/manifest.json` and `config.json`. The manifest bytes must hash to the approved base digest. Supply the reviewed standalone amd64 client at `/opt/jaws/jaws-gpu-transfer` and `TRANSFER_SHA256` separately. The builder receives no OIDC or cloud authority. The publisher needs Python 3.10+, Git, the AWS CLI, Skopeo, scratch space for a private archive copy and extraction, and read access to the sealed run directory. The publisher references the pinned public action directly and checks out no project code.
5. Review the protected runner and tag policy, storage, costs and build evidence before installing a workflow. No workflow is installed by adding this example. Re-run `actionlint -config-file ci/actionlint.yaml ci/publish-managed-image.yml.example` and `python3 -B scripts/managed/test_image_record.py` locally.

## Local builder preflight

On the isolated Linux amd64 builder set `CUDA_RUNTIME`, `CUDA_BASE_DIR`, `TRANSFER` and `TRANSFER_SHA256` to the reviewed values above. Run `python3 -B scripts/managed/check_build.py`. This reads local files only and prints the toolkit root. The build script exports that value as `CUDA_PATH` before creating the bundle. If already set, it must match the executable `nvcc` on PATH and have a `lib64` directory.

The check matches a supplied `RELEASE_TAG` to the source release manifest. It verifies the raw base manifest and config and rejects external blob references, inherited build triggers, a custom shell, duplicate environment keys, loader injection and relative PATH entries. The standalone transfer client must match its approved digest and have static Linux amd64 ELF program headers with an executable entry point. The build checks the installed copy again. These structural checks do not establish binary provenance or runtime compatibility.

The preflight cannot verify driver compatibility or prove that the builder has all layers. Before adoption, qualify a preloaded builder with registry egress blocked, a working OCI exporter and a full offline CUDA build. BuildKit's `--network none` limits build instructions. Base image resolution also needs an isolated builder.

## Release boundary

[Build](../ci/build-managed-image.sh) checks the tagged source, stages the pinned CUDA trainer and CPU control separately, and puts only the runtime into a single linux/amd64 image. [Record verification](../scripts/managed/image_record.py) checks the Buildx digest, OCI config, fixed entry point, UID, working directory, version, source and descriptor labels. The [archive verifier](../scripts/managed/verify_oci.py) hashes each referenced blob, matches the approved base layers and environment and compares the actual runtime paths, modes and bytes to the stage. It permits one payload layer plus empty build steps. It rejects any additional files, symlinks and unsupported export shapes. Qualify the specific Buildx and base combination before adoption.

The private record binds the manifest and archive hashes, base image, dependency locks, evaluator pin and client. It is build evidence, with no authority to enroll a trainer.

The publisher cross-checks the tag, source, base, transfer client, descriptor and build record. The workflow pins the Core action by commit. Core checks the complete archive hash against the build output and verifies the manifest digest. It publishes the version and `sha-<full commit>` tags from the same archive. Use only the verified digest after both agree. The action checks both tags before writing. The two writes are separate. If only one succeeded, rerun the failed publisher with the original build attempt and retained bytes. A conflicting tag requires investigation and a new approved version. Never overwrite a tag or rebuild on an interrupted training host.

Before qualification the operator must independently verify the image provenance and descriptor, [bind the checker](managed-gpu.md#cuda-build-boundary), review numbered Batch definitions for the same digest and enroll them separately. Require a fresh restore qualification for the new image and a separate human approval for each campaign. No research datasets, promotion or Production replication are enabled.

## Build on a GitHub-hosted CPU runner

[Build managed CUDA image](../.github/workflows/hosted-cuda.yml) is a manual build for a protected stable release tag that contains the workflow. It uses an Ubuntu 24.04 x64 CPU runner. It needs no self-hosted runner, AWS credentials, GPU, positions bucket or publisher role. GitHub runner time, disk and artifact storage still need budget review. Builds do not start on pull requests, pushes or releases. The separate publishing example above stays inactive.

### Owner setup

Protect the release tag pattern and restrict a GitHub environment named `cuda-build` to reviewed release tags. Require a reviewer for each build. Only use a revision reviewed for this purpose. The manual workflow must be present on the default branch and selected tag. Set the following environment variables after reviewing the inputs independently.

| Variable | Value |
| --- | --- |
| `CUDA_RUNTIME` | Anonymous, pullable registry path with an immutable single-platform OCI manifest digest. Use `registry/path@sha256:…`. The image must meet the [runtime requirements](managed-gpu.md#cuda-build-boundary), including Python, compatible glibc, CUDA libraries in the loader cache and an empty writable `/work`. Verify that it contains no driver substitute. |
| `CUDA_VERSION` | Exact NVIDIA redistribution release label, with three numeric components. Match the runtime and intended driver. |
| `CUDA_REDIST_SHA256` | SHA-256 of the exact reviewed manifest bytes from `https://developer.download.nvidia.com/compute/cuda/redist/redistrib_<version>.json`. |
| `BUILDKIT_IMAGE` | Reviewed, anonymously pullable BuildKit image with registry path and SHA-256 digest. Require support for named OCI layout contexts, temporary secret mounts and direct OCI export. |
| `CUDA_RECIPIENT` | Single-line base64 of one ASCII-armored OpenPGP public encryption key for the reviewer. Use a public identity suitable for workflow logs. |
| `CUDA_RECIPIENT_SHA256` | SHA-256 of that exact armored key before base64 encoding. Verify its fingerprint independently. Keep the private key off GitHub. |

From a trusted keyring, export only the selected public key. Preserve line endings.

```sh
gpg --armor --export "$REVIEWER_FINGERPRINT" > reviewer.asc
shasum -a 256 reviewer.asc
base64 < reviewer.asc | tr -d '\n'
```

The [runner script](../ci/hosted-cuda.sh) stages public inputs using the network. The protected NVIDIA manifest must provide Linux x86_64 archives for cuda_cudart with the driver stub, cuda_nvcc, cuda_nvrtc and libcublas, plus libnvjitlink when listed. Check tool and image compatibility before selecting a release. The runner verifies the archive hashes, fetches the locked Cargo dependencies, rebuilds the static transfer client from Worker v0.16.0 with Go 1.27.5 and checks its digest. It uses Rust 1.100.0. The runner requires at least 10 GiB free at preflight. Large images or toolchains may require more. The runtime must already exist. This workflow does not create a CUDA base from a stock Linux image.

The shared build compiles with Cargo offline. Skopeo stages the digest-pinned base locally. Buildx uses it as an OCI layout with networking disabled for build instructions. The GitHub host remains networked. The builder checks each base layer for conventional driver stub paths and checks the Trainer's dynamic dependencies for the CUDA driver, NVRTC and cuBLAS. It rejects embedded library search paths. These checks supplement independent review of the base. This workflow cannot certify an air-gapped machine. The toolkit driver stub supplies link symbols and the loader name for the two `managed-backend` checks. That command reports the compiled feature without selecting a device. BuildKit mounts the stub temporarily. The image context contains only the staged runtime. The existing verifier compares every added layer against the stage and checks the base, descriptor and immutable source.

### Review a completed build

Select **Build managed CUDA image** in Actions and choose a protected, published release tag. Check the tag, SHA, run and attempt before approving. A failed build is ineligible. The only uploaded file on success is `trainer-cuda.tar.gpg`, with one-day retention requested. Record the ciphertext and hosted receipt digests from the build step of the exact successful run and attempt. A retry has its own receipt even if the source tag is unchanged. Reject any different or missing digest. The artifact wrapper ZIP has a separate digest.

On the private review host, use a clean checkout of the exact tagged source. Set `SOURCE_SHA`, `RELEASE_TAG`, `CUDA_RUNTIME`, `CUDA_VERSION`, `CUDA_REDIST_SHA256`, `BUILDKIT_IMAGE` and `RECEIPT_SHA256` from independent review records. Set `GITHUB_RUN_ID` and `GITHUB_RUN_ATTEMPT` to the numeric run and attempt shown by Actions. Set `RECIPIENT_SHA256` to the independently reviewed value of `CUDA_RECIPIENT_SHA256`. Set `ENCRYPTED_SHA256` to the ciphertext checksum and `BUNDLE` to the absolute file path. Use Python 3.12 or later, a trusted PATH and a fresh private directory.

```sh
set -euo pipefail
umask 077
test "$(git rev-parse HEAD)" = "$SOURCE_SHA"
test "$(git rev-parse "refs/tags/$RELEASE_TAG^{commit}")" = "$SOURCE_SHA"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(shasum -a 256 "$BUNDLE" | cut -d' ' -f1)" = "$ENCRYPTED_SHA256"
review=$(mktemp -d)
gpg --output "$review/returned.tar" --decrypt "$BUNDLE"
python3 -B scripts/managed/hosted.py unpack "$review/returned.tar" "$review/input"
export SOURCE_SHA RELEASE_TAG CUDA_RUNTIME CUDA_VERSION CUDA_REDIST_SHA256 BUILDKIT_IMAGE RECEIPT_SHA256
export GITHUB_RUN_ID GITHUB_RUN_ATTEMPT RECIPIENT_SHA256
python3 -B scripts/managed/hosted.py verify "$review/input"
```

The verifier checks the run, attempt, recipient, input pins and complete file inventory against the protected receipt. It then reconstructs the record from the clean tagged checkout without running returned binaries. Discard partial extractions on failure and use a fresh directory to retry. Retain the private evidence for review. The hosted receipt is specific to this workflow. It carries no approval to publish, enroll or spend. Keep the separate protected publisher, immutable ECR readback, independent inspector binding and GPU restore qualification gates. The first hosted build still needs to establish that the selected inputs fit the runner, load correctly and export the expected layers.

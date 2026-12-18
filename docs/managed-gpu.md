# Managed GPU runtime

## Test decision before implementation

Can the Trainer transfer one completed CUDA-format checkpoint through the standalone JAWS client, verify a fresh restore and obtain an independent verdict without delegating cloud access to training? Use the synthetic 128-wide control with WDL 0.5, twelve superbatches, three batches of eight, checkpoint cadence four, the pinned engine, optimizer and scheduler, and split and shuffle seeds one. Vary only the managed execution and transfer path. No research data, GPU experiment, promotion, engine change or cloud operation is authorized.

Keep the change only if the managed CPU rehearsal preserves the original next batch, loss, learning rate, weights, Adam moments, history, validation and model bytes. Require a real negative restore, no duplicate update after recovery, explicit refusal of altered records and independent verification of the submitted model. A CPU run cannot qualify CUDA. A real pass requires two separately observed hosts, an exact matching first-update digest and independent inspection within the installed time limits.

## What changes for a Trainer user

Keep the same GPU class, trainer, optimizer and NNUE format. The existing manual workflow remains usable. Under managed execution the host may disappear while writing a checkpoint. A replacement starts with a clean disk. JAWS must know exactly which state it can safely supply and which result an independent process can verify.

The project supplies [a private image repository and three jobs](../.jaws/project.hcl) and [one fixed experiment](../experiments/restore-small.json). The owner enrolls the code revision, immutable image, schema, allowed profiles, verifier and budgets. The [publish job](image-publication.md) only pushes an image. A user requests qualification or training through the JAWS CLI. Each needs its own human decision. No user Go program, arbitrary shell command, storage key or cloud credential is part of this interface. This example targets Contract 0.22.0 and requires a matching owner declaration. It does not enroll the repository.

## Boundaries

* The [image entry point](../scripts/managed/start.py) accepts no arguments. It waits for the read-only guard input, checks the chosen program against both embedded and supplied digests and executes it in isolated Python mode. The CUDA package requires UID and GID 65532, an empty private work directory and `/run/jaws-gpu/inputs.json`. The external guard enforces image identity and immutable object versions. The [launcher](../scripts/managed/device.py) checks local bytes, bindings, expiry, experiment, role inventory and staged identities. Only the standalone Worker transfer client can report progress through the Unix socket.
* Saves at 4, 8 and 12 stay local until complete. Only superbatch 8 can be used for one continuation. The first update at 9 uses the original reader offset and learning rate. The trainer pauses before the second batch while the launcher uploads the parent, checkpoint, attempt scope and first-update witness. Only an acknowledged transfer permits continuation. The launcher publishes the local acknowledgement only after writing and flushing the entire file. A lost reply, termination signal or expired timer stops the client and trainer. The CPU fixture uses the supplied relative timeout. CUDA also limits this timer to the remaining absolute cutoff. The guard and controller reconcile any durable commitment.
* A new attempt must keep the project, operation, plan and image, load the exact checkpoint and reproduce the witness byte for byte. Qualification also tries a missing momentum file before the real restore. The launcher reports a restore only after the actual first update matches. It never requests a retry or handles billing.
* The [independent inspector](../crates/nnue-eval/src/bin/managed-inspector.rs) is a separate native executable. Worker passes version-checked files under fixed names and verifies the response digest, expected reference and negative control. The checker reads no user-selected paths and executes no trainer code. Its embedded reference covers the uninterrupted CPU trajectory and update 25. It checks parentage, optimizer buffers, score history, quantization, validation, model provenance and engine evaluation. The comparison defaults to exact bytes. A CUDA-only build can set a tolerance up to 0.00001 after separate review. Optimizer tensors must satisfy both absolute and relative bounds for each float, preserving zeros. Losses use an absolute bound and scores use the bound scaled by 400 cp. No such value has been qualified. Both attempts must always match the same exact reference digest.
* The synthetic snapshot uses 49 training records and 8192 validation records with a 40-position sample. This one fixed trial is intentionally narrow. Research data, flexible experiments, other shapes, repeated recovery and candidate promotion require separate work. The [earlier Rook rehearsal](managed-workload.md) remains a separate protocol.

## Offline packaging

Use Python 3.10 or later, a pinned Rust toolchain, cached dependencies and the standalone Worker v0.16.0 transfer program for the build host. From this checkout, set `CLIENT` to the absolute path of that reviewed executable. Keep the fresh output tree.

```sh
work=$(mktemp -d)
cargo build --locked --offline --release --target-dir "$work/build" --bin nnue-eval
cargo build --locked --offline --release --target-dir "$work/build" --manifest-path trainer/Cargo.toml --features restore-test
bins="$work/build/release"
cp "$CLIENT" "$bins/jaws-gpu-transfer"
pkg="$work/package"
python3 -B scripts/managed/package_device.py stage "$pkg" --control "$bins/braveheart-trainer" --bin-dir "$bins" --rehearsal
image="sha256:$(shasum -a 256 "$pkg/descriptor.json" | cut -d' ' -f1)"
python3 -B scripts/managed/package_device.py bind "$pkg" --image "$image"
ref=$(shasum -a 256 "$pkg/reference.bin" | cut -d' ' -f1)
BRAVEHEART_INSPECTION_REFERENCE="$pkg/reference.bin" BRAVEHEART_INSPECTION_SHA256="$ref" cargo build --locked --offline --release --target-dir "$work/build" --bin managed-inspector
```

This gives a CPU rehearsal identity only. Without the reference the inspector fails closed. The [standalone regression](../scripts/managed/rehearse.py) needs no private records. It supplies a temporary Unix socket in place of the guard, uses the packaged launcher, transfer client and inspector, and retains four attempts. It checks the protocol locally. Full JAWS acceptance still requires the actual guard, approvals, storage and controller.

```sh
python3 -B scripts/managed/rehearse.py "$pkg" "$work/records" "$bins/managed-inspector"
```

## CUDA build boundary

On a reviewed Linux amd64 builder, keep the CPU control in its own target directory. Build the same trainer with `--features cuda` instead of `restore-test` into a separate directory alongside Linux amd64 `nnue-eval` and `jaws-gpu-transfer`. Run the same stage command with the CPU control path, the new binary directory and no `--rehearsal`. Verify the descriptor, control digest, both lock hashes, toolchain and package contents against the approved build.

Use the [Containerfile](../scripts/managed/Containerfile) with a reviewed digest-pinned CUDA base, driver-compatible libraries in the loader cache, Python at `/usr/bin/python3` and a writable empty `/work`. Give the image builder a context containing only `runtime/`. Keep the oracle, descriptor, checker, installer and guard outside. Use the verified immutable OCI digest for the separate bind step. Supply the independently reviewed 64-character stage digest with `--descriptor-sha256`. Binding reconstructs the expected programs, checks the exact inventory and validates the controls. The packager cannot establish registry provenance. Supply the independently approved reference SHA-256 to the verifier builder. Only the local rehearsal derives it directly from its output. Build and pin the inspector for the isolated Linux ARM64 verifier with the new reference. Protect the descriptor and inspector separately from the task. Never enroll the rehearsal digest, reference or synthetic authority.

```sh
python3 -B scripts/managed/package_device.py bind "$pkg" --image "$OCI_DIGEST" --descriptor-sha256 "$APPROVED_STAGE_SHA256"
BRAVEHEART_INSPECTION_REFERENCE="$pkg/reference.bin" BRAVEHEART_INSPECTION_SHA256="$APPROVED_REFERENCE_SHA256" cargo build --offline --locked --release --target aarch64-unknown-linux-gnu --bin managed-inspector
```

Before a real campaign, qualify loader and driver compatibility, actual CUDA output and deterministic restore on two exclusive hosts. Check cold startup and end-to-end verification with versioned storage under the installed deadlines. Require an explicit rejection with missing state. Stop after qualification until a new approved campaign exists.

## Offline record, 2026-12-15

The local branch starts at `69d483c` with the v0.5.1 trainer sources and locks. Engine v0.55.1 at `ca62469`, Bullet at `da426a4`, initialization seed 198273612, no self-play generations or label sets. Darwin ARM64 CPU control and Linux ARM64 inspection. Markets and host identities were simulated. The fixture `managed-restore` is a noncandidate. Keep each attempt's inputs, logs, losses, split, training record, acknowledgements and downloads under its local run directory. No bucket writes.

| Local record | Outcome |
| --- | --- |
| trial1 and legacy-restore | The split preserved 36 updates. Legacy restores at 4, 8 and terminal passed with 56 negative controls. |
| integration.rUEt8QPF | The initial restore failed to create nested optimizer directories. The transfer importer now creates parent directories. |
| integration.Kk8n9k5l, integration.lth6h2bt and integration.LnhxgALK | Recovered Spot and reviewed On-Demand attempts passed. The latter two also included the uninterrupted comparison. The last used a single image entry point. |
| integration.UV0LClRB | The package supplied its own HCL, schema and role lists. Three distinct scope-bound restore references matched within their respective operations. The uninterrupted and two recovered results each passed verification of 37 versioned files. |

The final repeat, `integration.TpjkDACJ`, passed with the control digest checked between staging and binding. The model manifests were v94, v156 and v217 in the simulated store. A substituted reference was refused. The ARM64 checker accepted the valid files and rejected foreign scope, plan, lineage, state, model and record cases.

The uninterrupted and resumed net SHA-256 was `8c7717b1350c4088b1fb44efc361376b3f3ff30ef96e26ff91a5957c46915a62`. The pinned engine checked four sample entries with mean absolute difference 4.44 cp and maximum 4.86 cp. These are regression controls only. No GPU ran.

### Pre-PR review, 2026-12-15

Repeat the fixed control above with the same data, seeds, trainer settings, engine and host. Vary package integrity, launch timing and submitted evidence. Require explicit rejection of contradictory records, changed package inputs and invalid references, bounded termination on a lost or delayed acknowledgement, and the same 36 updates and model after recovery. Keep GPU eligibility closed.

The first review pass (`integration.5ZYI07pp`) completed all seven attempts, but the simulated Spot loss interrupted the local acknowledgement write and the audit correctly rejected the empty file. The guard's durable receipt was intact. A complete local receipt is now published atomically. The standalone run `standalone-1` passed all eleven test groups, including cancellation and expiry during transfer. The legacy restore suite repeated with all 56 negative controls passing.

After the fix, runs `integration.1uwtzkOt` and `integration.z5luVcwf` passed the full audit. Each had four completed admissions, seven attempts and no pending events or held slots. Both recovered trajectories matched the control over 36 updates, with model versions v94, v156 and v217 matching the net digest above. The two ARM64 checker builds were identical. A fresh reviewer build (`portable.AanSsYY4`) produced identical runtime programs, descriptor, reference and native checker, and passed all 11 test groups.

The original checker accepted conflicting candidate flags, a changed scorer difference and an extra terminal log event. Its binder accepted a relabelled CPU descriptor. Each regression case now fails closed. The optional numeric comparison now protects tiny Adam moments with a relative bound. All of these measurements used the exact CPU setting. CUDA and live deadlines remain unverified.

### Publication integration decision

Repeat the synthetic CPU control with the same engine, data, initialization and schedule. Vary only the project declaration, experiment location and image handoff. Require all 36 updates, the same model digest, both non-dispatchable previews and a negative release test on the rehearsal package. No GPU experiment or candidate promotion.

The publication review on 2026-12-15 used the v0.6.0 source plus the proposed image job. The Darwin ARM64 run `portable.CMfxVBQz` passed the 11 protocol groups. The separate race integration `integration.8WVJ5n0L` used a simulated two-market site with the new project declaration. Qualification, Spot recovery, reviewed On-Demand recovery and uninterrupted training completed across seven attempts. The recovered updates and all three downloads matched the same 36-update CPU control and net SHA-256 above. The image publication tests used an inert OCI archive, with the CPU package explicitly ineligible for CUDA release. No real registry, GPU, research data or paid resources were used.

### Publication review decision

Repeat the publication integration control above after tightening archive verification and the two-tag handoff. Hold the selected engine, CPU fixture, schedule, settings and seeds fixed. Keep the change only if the same 36 updates and model survive both recovery cases, altered image payloads and conflicting tags are rejected, and both previews remain blocked. The archive tests use inert local files. No GPU experiment or promotion.

The second publication review used the v0.6.0 source plus the image changes on the same Darwin ARM64 host. Run `portable.9COgBJJZ` passed all 11 protocol groups. Run `integration.uGKcp0or` under the race detector completed four admissions across seven attempts with 62 events. Each 24-update prefix and 12-update continuation matched the uninterrupted control. The three 37-part downloads matched the net SHA-256 above. The local archive tests refused a changed trainer even after the image hashes were recomputed. The private registry simulation rejected a conflicting commit alias before writing the version. These tests grant no CUDA eligibility.

## Hosted CPU build controls

Keep the pinned engine, both locks, CUDA backend selection, CPU reference, experiment, checkpoint schedule and golden values fixed. Change only how the builder supplies link and probe libraries and transports the result. Require the original 36 CPU updates and control net, rejection of a CPU archive as a CUDA build, temporary driver linkage only, and encrypted recovery of the review files with their exact runtime permissions. The hosted acceptance step still requires a real Linux build and independent readback of that build.

The local Darwin ARM64 checks based on Trainer v0.7.1 passed the 11 synthetic launcher and inspector cases, nine image verifier cases and 11 hosted builder controls. The control net remained `8c7717b1350c4088b1fb44efc361376b3f3ff30ef96e26ff91a5957c46915a62`. The shell test records the compiler and Buildx arguments. The encryption test uses an ephemeral local OpenPGP recipient. Early checks exposed empty array handling in the private builder on older Bash and repeated directory permission filtering during unpack. Both cases are covered by the passing controls. No GitHub-hosted run, CUDA compilation, GPU experiment, publication or promotion took place.

The follow-up review of `120b6ea` found that the original receipt omitted the run, attempt and some auxiliary files. It also relied on the compiled backend label for library selection. The revised controls compare the complete handoff with the protected receipt and check the linked libraries and base layers. Keep the same synthetic inputs and engine pins. Require rejection of a different attempt, changed recipient, extra stage file, unexpected library path or misplaced driver stub. Exercise the workflow commands with local substitutes for GitHub, downloads and build tools. Hosted CPU build qualification remains pending.

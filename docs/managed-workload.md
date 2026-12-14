# Managed workload rehearsal

## Decision before the test

Does passing the synthetic restore fixture through a JAWS guard preserve every update across a process loss? Change only the interruption and transfer path. Use the [existing synthetic control](restore.md), the same pinned engine, schedule, seeds, CPU backend and 128-wide shape. No self-play data, market purchase or candidate promotion is involved.

Require identical updates through the checkpoint at 8 and all 12 updates from superbatch 9, the same validation losses and final bytes, explicit rejection of missing optimizer state and incompatible models, and no second retry or duplicate charge. Record all attempts, including failures. This cannot qualify a GPU or grant approval.

## Build the local package

Use Python 3.10 or newer on Unix, the cached locked Rust dependencies and a trusted local build of [Worker v0.11.0](https://github.com/Jaws-Platform/worker/releases/tag/v0.11.0) for the host platform. From the Trainer checkout, set `WORKER` to the absolute path of that binary. The output parent must be fresh.

```sh
cargo build --locked --offline --release --manifest-path trainer/Cargo.toml --features restore-test --target-dir target/managed
cargo build --locked --offline --release --bin nnue-eval --target-dir target/managed
work=$(mktemp -d)
python3 -B scripts/managed/package_fixture.py "$work/package" "$WORKER" --bin-dir target/managed/release
```

The package contains two executable Python archives, `launch` and `inspect`, plus pinned binaries and fixture files. Keep the interpreter and the whole package outside the trainer's write access. This rehearsal uses the same local account. Separate identities and host isolation still need live qualification.

The packager uses the existing synthetic shard generator and real prepare command. It removes the source directory and elapsed time from the fixture split. Use the four prepared files as the versioned training snapshot. The qualification path loads its own pinned copy. The [sample project](../scripts/managed/project.hcl) and [experiment](../scripts/managed/experiment.json) are restricted to the fictional Rook project. The digest of `binding.json` identifies this simulated package. An OCI image digest must be established separately for any deployment.

## Protocol

A fresh attempt starts `launch` in an empty directory with the guard-provided absolute `JAWS_GPU_INPUTS` path, `AWS_BATCH_JOB_ID` and `JAWS_GPU_CORRELATION`. The launcher checks the package, configuration, role inventory and staged bytes. The Trainer uses the original operation ID as its campaign. It receives no signing authority. All transfers go through [Worker's guard socket](https://github.com/Jaws-Platform/worker/blob/v0.11.0/docs/gpu-workloads.md).

The fixture saves locally at 4, 8 and 12. Only 8 is exported as a recovery point. Its eight parts include the earlier scoring snapshot, weights, both Adam moments, raw and quantized nets, losses and the Trainer manifest. The CPU reference pauses after computing the first update of superbatch 9. The hash of that actual update must match the v0.4.0 control, including the batch, learning rate, loss and all three state hashes. The update is speculative until the guard acknowledges the transfer. After a loss, a new process reproduces it from the committed state. No duplicate loss or update enters the result.

The qualification restore first runs a missing-momentum control. The independent inspector reproduces all eight checkpoint files from a clean fixture before restoring in a fresh directory and computing the next update itself. This catches a substituted parent digest even when the next update would be unchanged. Worker repeats its request with the first required file absent and requires an explicit rejection. For models, the inspector independently trains the tiny reference, repeats the restore for a second attempt, checks the actual terminal manifest digest and checks the submitted model, settings, validation, split, losses and pinned engine evaluation. The local training record includes the project, plan, image, campaign and attempt. The JAWS download carries its own versioned provenance. The synthetic net remains ineligible for promotion.

The managed integration runner invokes the following additional checks against the same package and its retained attempt directories.

```sh
python3 -B scripts/managed/test_protocol.py "$work/package" "$RECORDS"
```

Use the exact package from the run. The Worker build, interpreter path and executable hashes are part of the package identity. This command does not supply an approval or create a standalone JAWS installation.

## Local record on 14 December 2026

The development rehearsal used macOS ARM64, the CPU reference and the synthetic workload from Trainer v0.4.0 at `257c4a5`. The engine was v0.55.1 at `ca62469d66a7f902cbe128ef40ca81f51e720c8d`, Bullet at `da426a49b2a4b79a55a87031cd51c89bdf1ff030`. The split and shuffle seeds were 1 and the Bullet seed was 198273612. No research generation or label set was selected.

The initial owner policy rejected mismatched entry paths before launch. The next trial completed but the injected loss left an empty local copy of one acknowledgement. The guard retained the checkpoint. Publishing the local copy by atomic rename fixed the evidence race. The race replay and the clean rehearsal matched the original 36-update control. Each simulated loss discarded update 25, and all 12 updates from superbatch 9 matched. The fresh restore started at record 45 of 49. Each completed fixture produced the same 197,440 bytes, SHA-256 `8c7717b1350c4088b1fb44efc361376b3f3ff30ef96e26ff91a5957c46915a62`. The four engine checks gave mean 4.44 cp and maximum 4.86 cp, with zero beyond the existing limit. Removing momentum failed before an update. The inspector also refused a truncated model with recomputed producer hashes.

The first clean integration run used qualification `62283a52-5c71-4485-b1ff-0f54d5a2a50f`, Spot `823f4f6d-15b3-498b-98e1-09a587dd842a` and On-Demand `f0d381a5-a38b-4c99-a13b-fdd55766852f`. Attempt logs, checkpoints and verification receipts stay with the private installation rehearsal. No production image, CUDA update, hardware restore, real market operation or candidate release was tested.

## Review and optimized builds

A subsequent debug race run reported the verifier unavailable after Spot recovery during a concurrent build. Its model was withheld. The original log does not establish the cause. A separate debug runner was edited while still executing and failed in the shell after the ledger checks. Discard that run as acceptance evidence. The final pair uses optimized CPU binaries and records inspector duration under the four-second limit. The missing-guard test requires the transfer to fail with the Trainer still waiting, without a published model.

| Run | Qualification | Spot | On-Demand |
| --- | --- | --- | --- |
| Clean | `bba07f53-2c1a-4980-a871-9c0e21a0fec5` | `8651c24b-dd76-4bb3-84fe-1387602691f5` | `fa791ee2-b0e3-45fd-ab44-ebc3824c2145` |
| Race | `dbe544f2-661f-4ceb-b336-186030d008fd` | `0440a9c3-c2ea-4609-b6d9-f17305399c44` | `4f66633d-0898-432c-bcab-8e79b024f26b` |

All completed nets retained the same digest. The interrupted Spot race log ended with 365 bytes of the next update after 25 complete records. Those bytes were an exact prefix of the control and were never checkpointed. Every completed update and all twelve resumed updates matched. Only the 24 updates committed at superbatch 8 were carried forward.

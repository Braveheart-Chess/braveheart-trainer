# Offline restore check

## Decision before running

Can a separate process start with only a committed checkpoint, the same
prepared inputs and a frozen schedule, and reproduce the rest of a run?
The control runs all twelve superbatches without loading a previous state.
A second run stops at 4 or 8. Transfer that one directory, independently
prepare the same synthetic data and resume in an empty output directory.
Keep one net ID per campaign. Keep every attempt in its own directory.

Use width 128, one output and king bucket, WDL 0.5, split and shuffle seeds
1, a save every four superbatches, three batches of eight records and a
learning rate of 0.001 with a factor of 0.1 every five superbatches.
Use only synthetic positions. The training stream must wrap with a
nonzero offset. The reference uses CPU arithmetic, the pinned Bullet
initial weights, file formats, optimizer I/O, data reader, schedule and
quantizer, and the pinned engine checker. No hardware or market is selected.

Require byte equality for every subsequent batch identity and learning
rate, first update and later weights and Adam moments, all scoring snapshots,
losses, held-out scores and quantized net. Require identical split membership
and prepared bytes. Compare validation results excluding elapsed time.
The engine must check at least one position and pass its existing limits.
A skipped check fails. Remove an optimizer file and require rejection before
an update. Reject any changed schedule, input, history, tensor inventory or
checkpoint identity. A partial save must never qualify.

This is an offline correctness test. It grants no permission to spend, run
a workflow, enroll a project, or use the resulting files as a candidate.

## Reproduce without a GPU

From a clean checkout with the locked Rust dependencies cached, Rust, Bash
and Python 3.10 or newer on a Unix host, run

```sh
python3 -B scripts/check-restore.py --out "$PWD/target/restore-evidence-1"
```

Choose a new output directory each time. Without `--out` the command prints
the newly allocated evidence directory. The [check](../scripts/check-restore.py)
builds both binaries with Cargo locked and offline, in `target/restore-check`.
It supplies its own synthetic shards. It never calls the Train workflow, uses a
cloud identity or reads the self-play stores. Keep the printed directory for
the record of the interrupted attempt, each successful result and each denial.

Start with `evidence.json`. Compare `control/out/updates.jsonl` with
`from-8/out/updates.jsonl` starting at update 25. The interrupted process
in `prefix-8` dies during superbatch 9. Its uncommitted tail is evidence
only. Each completed run has a `result/result.json` digest inventory and
an `engine.log`. [Local verification](../scripts/restore_result.py)
requires seven files, the pinned engine's check and a complete validation
curve. The result records `candidate: false`. The payload digests identify
local bytes. They carry no storage service version IDs or launch authority.

## Trainer interface

Plain `train` keeps its existing training path. The recoverable path is
opt-in. Use a private filesystem with atomic directory rename, hard links
and directory sync. The supervisor supplies immutable prepared inputs
and a fresh, previously absent output directory for each attempt. Its
parent must already exist outside the inputs and the checkpoint being read.
Use this revision of `prepare` for new campaigns. It adds
`train_workers_sha256` to `split.json`, the SHA-256 of the compact JSON
array of distinct training worker keys in first appearance order. Older
prepared files still work for plain training.

- Start with `train`, the original training flags, `--campaign ID`,
  `--attempt 1` and `--out DIR`. A planned stop can use `--stop-after N`
  at a scheduled checkpoint. It cannot shorten the original schedule.
- Retain the entire committed `<net-id>-N` directory. Record the printed
  SHA-256 of `checkpoint.json` independently. Never choose a checkpoint by
  scanning for the largest directory number. Ignore `.pending` and `.import`.
- For a continuation use the same campaign, net, prepared selection, executable
  and effective settings. Increase `--attempt`, choose a new `--out` and
  pass both `--resume DIR` and `--resume-sha256 HEX`. The pin must come
  from a trusted record of the committed save. A digest supplied by the same
  untrusted directory cannot authenticate it.
- For a terminal checkpoint, replace `train` with `finalize` and supply
  the same continuation flags. It verifies the state, exports the net and
  repeats scoring without another update. It refuses nonterminal inputs.

The [save and restore implementation](../trainer/src/checkpoint.rs) pins
the executable, engine and Bullet revisions, shape, schedule, seeds, split
membership and prepared bytes. Only the machine-local source directory
and elapsed preparation time can differ. It records the next batch digest
and offset modulo the training record count, the absolute update count
and next learning rate. The checkpoint includes the weights, both Adam
moments, raw and quantized files, previous raw snapshots and a single
ordered loss history. Earlier snapshots share storage within the private
attempt. Treat committed files as immutable and keep them indefinitely.

A restore checks the inventory before copying it into private staging.
It verifies the labeled tensors, then checks the committed next batch
through Bullet's reader at the absolute offset. Only after Bullet loads
and re-exports matching state does the imported directory become visible.
With the current constant WDL and StepLR schedules,
the absolute superbatch determines both rates. No random draws follow
initialization. A stochastic loader or a different scheduler would need
its own state and another restore test.

## Offline boundary

Bullet's no-backend build supports weight and optimizer I/O. Its GPU
kernels cannot run on the CPU. The `restore-test` feature and explicit
`--backend cpu-reference` select the [small CPU implementation](../trainer/src/reference.rs)
for the 128-wide, single-bucket fixture. It uses Bullet's initial state,
Chess768 feature mapping, sequential reader, schedule, optimizer file
reader and writer, raw export and quantizer. CPU code computes the gradient
and AdamW update. The comparison tests continuity within this build.
It establishes no equivalence across devices, backends or executable versions.

The existing GPU workflow and cloud upload script are unchanged. Before
using an actual trainer image, separately qualify the immutable source
inventory, approved image, project permissions, durable versioned storage,
fresh-host restoration and first GPU update. The local receipt cannot
satisfy that qualification.

## Local record on 13 December 2026

The synthetic fixture is `fixture-restore` in campaign `synthetic-12`.
The implementation and test are based on Trainer `70b5c5d`, with executable
source at `cf7223b`, engine v0.55.1 (`ca62469`), Bullet
`da426a49b2a4b79a55a87031cd51c89bdf1ff030`, initialization seed
198273612 and bulletformat 1.8.0. The local host was macOS ARM64 with
Rust 1.100.0. There are no generations, label sets, GPU market or workflow
run IDs. No model is proposed for engine adoption.

| Local attempt | Observation |
| --- | --- |
| Initial control | A full run and restore from 8 produced the same net. The engine checked the control. |
| First full suite | Control, planned stop at 4, interruption in 9 and terminal finalization passed. All 30 original denials passed. |
| Expanded suite | Positive comparisons passed. One negative test re-encoded a Unicode character and reached the manifest rejection before the intended quantization check. The test failed and the altered copy was retained. |
| Corrected suite | The mutator preserved all unrelated bytes. The Bullet round-trip rejected the altered quantized weights. All 43 denials passed. |
| Final run | Both continuations and finalization matched the control. One partial update was discarded after 8. The next 12 updates matched, as did all 24 after 4. All 43 denials passed. |

All completed copies produced the 197,440-byte synthetic net with SHA-256
`8c7717b1350c4088b1fb44efc361376b3f3ff30ef96e26ff91a5957c46915a62`.
The final run checked four sampled positions. The engine reported mean
absolute difference 4.44 cp and maximum 4.86 cp. These are local compatibility
checks on synthetic inputs and say nothing about playing strength.

## Review checks

Retain the original equality criteria. Require the same net and all previous
denials after tightening the checkpoint and result checks. Reject nested
attempts even through symlinks, missing lineage, changed training worker
membership, an invalid Bullet round-trip, incomplete terminal state, changed
executables, missing log evidence and incorrect validation counts. A rejected
import must never expose a named checkpoint.

| Local attempt on 13 December 2026 | Observation |
| --- | --- |
| Review of `b63cc81` | On disposable copies, terminal finalization accepted output inside its source. The local result check also accepted a truncated momentum file. Both copies are retained as failed controls. |
| Review run at `de9bd08` | Both regressions were rejected. All 56 denials passed. Restores after 4 and 8 matched the remaining 24 and 12 updates, including the first. Finalization ran zero updates. |
| Fresh clone at `de9bd08` | Repeated the full suite with the same results. In each run the child was killed after update 25, with 24 updates committed. |

Both runs used the original command and fixture above. The net digest,
size, four engine checks and error measurements matched the original run.
Each result now requires the original build digests, complete terminal
checkpoint inventory, terminal log entry and expected validation counts.
The proof still applies only to the local CPU fixture.

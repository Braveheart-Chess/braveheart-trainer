#!/usr/bin/env python3
"""Exercise the trainer and the pinned engine in fresh processes. No provider."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from restore_result import read, require, seal, sha, verify, write

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "target/restore-check/debug/braveheart-trainer"
ENGINE = ROOT / "target/restore-check/debug/nnue-eval"
NET = "fixture-restore"
OPTIONS = dict(
    campaign="synthetic-12",
    net_id=NET,
    wdl="0.5",
    superbatches=12,
    batches_per_superbatch=3,
    batch_size=8,
    threads=1,
    val_positions=40,
    checkpoint_every=4,
    backend="cpu-reference",
)
PARTS = ("optimiser_state/weights.bin", "optimiser_state/momentum.bin", "optimiser_state/velocity.bin")
TRAIN = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
]
HELD = [
    "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",
]


def run(command, log, failure=None):
    with log.open("xb") as f:
        p = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, cwd=log.parent, timeout=120)
    text = log.read_text()
    if failure:
        require(
            p.returncode == 2 and failure in text and "panicked" not in text,
            f"{log.name} expected {failure!r}, got {p.returncode}: {text[-500:]}",
        )
    else:
        require(p.returncode == 0, f"{log.name}: {text[-900:]}")
    return text


def prepare(work, threads):
    # Seed 1 puts worker 1 entirely in train and worker 2 entirely in validation.
    # Both first resumed batches cross the end of the 49-record train file.
    for worker, fens, count in [(1, TRAIN, 49), (2, HELD, 8192)]:
        base = work / "input/task=restore"
        for sub in ["manifests", "positions"]:
            (base / sub).mkdir(parents=True, exist_ok=True)
        rows = [
            f"{fens[i % len(fens)]} | {i % 151 - 75} | {['0.0', '0.5', '1.0'][i % 3]}\n"
            for i in range(count)
        ]
        (base / f"positions/{worker}.txt.gz").write_bytes(gzip.compress("".join(rows).encode(), mtime=0))
        write(
            base / f"manifests/{worker}.json",
            dict(positions=count, worker=worker, provenance=dict(run="offline", task="restore")),
        )
    data = work / "prepared"
    run(
        [
            TRAINER,
            "prepare",
            "--shards",
            work / "input",
            "--out",
            data,
            "--val-fraction",
            "0.25",
            "--buckets",
            "4",
            "--threads",
            str(threads),
            "--split-seed",
            "1",
            "--shuffle-seed",
            "1",
        ],
        work / "prepare.log",
    )
    split = read(data / "split.json")
    require(
        split["val_workers"] == ["offline/restore/2"]
        and split["train_workers_sha256"] == hashlib.sha256(b'["offline/restore/1"]').hexdigest()
        and split["records"] == {"train": 49, "val": 8192},
        "unexpected worker split",
    )
    checks = (data / "check.fens").read_text().splitlines()
    require(checks and set(checks) <= set(HELD), "held-out sample empty or leaked")
    return data


def train(
    work,
    data,
    *,
    source=None,
    digest=None,
    attempt=1,
    action="train",
    failure=None,
    interrupt=False,
    **kwargs,
):
    work.mkdir(parents=True, exist_ok=True)
    out = work / "out"
    opts = dict(OPTIONS, data=data, out=out, attempt=attempt)
    if source:
        opts.update(resume=source, resume_sha256=digest)
    opts.update(kwargs)
    target = opts["out"]
    existed = target.exists()
    cmd = [TRAINER, action]
    for k, v in opts.items():
        if v is not None:
            cmd.extend(["--" + k.replace("_", "-"), str(v)])
    write(work / "command.json", list(map(str, cmd)))
    if interrupt:
        kill_during_nine(cmd, work)
    else:
        run(cmd, work / "train.log", failure)
    if failure and not existed:
        require(
            not (target / "updates.jsonl").exists()
            and not (target / "net.nnue").exists()
            and all(p.parent.name == ".import" for p in target.glob("*/checkpoint.json")),
            "a refused input exposed a checkpoint, update or model",
        )
    return out


def checkpoint(out, n):
    return out / f"{NET}-{n}"


def kill_during_nine(cmd, work):
    """Kill only this child once a real partial ninth superbatch is visible."""
    trace = work / "out/updates.jsonl"
    with (
        (work / "train.log").open("xb") as log,
        subprocess.Popen(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT) as child,
    ):
        deadline = time.monotonic() + 120
        try:
            while child.poll() is None and time.monotonic() < deadline:
                if trace.exists() and trace.read_bytes().count(b"\n") >= 25:
                    child.kill()
                    break
                time.sleep(0.002)
        finally:
            if child.poll() is None:
                child.kill()
            code = child.wait()
    require(
        code == -signal.SIGKILL and 25 <= trace.read_bytes().count(b"\n") < 27,
        "the interruption missed the partial ninth superbatch",
    )
    require(not checkpoint(work / "out", 12).exists(), "interrupted run committed a future checkpoint")


def updates(out):
    # A killed writer may have a trailing fragment, which is never committed.
    return [
        json.loads(line)
        for line in (out / "updates.jsonl").read_bytes().splitlines(keepends=True)
        if line.endswith(b"\n")
    ]


def rate_bits(sb):
    def f32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    gamma = f32(0.1)
    factor = (1.0, gamma, f32(gamma * gamma))[(sb - 1) // 5]
    return struct.unpack("<I", struct.pack("<f", f32(0.001) * factor))[0]


def check_updates(out, data):
    events = updates(out)
    raw = (data / "train.data").read_bytes()
    require(len(events) == 36 and len(raw) == 49 * 32, "incorrect fixture size")
    for i, item in enumerate(events):
        sb = 1 + i // 3
        position = (8 * i) % 49
        batch = (raw * 2)[32 * position : 32 * (position + 8)]
        require(
            (item["superbatch"], item["batch"]) == (sb, i % 3)
            and item["batch_sha256"] == hashlib.sha256(batch).hexdigest()
            and item["learning_rate_bits"] == rate_bits(sb),
            f"wrong update {i}",
        )
        if i:
            require(
                all(a != b for a, b in zip(item["state_sha256"], events[i - 1]["state_sha256"])),
                f"no change in weights or moments at update {i}",
            )
    for n in (4, 8, 12):
        cp = checkpoint(out, n)
        doc = read(cp / "checkpoint.json")
        require(
            doc["updates"] == n * 3
            and doc["positions_consumed"] == n * 24
            and events[3 * n - 1]["state_sha256"] == [sha(cp / part) for part in PARTS],
            f"optimizer mismatch at {n}",
        )
        if n != 12:
            first = events[3 * n]
            require(
                doc["next"]
                == dict(
                    superbatch=n + 1,
                    batch=0,
                    record=n * 24 % 49,
                    learning_rate_bits=rate_bits(n + 1),
                    batch_sha256=first["batch_sha256"],
                ),
                "wrong next batch",
            )
    return events


def copy_checkpoint(out, n, work):
    cp = checkpoint(out, n)
    digest = sha(cp / "checkpoint.json")
    require(
        f"checkpoint committed superbatch={n} sha256={digest}" in (out.parent / "train.log").read_text(),
        "saved digest does not match the commitment",
    )
    # Transfer exactly one directory. No optimizer, log or raw snapshot from
    # any other path in the original process is available at this destination.
    source = work / "transfer"
    shutil.copytree(cp, source)
    return source, digest


def completed(out, data, builds):
    terminal = checkpoint(out, 12)
    pin = sha(terminal / "checkpoint.json")
    result, record = seal(out, terminal, data, ENGINE, pin, builds)
    print(f"{out.parent.name}  net {record['net_sha256']}  {record['check']}", flush=True)
    return dict(net=record["net_sha256"], checkpoint=pin, result=result, check=record["check"])


def compare(control, other):
    for name in ["net.nnue", "eval_check.json", "val_losses.txt"]:
        require(sha(other / name) == sha(control / name), f"mismatched {name}")
    left, right = [read(d / "validation.json") for d in (control, other)]
    left.pop("seconds")
    right.pop("seconds")
    require(left == right, "validation drift")
    for name in [*PARTS, "history/4.bin", "history/8.bin", "raw.bin", "quantised.bin", "log.txt"]:
        require(sha(checkpoint(control, 12) / name) == sha(checkpoint(other, 12) / name), name)
    history = (checkpoint(other, 12) / "log.txt").read_text().splitlines()
    require(
        [s.rsplit(",", 1)[0] for s in history]
        == [f"{sb},{batch}" for sb in range(1, 13) for batch in (0, 2)],
        "loss gaps or duplicates",
    )


def exercise(root):
    builds = dict(trainer=sha(TRAINER), engine=sha(ENGINE))
    control = root / "control"
    data = prepare(control, 1)
    reference = train(control, data)
    expected = check_updates(reference, data)
    results = {"control": completed(reference, data, builds)}
    for n in (4, 8):
        prefix = train(
            root / f"prefix-{n}", data, **({"stop_after": 4} if n == 4 else {"interrupt": True})
        )
        require(not (prefix / "net.nnue").exists(), "stopped attempt exposed a model")
        require(updates(prefix) == expected[: len(updates(prefix))], "interrupted prefix drift")
        fresh = root / f"from-{n}"
        source, pin = copy_checkpoint(prefix, n, fresh)
        require(pin == sha(checkpoint(reference, n) / "checkpoint.json"), "independent checkpoint drift")
        recovered = prepare(fresh, 2)
        for name in ("train.data", "val.data", "check.fens"):
            require(sha(recovered / name) == sha(data / name), f"unstable preparation of {name}")
        resumed = train(fresh, recovered, source=source, digest=pin, attempt=2)
        require(
            f"verified load superbatch={n} sha256={pin}" in (fresh / "train.log").read_text(),
            "missing load verification",
        )
        require(updates(resumed) == expected[3 * n :], "mismatched updates after restore")
        require(sha(source / "checkpoint.json") == pin, "source overwritten")
        for name, info in read(source / "checkpoint.json")["files"].items():
            require(sha(source / name) == info["sha256"], "checkpoint part overwritten")
        # The continuation must cite its exact predecessor across every save.
        prior = pin
        for sb in range(n + 4, 13, 4):
            manifest = checkpoint(resumed, sb) / "checkpoint.json"
            require(read(manifest)["parent_sha256"] == prior, "missing checkpoint lineage")
            prior = sha(manifest)
        compare(reference, resumed)
        results[f"from-{n}"] = dict(
            completed(resumed, recovered, builds),
            restored=pin,
            prefix_updates=len(updates(prefix)),
            discarded_updates=len(updates(prefix)) - n * 3,
            first_update=updates(resumed)[0],
            matched_updates=len(updates(resumed)),
        )
        print(
            f"PASS restore {n} -> {n + 1}, first record {24 * n % 49} of 49, {36 - 3 * n} matching updates"
        )
    finish = root / "finalize"
    source, pin = copy_checkpoint(resumed, 12, finish)
    finalized = train(finish, data, source=source, digest=pin, action="finalize", attempt=3)
    require(not updates(finalized), "finalization ran training")
    compare(reference, finalized)
    results["finalize"] = completed(finalized, data, builds)
    print("PASS terminal restore with zero further updates")
    cases = negatives(root, reference, data, results["control"]["result"], builds)
    require(builds == dict(trainer=sha(TRAINER), engine=sha(ENGINE)), "binaries changed during test")
    write(
        root / "evidence.json",
        dict(
            results=results,
            negatives=cases,
            control_updates=len(expected),
            **builds,
            fixture="synthetic",
            hardware="CPU",
            gpu_qualified=False,
        ),
    )
    print(f"PASS {len(cases)} negative controls. No GPU qualification issued.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for retained test artifacts")
    args = parser.parse_args()
    if args.out:
        folder = args.out.resolve()
        folder.mkdir(parents=True)
    else:
        folder = Path(tempfile.mkdtemp(prefix="braveheart-restore-"))
    print("Retained evidence", folder, flush=True)
    # Neither build may read cloud credentials, select a GPU backend or fetch.
    keep = {"PATH", "HOME", "TMPDIR", "CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "LANG", "LC_ALL"}
    for key in list(os.environ):
        if key not in keep:
            del os.environ[key]
    os.environ.update(CARGO_NET_OFFLINE="true", GIT_TERMINAL_PROMPT="0")
    for manifest, options, target in [
        ("trainer/Cargo.toml", ["--features", "restore-test"], TRAINER),
        ("Cargo.toml", ["--bin", "nnue-eval"], ENGINE),
    ]:
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--offline",
                "--manifest-path",
                manifest,
                "--target-dir",
                target.parents[1],
                *options,
            ],
            check=True,
            cwd=ROOT,
        )
    exercise(folder)


def encoded(manifest):
    # Preserve the exact UTF-8 representation covered by the original digest.
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False)


def negatives(root, reference, data, result_pin, builds):
    bad = root / "denied"
    cases = []
    src = checkpoint(reference, 8)
    pin = sha(src / "checkpoint.json")
    manifest = src / "checkpoint.json"
    require(encoded(read(manifest)) == manifest.read_text(), "mutation would change unrelated bytes")

    def reject(case, why, *, source=src, digest=pin, prepared=data, attempt=2, **args):
        train(bad / case, prepared, source=source, digest=digest, attempt=attempt, failure=why, **args)
        cases.append(case)

    for name in (*PARTS, "history/4.bin", "log.txt", "raw.bin"):
        case = "missing-" + Path(name).stem
        dest = bad / case / "partial"
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns(Path(name).name))
        reject(case, "missing or unsafe checkpoint part", source=dest)
    empty = bad / "no-manifest" / "partial"
    shutil.copytree(src, empty, ignore=shutil.ignore_patterns("checkpoint.json"))
    reject("no-manifest", "committed checkpoint", source=empty)
    extra = bad / "extra" / "transfer"
    shutil.copytree(src, extra)
    (extra / "optimiser_state/spare.bin").write_bytes(b"extra")
    reject("extra", "unexpected checkpoint part", source=extra)
    link = bad / "symlink" / "transfer"
    shutil.copytree(src, link, ignore=shutil.ignore_patterns("velocity.bin"))
    (link / PARTS[2]).symlink_to(src / PARTS[2])
    reject("symlink", "missing or unsafe checkpoint part", source=link)
    reject("wrong-pin", "digest mismatch", digest="0" * 64)
    reject("wrong-width", "explicit 128x1x1", hidden=256)
    reject("bad-id", "safe net ID", net_id="../other")
    reject("zero-decay-step", "invalid schedule", lr_step=0)
    reject("unknown-resume", "unknown or duplicate", restore=src)
    reject("no-restart-as-new", "requires --resume", source=None)
    # A second call cannot use the source attempt as a writable target.
    before = sha(checkpoint(reference, 12) / "checkpoint.json")
    reject("occupied", "File exists", out=reference)
    require(sha(checkpoint(reference, 12) / "checkpoint.json") == before, "overwrote previous record")
    alias = bad / "source-alias"
    alias.symlink_to(src / "optimiser_state", target_is_directory=True)
    for name, parent in [("nested", src), ("aliased", alias), ("input", data)]:
        reject(name, "read-only input", out=parent / "new")
        require(not (parent / "new").exists(), "nested attempt modified its input")
    dest = bad / "missing-parent" / "changed"
    shutil.copytree(src, dest)
    manifest = dest / "checkpoint.json"
    doc = read(manifest)
    doc["parent_sha256"] = None
    manifest.write_text(encoded(doc))
    reject("missing-parent", "invalid checkpoint lineage", source=dest, digest=sha(manifest))
    for case in ("aliased-split", "train-membership"):
        changed = bad / case / "prepared"
        shutil.copytree(data, changed, ignore=shutil.ignore_patterns("split.json"))
        if case == "aliased-split":
            (changed / "split.json").symlink_to(data / "split.json")
            reject(case, "regular prepared file", prepared=changed)
        else:
            split = read(data / "split.json")
            split["train_workers_sha256"] = "0" * 64
            write(changed / "split.json", split)
            reject(case, "does not match", prepared=changed)
    for key in ("learning_rate_bits", "record", "batch_sha256"):
        dest = bad / ("cursor-" + key) / "changed"
        shutil.copytree(src, dest)
        manifest = dest / "checkpoint.json"
        doc = read(manifest)
        doc["next"][key] = 0
        manifest.write_text(encoded(doc))
        reject("cursor-" + key, "does not match", source=dest, digest=sha(manifest))
    reject("no-pin", "requires --resume", digest=None)
    reject("replayed-attempt", "invalid attempt", attempt=1)
    reject("not-at-end", "invalid attempt", action="finalize")
    terminal = checkpoint(reference, 12)
    reject(
        "resume-after-finish",
        "invalid attempt",
        source=terminal,
        digest=sha(terminal / "checkpoint.json"),
    )
    reject("partial-stop", "scheduled checkpoint", stop_after=9)
    for field, changed in [
        ("superbatches", 13),
        ("lr_step", 2),
        ("wdl", "0.6"),
        ("campaign", "other"),
        ("net_id", "other"),
        ("batch_size", 7),
    ]:
        reject("changed-" + field, "does not match", **{field: changed})

    for name in ("train.data", "val.data", "check.fens", "split.json"):
        case = "edited-" + name
        changed = bad / case / "prepared"
        shutil.copytree(data, changed)
        path = changed / name
        if name == "split.json":
            split = read(path)
            split["shuffle_seed"] += 1
            path.write_text(json.dumps(split))
        else:
            buf = bytearray(path.read_bytes())
            buf[0] ^= 1
            path.write_bytes(buf)
        reject(case, "prepared" if name.endswith(".data") else "does not match", prepared=changed)

    # Rehash some malformed copies to reach structural checks past the digest guard.
    for case, name, why in [
        ("truncated", PARTS[0], "corrupt checkpoint part"),
        ("wrong-id", PARTS[1], "wrong tensor"),
        ("bad-moment", PARTS[2], "invalid l0b tensor"),
        ("incomplete-tensors", PARTS[2], "incomplete tensor inventory"),
        ("repeated-loss", "log.txt", "loss history"),
        ("stale-scoring", "raw.bin", "scoring weights differ"),
        ("invalid-quantization", "quantised.bin", "Bullet failed to round-trip"),
    ]:
        dest = bad / case / "changed"
        shutil.copytree(src, dest)
        path = dest / name
        buf = bytearray(path.read_bytes())
        if case in ("truncated", "incomplete-tensors"):
            buf = buf[:-4]
        elif case == "bad-moment":
            buf[12:16] = struct.pack("<f", -1.0)
        elif case == "repeated-loss":
            buf += buf.splitlines(keepends=True)[-1]
        else:
            buf[0] ^= 1
        path.write_bytes(buf)
        altered = dest / "checkpoint.json"
        if case != "truncated":
            doc = read(altered)
            doc["files"][name] = dict(bytes=len(buf), sha256=sha(path))
            altered.write_text(encoded(doc))
        reject(case, why, source=dest, digest=sha(altered))

    corrupt = bad / "result"
    shutil.copytree(reference.parent / "result", corrupt)
    path = corrupt / "net.nnue"
    path.write_bytes(path.read_bytes()[:-1])
    try:
        verify(corrupt, result_pin)
    except ValueError as exc:
        require("result mismatch for net.nnue" in str(exc), str(exc))
        cases.append("corrupt-net")
    else:
        raise ValueError("corrupt net passed retrieval")

    for case, why in [
        ("failed-engine", "engine check failed"),
        ("changed-engine", "wrong engine build"),
        ("changed-trainer", "wrong trainer build"),
        ("terminal-momentum", "changed optimiser_state/momentum.bin"),
        ("terminal-history", "changed history/4.bin"),
        ("terminal-extra", "wrong terminal inventory"),
        ("empty-log", "missing terminal commitment"),
        ("invalid-validation", "incomplete validation history"),
    ]:
        denied = bad / case
        copy = denied / "out"
        cp = checkpoint(copy, 12)
        shutil.copytree(terminal, cp)
        for name in ("net.nnue", "eval_check.json", "validation.json", "val_losses.txt"):
            shutil.copyfile(reference / name, copy / name)
        shutil.copyfile(reference.parent / "train.log", denied / "train.log")
        pins = builds.copy()
        if case == "failed-engine":
            checks = read(copy / "eval_check.json")
            checks[0]["trainer_cp"] += 10000
            (copy / "eval_check.json").write_text(json.dumps(checks))
        elif case.startswith("changed-"):
            pins[case.removeprefix("changed-")] = "0" * 64
        elif case == "terminal-momentum":
            (cp / PARTS[1]).write_bytes(b"truncated")
        elif case == "terminal-history":
            (cp / "history/4.bin").write_bytes(b"changed")
        elif case == "terminal-extra":
            (cp / "other").touch()
        elif case == "empty-log":
            (denied / "train.log").write_text("")
        else:
            validation = read(copy / "validation.json")
            validation["val_positions"] = 0
            (copy / "validation.json").write_text(json.dumps(validation))
        try:
            seal(copy, cp, data, ENGINE, sha(terminal / "checkpoint.json"), pins)
        except ValueError as exc:
            require(why in str(exc) and not (denied / "result/result.json").exists(), str(exc))
            (denied / "rejection.log").write_text(str(exc) + "\n")
            cases.append(case)
        else:
            raise ValueError(f"{case} passed result verification")
    return cases


if __name__ == "__main__":
    main()

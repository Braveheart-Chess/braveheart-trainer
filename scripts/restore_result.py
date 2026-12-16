"""Seal a local, synthetic restore result. No remote store or authority."""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "net.nnue",
    "training.json",
    "eval_check.json",
    "val_losses.txt",
    "split.json",
    "losses.txt",
    "train.log",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    require(path.is_file() and not path.is_symlink(), f"missing regular file {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def pin():
    pins = [
        subprocess.check_output(["bash", ROOT / "ci/engine-pin.sh", ROOT / lock], text=True).split()
        for lock in ("Cargo.lock", "trainer/Cargo.lock")
    ]
    require(pins[0] == pins[1], "trainer and engine pins differ")
    return pins[0]


def verify(folder, expected, *, runtime=None):
    require(folder.is_dir() and not folder.is_symlink(), "unsafe result directory")
    require(sha(folder / "result.json") == expected, "result digest changed")
    result = read(folder / "result.json")
    require(
        result["schema"] == ("braveheart-managed-result/1" if runtime else "braveheart-offline-result/1")
        and result["candidate"] is False
        and set(result["files"]) == NAMES
        and {p.name for p in folder.iterdir()} == NAMES | {"result.json"},
        "wrong result inventory",
    )
    for name, item in result["files"].items():
        path = folder / name
        require(
            sha(path) == item["sha256"] and path.stat().st_size == item["bytes"],
            f"result mismatch for {name}",
        )
    record = read(folder / "training.json")
    require(
        record["schema"] == ("braveheart-managed-training/1" if runtime else "braveheart-offline-training/1")
        and record["check_passed"] is True
        and record["engine_pin"] == (runtime["engine"] if runtime else pin())
        and record["engine_pin"][1] == record["binding"]["engine_rev"]
        and record["net_id"] == record["binding"]["net_id"]
        and record["net_sha256"] == sha(folder / "net.nnue"),
        "unverified engine check",
    )
    return record


def seal(out, terminal, data, engine, expected, builds, *, managed=None, runtime=None):
    """Verify the closed seven-file inventory before committing result.json."""
    require(sha(terminal / "checkpoint.json") == expected, "wrong terminal checkpoint")
    checkpoint = read(terminal / "checkpoint.json")
    binding = checkpoint["binding"]
    end = binding["superbatches"]
    require(
        checkpoint["schema"] == "braveheart-checkpoint/1"
        and checkpoint["next"] is None
        and checkpoint["completed_superbatch"] == end
        and binding["backend"] == (runtime["backend"] if runtime else "cpu-reference"),
        "expected terminal checkpoint",
    )
    require(binding["trainer_sha256"] == builds["trainer"], "wrong trainer build")
    require(sha(engine) == builds["engine"], "wrong engine build")
    expected_steps = list(range(binding["checkpoint_every"], end, binding["checkpoint_every"])) + [end]
    parts = {
        "log.txt", "quantised.bin", "raw.bin",
        "optimiser_state/weights.bin", "optimiser_state/momentum.bin", "optimiser_state/velocity.bin",
        *(f"history/{n}.bin" for n in expected_steps[:-1]),
    }
    inventory = parts | {"checkpoint.json"} | {str(Path(p).parent) for p in parts if "/" in p}
    paths = list(terminal.rglob("*"))
    require(
        not terminal.is_symlink() and not any(p.is_symlink() for p in paths)
        and {str(p.relative_to(terminal)) for p in paths} == inventory
        and set(checkpoint["files"]) == parts,
        "wrong terminal inventory",
    )
    for name in sorted(parts):
        path = terminal / name
        require(
            dict(sha256=sha(path), bytes=path.stat().st_size) == checkpoint["files"][name],
            f"changed {name}",
        )
    log = (out.parent / "train.log").read_text().splitlines()
    require(
        any(f"{action} superbatch={end} sha256={expected}" in log
            for action in ("checkpoint committed", "verified load")),
        "missing terminal commitment",
    )
    require(sha(out / "net.nnue") == sha(terminal / "quantised.bin"), "net differs from checkpoint")
    sample = (data / "check.fens").read_text().splitlines()
    checks = read(out / "eval_check.json")
    require(
        sample
        and sha(data / "check.fens") == binding["prepared"]["check_fens_sha256"]
        and [row["fen"] for row in checks] == sample
        and all(math.isfinite(row["trainer_cp"]) for row in checks),
        "incomplete engine check inputs",
    )
    split = read(data / "split.json")
    for name in ("seconds", "source"):
        split.pop(name, None)
    require(split == binding["prepared"]["split"], "changed split")
    for name in ("train.data", "val.data"):
        require(sha(data / name) == split["sha256"][name], "changed prepared data")
    validation = read(out / "validation.json")
    with (out / "val_losses.txt").open() as f:
        scores = list(csv.DictReader(f))
    held_out = min(binding["val_positions"], split["records"]["val"])
    require(
        validation["val_positions"] == held_out
        and validation["train_sample_positions"] == min(held_out, split["records"]["train"])
        and validation["checkpoint_every"] == binding["checkpoint_every"]
        and 0 <= validation["scorer_max_diff_cp"] <= 0.5
        and [p["superbatch"] for p in validation["points"]] == expected_steps
        and validation["best_superbatch"] == min(validation["points"], key=lambda p: p["val_loss"])["superbatch"]
        and [int(p["superbatch"]) for p in scores] == expected_steps
        and all(
            math.isfinite(p[k]) and float(row[k]) == p[k]
            for p, row in zip(validation["points"], scores)
            for k in ("val_loss", "train_loss_sample")
        ),
        "incomplete validation history",
    )

    # Use the actual pinned checker for every completed fixture, including
    # finalization-only recovery. Never promote a skipped or failed check.
    version = runtime["engine"] if runtime else pin()
    require(version[1] == binding["engine_rev"], "changed engine revision")
    folder = out.parent / "result"
    folder.mkdir()
    for name in ("net.nnue", "eval_check.json", "val_losses.txt"):
        shutil.copyfile(out / name, folder / name)
    shutil.copyfile(terminal / "log.txt", folder / "losses.txt")
    shutil.copyfile(out.parent / "train.log", folder / "train.log")
    shutil.copyfile(data / "split.json", folder / "split.json")
    check = subprocess.run(
        [engine, "--net", folder / "net.nnue", "--check", folder / "eval_check.json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    message = check.stdout + check.stderr
    with (out.parent / "engine.log").open("x") as f:
        f.write(message)
    require(
        check.returncode == 0 and f"nnue-eval: {len(sample)} positions;" in message,
        f"engine check failed: {message.strip()}",
    )
    write(
        folder / "training.json",
        dict(
            schema="braveheart-managed-training/1" if runtime else "braveheart-offline-training/1",
            **({"managed": managed} if managed is not None else {}),
            net_id=binding["net_id"],
            net_sha256=sha(folder / "net.nnue"),
            binding=binding,
            engine_pin=version,
            engine_sha256=builds["engine"],
            check_passed=True,
            check=message.strip(),
            validation=validation,
            checkpoint_sha256=expected,
        ),
    )
    files = {
        name: dict(sha256=sha(folder / name), bytes=(folder / name).stat().st_size)
        for name in sorted(NAMES)
    }
    # Content digests are local version identities. A provider version ID
    # requires a real storage adapter and cannot be inferred from these files.
    write(folder / ".pending", dict(schema="braveheart-managed-result/1" if runtime else "braveheart-offline-result/1", candidate=False, files=files))
    for path in folder.iterdir():
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    os.rename(folder / ".pending", folder / "result.json")
    directory = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    digest = sha(folder / "result.json")
    return digest, verify(folder, digest, runtime=runtime)

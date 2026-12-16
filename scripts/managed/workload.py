"""Fixed Braveheart CPU fixture for the JAWS staged file and transfer protocol."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from restore_result import read, require, seal, sha, write

DATA = {"train": "train.data", "validation": "val.data", "positions": "check.fens", "split": "split.json"}
STATE = {
    "momentum": "optimiser_state/momentum.bin",
    "weights": "optimiser_state/weights.bin",
    "velocity": "optimiser_state/velocity.bin",
    "history": "history/4.bin",
    "raw": "raw.bin",
    "quantised": "quantised.bin",
    "loss": "log.txt",
    "checkpoint-index": "checkpoint.json",
}
RESULT = {
    "net": "net.nnue", "positions": "eval_check.json", "training": "training.json",
    "split": "split.json", "loss": "losses.txt", "validation": "val_losses.txt",
    "log": "train.log", "record": "result.json",
}
CONFIG = dict(hidden=128, wdl=0.5, superbatches=12, checkpoint_every=4, split_seed=1, shuffle_seed=1)
NET = "fixture-restore"
FORMAT = "braveheart-cpu-restore-1"
MODEL = "braveheart-cpu-nnue-1"


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def checked_files(root, entries, roles, prefix, dest):
    """Import exactly the files staged by the guard, under our own fixed names."""
    require(isinstance(entries, list) and len(entries) == len(roles), "wrong part count")
    dest.mkdir()
    seen = set()
    for index, entry in enumerate(entries):
        role = entry["Role"]
        require(role in roles and role not in seen, "unexpected role")
        seen.add(role)
        name = f"{prefix}-{index:06d}"
        require(entry["Name"] == name, "unsafe part name")
        src = root / name
        require("sha256:" + sha(src) == entry["SHA256"] and src.stat().st_size == entry["Bytes"],
                "part mismatch")
        dst = dest / roles[role]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        require("sha256:" + sha(dst) == entry["SHA256"], "staged part changed")


def reference(out, offset):
    update = (out / "updates.jsonl").read_bytes().splitlines()[offset]
    row = json.loads(update)
    require((row["superbatch"], row["batch"]) == (9, 0), "wrong restore cursor")
    # Digest of update 25 in the pre-integration v0.4.0 synthetic control.
    value = digest(update)
    require(value == "sha256:815838b57e54880d8eae709ab49fa617754bacbd55dd7171f86f54891d37b06e",
            "restored update diverged from the fixture")
    return value


class Package:
    def __init__(self, root, pins):
        self.root = root
        self.pins = pins
        self.trainer = root / "braveheart-trainer"
        self.engine = root / "nnue-eval"
        self.data = root / "fixture"
        for name, expected in pins.items():
            require(sha(root / name) == expected, "package mismatch " + name)
        self.builds = dict(trainer=pins["braveheart-trainer"], engine=pins["nnue-eval"])

    def command(self, data, out, campaign, source=None):
        require(re.fullmatch("[A-Za-z0-9._-]{1,128}", campaign), "unsafe campaign")
        options = dict(campaign=campaign, net_id=NET, data=data, out=out, wdl=CONFIG["wdl"],
                       superbatches=CONFIG["superbatches"], batches_per_superbatch=3, batch_size=8,
                       threads=1, val_positions=40, checkpoint_every=CONFIG["checkpoint_every"],
                       backend="cpu-reference", attempt=1 if source is None else 2)
        if source is not None:
            options.update(resume=source, resume_sha256=sha(source / "checkpoint.json"))
        cmd = [self.trainer, "train"]
        for name, value in options.items():
            cmd.extend(["--" + name.replace("_", "-"), str(value)])
        return cmd

    def negative(self, source, campaign):
        damaged = Path("negative").resolve()
        shutil.copytree(source, damaged, ignore=shutil.ignore_patterns("momentum.bin"))
        target = Path("negative-out").resolve()
        test = subprocess.run(self.command(self.data, target, campaign, damaged),
                              capture_output=True, timeout=10)
        Path("negative.log").write_bytes(test.stdout + test.stderr)
        require(test.returncode == 2 and b"missing or unsafe checkpoint part optimiser_state/momentum.bin" in test.stderr
                and not (target / "updates.jsonl").exists(), "missing momentum not explicitly refused")

    def transfer(self, src, roles, **update):
        paths = [src / filename for filename in roles.values()]
        update["Parts"] = [dict(Role=k, SHA256="sha256:" + sha(p), Bytes=p.stat().st_size)
                           for k, p in zip(roles, paths)]
        reply = subprocess.run([self.root / "jaws-worker", "gpu-transfer", *paths], check=True,
                               input=json.dumps(update).encode(), stdout=subprocess.PIPE, timeout=125)
        ack = json.loads(reply.stdout)
        require(ack["Job"] == os.environ["AWS_BATCH_JOB_ID"]
                and ack["Correlation"] == os.environ["JAWS_GPU_CORRELATION"], "foreign acknowledgement")
        pending = Path(".pending-" + update["Kind"])
        write(pending, ack)
        pending.rename(Path(update["Kind"] + ".json"))

    def launch(self):
        path = Path(os.environ["JAWS_GPU_INPUTS"])
        require(path.is_absolute(), "expected absolute guard path")
        deadline = time.monotonic() + 25
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        require(path.is_file() and not path.is_symlink(), "missing or unsafe guard input")
        x = read(path)
        require(x["Image"] == "sha256:" + sha(self.root / "binding.json"), "wrong package")
        require(x["Project"] == "rook" and re.fullmatch(r"sha256:[0-9a-f]{64}", x["Plan"]),
                "wrong managed identity")
        require(x["Executable"] == "sha256:" + sha(Path(sys.argv[0])), "unapproved launcher")
        stage = path.parent / "staged"
        require(not stage.is_symlink(), "unexpected staging link")
        idx = read(stage / "index.json")
        qualification = x["Dataset"] is None
        data = self.data
        if qualification:
            require(x["Fixture"] == "sha256:" + self.pins["fixture.json"] and not idx["Data"],
                    "wrong fixture")
        else:
            require(json.loads(base64.b64decode(x["Raw"], validate=True)) == x["Effective"] == CONFIG,
                    "outside the synthetic configuration")
            data = Path("prepared").resolve()
            checked_files(stage, idx["Data"], DATA, "data", data)
            for name in DATA.values():
                require(sha(data / name) == self.pins["fixture/" + name], "wrong dataset")
        source = None
        campaign = x["Operation"]
        if x["Restore"] is not None:
            require(x["Ordinal"] == 2 and idx["Next"] == 9 and x["Restore"]["Step"] == 8,
                    "wrong continuation")
            source = Path("transfer").resolve()
            checked_files(stage, idx["State"], STATE, "state", source)
            if qualification:
                self.negative(source, campaign)
        else:
            require(x["Ordinal"] == 1 and not idx["State"] and idx["Next"] == 0, "unsafe restart")
        out = Path("out").resolve()
        cmd = self.command(data, out, campaign, source)
        write(Path("command.json"), list(map(str, cmd)))
        env = dict(PATH="/usr/bin:/bin", BRAVEHEART_TRANSFER_ACK="1")
        with Path("train.log").open("xb") as log, subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as child:
            try:
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    if line == b"awaiting guard at superbatch 9\n":
                        break
                else:
                    raise ValueError("missing first update")
                ref = reference(out, 0 if source else 24)
                if source is None:
                    cp = out / (NET + "-8")
                    pin = sha(cp / "checkpoint.json")
                    require(f"checkpoint committed superbatch=8 sha256={pin}" in Path("train.log").read_text(),
                            "uncommitted checkpoint")
                    self.transfer(cp, STATE, Kind="checkpoint", Step=8, Reference=ref)
                else:
                    pin = sha(source / "checkpoint.json")
                    require(f"verified load superbatch=8 sha256={pin}" in Path("train.log").read_text(),
                            "unverified import")
                    self.transfer(None, {}, Kind="restore", Step=9, Reference=ref, Negative=qualification,
                                  Restored=x["Restore"]["Manifest"]["SHA256"])
                child.stdin.write(b"committed\n")
                child.stdin.flush()
                log.write(child.communicate(timeout=60)[0])
                require(child.returncode == 0, "trainer failed")
            finally:
                if child.poll() is None:
                    child.kill()
        terminal = out / (NET + "-12")
        managed = {k: x[k] for k in ("Project", "Plan", "Image", "Operation", "Ordinal")}
        seal(out, terminal, data, self.engine, sha(terminal / "checkpoint.json"),
             self.builds, managed=managed)
        if not qualification:
            self.transfer(Path("result"), RESULT, Kind="model", Checks={"load": True, "compatibility": True})

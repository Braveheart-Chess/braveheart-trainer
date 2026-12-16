"""Fixed managed trial on one reviewed build and one synthetic split."""
import base64
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from restore_result import require, sha, write
from workload import CONFIG, DATA, STATE, RESULT, checked_files, digest

PROJECT = "braveheart-trainer"
NET = "managed-restore"
FORMAT = "braveheart-state-1"
MODEL = "braveheart-nnue-1"
PREFIX = PROJECT + "/"
MOMENTS = ("weights", "momentum", "velocity")
PROBE = {name: STATE[name] for name in (*MOMENTS, "loss")}
PARENT = {k: v for k, v in STATE.items() if k != "history"}
TERMINAL = dict(STATE, **{"history-eight": "history/8.bin"})


def group(prefix, files):
    return {prefix + "-" + key: prefix + "/" + name for key, name in files.items()}


# Names are fixed by the package. No archive extraction or submitted path.
CHECKPOINT = {**group("state", STATE), **group("parent", PARENT), **group("next", PROBE),
              "checkpoint-scope": "binding/context.json"}
OUTPUT = {**CHECKPOINT, **group("terminal", TERMINAL), **group("result", RESULT)}
HASH = re.compile("sha256:[0-9a-f]{64}")


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "ambiguous input")
        return obj

    def invalid(_):
        raise ValueError("nonfinite input")

    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 1 << 20,
            "unsafe input document")
    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid)


def versioned(obj):
    key, version = obj["Key"], obj["Version"]
    return (isinstance(version, str) and version not in ("", "null") and version == version.strip()
            and not any(c in version for c in "\r\n\0") and isinstance(key, str)
            and not any(c in key for c in "\r\n\0\\") and not {"", ".", ".."}.intersection(key.split("/"))
            and type(obj["Bytes"]) is int and 0 < obj["Bytes"] <= 1 << 20
            and HASH.fullmatch(obj["SHA256"]))


def stop_attempt(signum, _frame):
    # PID 1 in the task needs an explicit signal handler. Raising through
    # subprocess.run and the Popen finally block reaps client and trainer.
    raise SystemExit("attempt deadline" if signum == signal.SIGALRM else "attempt cancelled")


def identity(x):
    require(x["Project"] == PROJECT and HASH.fullmatch(x["Image"]) and HASH.fullmatch(x["Plan"])
            and re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,127}", x["Operation"]), "foreign operation")
    require(type(x["Ordinal"]) is int and x["Ordinal"] in (1, 2), "unauthorized attempt")
    return {key: x[key] for key in ("Project", "Operation", "Plan", "Image", "Ordinal")}


def reference(folder):
    # Commit the actual first update, including optimizer buffers, loss,
    # learning rate and the exact wrapped batch. Both processes recompute it.
    cursor = read(folder / "state/checkpoint.json")["next"]
    require(cursor["superbatch"] == 9 and cursor["batch"] == 0 and cursor["record"] == 45,
            "wrong next batch")
    fields = [sha(folder / "binding/context.json"), cursor["batch_sha256"], str(cursor["learning_rate_bits"])]
    fields += [sha(folder / "next" / PROBE[k]) for k in (*MOMENTS, "loss")]
    return digest("\n".join(fields).encode("ascii"))


def command(trainer, backend, data, out, campaign, source=None):
    options = dict(campaign=campaign, net_id=NET, data=data, out=out, wdl=CONFIG["wdl"],
                   superbatches=12, batches_per_superbatch=3, batch_size=8, hidden=128,
                   threads=1, val_positions=40, checkpoint_every=4, attempt=1 if source is None else 2)
    if backend == "cpu-reference":
        options["backend"] = backend
    else:
        require(backend == "cuda", "unsupported backend")
    if source is not None:
        options.update(resume=source, resume_sha256=sha(source / "checkpoint.json"))
    args = [trainer, "train"]
    for name, value in options.items():
        args.extend(["--" + name.replace("_", "-"), str(value)])
    return args


def snapshot(src, dest, files):
    dest.mkdir()
    for name in files.values():
        target = dest / name
        target.parent.mkdir(exist_ok=True)
        expected = sha(src / name)
        shutil.copyfile(src / name, target)
        require(sha(target) == expected, "unstable checkpoint")


def verify_save(folder, step, campaign, attempt, pins):
    doc = read(folder / "checkpoint.json")
    b = doc["binding"]
    require(doc["schema"] == "braveheart-checkpoint/1" and doc["completed_superbatch"] == step
            and doc["attempt"] == attempt and b["campaign"] == campaign and b["net_id"] == NET
            and b["backend"] == pins["backend"] and b["trainer_sha256"] == pins["files"]["braveheart-trainer"],
            "wrong checkpoint binding")
    names = set({4: PARENT, 8: STATE, 12: TERMINAL}[step].values()) - {"checkpoint.json"}
    require(set(doc["files"]) == names, "missing state")
    for name in names:
        path = folder / name
        require(doc["files"][name] == dict(bytes=path.stat().st_size, sha256=sha(path)), "changed part")
    return doc


def transfer(root, path, work, files, **update):
    paths = [work / f for f in files.values()]
    update["Parts"] = [dict(Role=k, SHA256="sha256:" + sha(p), Bytes=p.stat().st_size)
                       for k, p in zip(files, paths)]
    env = {k: os.environ[k] for k in ("AWS_BATCH_JOB_ID", "JAWS_GPU_CORRELATION")}
    env["JAWS_GPU_INPUTS"] = str(path)
    # TransferForJob checks the job, attempt, correlation and manifest version.
    reply = subprocess.run([root / "jaws-gpu-transfer", *paths], env=env, input=json.dumps(update).encode(),
                           stdout=subprocess.PIPE, timeout=125, check=True)
    ack = json.loads(reply.stdout)
    require(ack["Job"] == env["AWS_BATCH_JOB_ID"] and ack["Kind"] == update["Kind"]
            and ack["Correlation"] == env["JAWS_GPU_CORRELATION"], "foreign acknowledgement")
    # A supervisor may interrupt as soon as this marker appears. Publish
    # only a complete, flushed receipt and never replace a prior one.
    final = work / (ack["Kind"] + ".ack")
    pending = final.with_suffix(".pending")
    write(pending, ack)
    with pending.open("rb") as f:
        os.fsync(f.fileno())
    os.link(pending, final)
    pending.unlink()
    directory = os.open(work, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def stage(root, pins, path, role, work):
    require(path.is_absolute() and path.resolve() == path, "unsafe mount")
    require(path.is_file() and not path.is_symlink(), "missing input")
    x = read(path)
    identity(x)
    require(x["Executable"] == "sha256:" + sha(Path(sys.argv[0])), "entry digest")
    require(type(x["Timeout"]) is int and type(x["Cutoff"]) is int and x["Cutoff"] > 0,
            "invalid attempt limit")
    seconds = x["Timeout"]
    if pins["backend"] == "cuda":
        # The signed installation and guard check the OCI digest externally.
        # An image cannot contain its own final digest.
        seconds = min(seconds, x["Cutoff"] - time.time())
    else:
        require(x["Image"] == "sha256:" + sha(root / "rehearsal.json"), "foreign rehearsal image")
    # Worker independently enforces its absolute provider clock and revocation.
    # Bound local reads and subprocess waits even if the client or child stalls.
    require(seconds > 0, "expired attempt")
    signal.setitimer(signal.ITIMER_REAL, seconds)
    qualify = role == "qualify"
    require(qualify == (x["Dataset"] is None), "wrong entry")
    suffix = f'/{x["Operation"]}/{x["Ordinal"]}/'
    require(x["Recovery"] == PREFIX + ("qualification" if qualify else "checkpoints") + suffix
            and x["Output"] == ("" if qualify else PREFIX + "candidates" + suffix), "wrong output")
    staged = path.parent / "staged"
    require(not staged.is_symlink() and not (staged / "index.json").is_symlink(), "unsafe stage")
    index = read(staged / "index.json")
    data = root / "fixture"
    if qualify:
        require(x["Fixture"] == "sha256:" + pins["files"]["fixtures/restore-small.json"] and not index["Data"]
                and x["Manifest"] is None and x["Raw"] is None and not x["Effective"], "wrong fixture")
    else:
        dataset = x["Dataset"]
        require(not x["Fixture"] and x["Effective"] == CONFIG
                and base64.b64decode(x["Raw"], validate=True) == (root / "experiment.json").read_bytes(),
                "unreviewed experiment")
        manifest = staged / "snapshot.json"
        desc = x["Manifest"]
        require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,127}", dataset["ID"]), "bad snapshot id")
        prefix = PREFIX + "fixtures/" + dataset["ID"] + "/"
        require(desc["Key"] == prefix + "manifest.json" and versioned(desc) and desc["Role"] == "data-manifest"
                and desc["Bytes"] == manifest.stat().st_size and desc["SHA256"] == "sha256:" + sha(manifest)
                and read(manifest) == dataset and dataset["Dataset"] == PREFIX + "fixtures"
                and dataset["Rows"] == 49 and dataset["Split"] == "train" and dataset["Producer"]
                and dataset["Audit"] == "sha256:" + pins["files"]["fixtures/restore-small.json"], "invalid snapshot")
        require(len(dataset["Members"]) == len(DATA) == len({m["Key"] for m in dataset["Members"]}),
                "snapshot inventory")
        for member, local in zip(dataset["Members"], index["Data"], strict=True):
            require(member["Key"].startswith(prefix) and versioned(member) and all(
                member[k] == local[k] for k in ("Role", "Bytes", "SHA256")), "changed object")
        data = work / "prepared"
        checked_files(staged, index["Data"], DATA, "data", data)
        for name in DATA.values():
            require(sha(data / name) == pins["files"]["fixture/" + name], "foreign dataset")
    restored = x["Restore"]
    if restored is None:
        require(x["Ordinal"] == 1 and not index["State"] and index["Next"] == 0, "unsafe restart")
    else:
        obj = restored["Manifest"]
        require(x["Ordinal"] == 2 and restored["Ordinal"] == 1 and restored["Step"] == 8
                and index["Next"] == 9 and obj["Role"] == "checkpoint" and versioned(obj)
                and obj["Key"] == x["Recovery"][:-2] + "1/8/manifest.json",
                "bad continuation")
        saved = work / "import"
        checked_files(staged, index["State"], CHECKPOINT, "state", saved)
        for k in ("parent", "state", "binding"):
            (saved / k).rename(work / k)
        verify_pair(work, x["Operation"], pins)
    # A resumed attempt must carry the original identity. The guard separately
    # authenticates the precise version of every part and its parent manifest.
    context = work / "binding/context.json"
    scope = dict(identity(x), Ordinal=1)
    if restored is None:
        context.parent.mkdir()
        write(context, scope)
    else:
        require(read(context) == scope, "foreign checkpoint scope")
    return x, data


def verify_pair(work, campaign, pins):
    verify_save(work / "parent", 4, campaign, 1, pins)
    doc = verify_save(work / "state", 8, campaign, 1, pins)
    require(doc["parent_sha256"] == sha(work / "parent/checkpoint.json")
            and sha(work / "state/history/4.bin") == sha(work / "parent/raw.bin"), "wrong lineage")


def launch(root, pins, role):
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, stop_attempt)
    os.umask(0o077)
    require(len(sys.argv) == 1, "unexpected arguments")
    for name, expected in pins["files"].items():
        require(sha(root / name) == expected, "changed package " + name)
    path = Path(os.environ.get("JAWS_GPU_INPUTS", "/run/jaws-gpu/inputs.json"))
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,127}", os.environ["AWS_BATCH_JOB_ID"])
            and HASH.fullmatch(os.environ["JAWS_GPU_CORRELATION"]), "invalid job identity")
    if pins["backend"] == "cuda":
        require(path == Path("/run/jaws-gpu/inputs.json") and os.geteuid() == os.getegid() == 65532,
                "unsafe GPU runtime")
    work = Path.cwd()
    require(not any(work.iterdir()), "expected empty private attempt directory")
    x, data = stage(root, pins, path, role, work)
    qualify, resume = role == "qualify", x["Restore"] is not None
    trainer, out = root / "braveheart-trainer", work / "out"
    campaign = x["Operation"]
    env = dict(PATH="/usr/bin:/bin", BRAVEHEART_MANAGED_BACKEND=pins["backend"])
    for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
        if k in os.environ:
            env[k] = os.environ[k]
    if resume and qualify:
        damaged = work / "negative"
        shutil.copytree(work / "state", damaged, ignore=shutil.ignore_patterns("momentum.bin"))
        test = subprocess.run(command(trainer, pins["backend"], data, work / "negative-out", campaign, damaged),
                              env=env, capture_output=True, timeout=15)
        require(test.returncode == 2 and b"missing or unsafe checkpoint part optimiser_state/momentum.bin"
                in test.stderr and not (work / "negative-out").exists(), "negative restore failed")
    cmd = command(trainer, pins["backend"], data, out, campaign, work / "state" if resume else None)
    with (work / "train.log").open("xb") as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as child:
        try:
            for line in child.stdout:
                log.write(line)
                if line == b"managed update ready superbatch=9 batch=0\n":
                    break
            else:
                raise ValueError("trainer did not reach handoff")
            log.flush()
            if not resume:
                snapshot(out / (NET + "-4"), work / "parent", PARENT)
                snapshot(out / (NET + "-8"), work / "state", STATE)
            verify_pair(work, campaign, pins)
            verb = "verified load" if resume else "checkpoint committed"
            pin = sha(work / "state/checkpoint.json")
            require(f"{verb} superbatch=8 sha256={pin}" in (work / "train.log").read_text().splitlines(),
                    "unverified load")
            snapshot(out / "next", work / "next", PROBE)
            ref = reference(work)
            if resume:
                require(all(sha(work / "next" / f) == sha(work / "import/next" / f) for f in PROBE.values()),
                        "first update changed on restore")
                transfer(root, path, work, {}, Kind="restore", Step=9, Reference=ref,
                         Restored=x["Restore"]["Manifest"]["SHA256"], Negative=qualify)
            else:
                transfer(root, path, work, CHECKPOINT, Kind="checkpoint", Step=8, Reference=ref)
            child.stdin.write(b"committed\n")
            child.stdin.flush()
            for line in child.stdout:
                log.write(line)
            require(child.wait() == 0, "training failed after handoff")
        finally:
            if child.poll() is None:
                child.kill()
    if not qualify:
        terminal = out / (NET + "-12")
        check = verify_save(terminal, 12, campaign, x["Ordinal"], pins)
        require(check["parent_sha256"] == pin, "terminal parent mismatch")
        snapshot(terminal, work / "terminal", TERMINAL)
        from restore_result import seal
        seal(out, terminal, data, root / "nnue-eval", sha(terminal / "checkpoint.json"),
             dict(trainer=pins["files"]["braveheart-trainer"], engine=pins["files"]["nnue-eval"]),
             managed=identity(x), runtime=pins)
        transfer(root, path, work, OUTPUT, Kind="model", Checks={"load": True, "compatibility": True})

"""Build the two fixed entry points, then bind an independent checker to an image."""
import argparse
import hashlib
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from restore_result import pin, read, require, sha, write
from device import (CHECKPOINT, CONFIG, DATA, FORMAT, HASH, MODEL, NET, OUTPUT, PROJECT,
                    PROBE, command)
from workload import reference


def fixture(reference_trainer, dest):
    spec = importlib.util.spec_from_file_location("control", HERE.parent / "check-restore.py")
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    control.TRAINER = reference_trainer
    prepared = control.prepare(dest, 1)
    split = read(prepared / "split.json")
    for name in ("source", "seconds"):
        split.pop(name, None)
    directory = dest / "fixture"
    directory.mkdir()
    write(directory / "split.json", split)
    for name in ("train.data", "val.data", "check.fens"):
        shutil.copyfile(prepared / name, directory / name)
    write(dest / "fixture.json", dict(config=CONFIG, data={name: sha(directory / name) for name in DATA.values()}))
    require(sha(dest / "fixture.json") == FIXTURE,
            "synthetic split changed")


def backend(binary, *, cuda=False):
    env = None
    if cuda and os.environ.get("TRAINER_CPU_BUILD") == "1":
        toolkit = Path(os.environ["CUDA_PATH"])
        env = dict(PATH="/usr/bin:/bin", LD_LIBRARY_PATH=f"{toolkit}/probe:{toolkit}/lib64")
    return subprocess.check_output([binary, "managed-backend"], text=True, timeout=10, env=env).strip()


def control_digest(work):
    # Cover only the independent reference inputs consumed by bind. Run
    # durations and working paths may vary across two trusted builds.
    control = work / "normal"
    validation = read(control / "validation.json")
    validation.pop("seconds")
    files = [control / name for name in ("updates.jsonl", "net.nnue", "eval_check.json", "val_losses.txt")]
    files.append(work / "fixture/split.json")
    for folder in [*(control / f"{NET}-{step}" for step in (4, 8, 12)), work / "segmented/next"]:
        files.extend(p for p in folder.rglob("*") if p.is_file())
    inputs = {str(p.relative_to(work)): sha(p) for p in files}
    return hashlib.sha256(json.dumps([validation, inputs], sort_keys=True, allow_nan=False).encode()).hexdigest()


PROGRAMS = ("braveheart-trainer", "nnue-eval", "jaws-gpu-transfer")
FIXTURE = "8faef862b359dcffdfbc0607ee47315f572d4b1c20ec097520a7849e2d76b6b2"


def check_elf(path, *, standalone=False):
    """Check ELF64 program headers without executing the candidate."""
    size = path.stat().st_size
    with path.open("rb") as f:
        header = f.read(64)
        require(len(header) == 64 and header[:7] == b"\x7fELF\x02\x01\x01"
                and header[7] in (0, 3), "need Linux amd64 programs")
        kind, machine, version, entry, offset = struct.unpack_from("<HHIQQ", header, 16)
        length, stride, count = struct.unpack_from("<HHH", header, 52)
        require(kind in (2, 3) and machine == 62 and version == 1 and length == 64
                and stride == 56 and count and 64 <= offset <= size - count * stride,
                "invalid amd64 executable header")
        f.seek(offset)
        executable = False
        for _ in range(count):
            segment, flags, start, addr, _, length, memory, _ = struct.unpack("<IIQQQQQQ", f.read(stride))
            require(not standalone or segment not in (2, 3), "transfer client must be statically linked")
            if segment == 1:  # PT_LOAD
                require(length <= memory and start + length <= size, "invalid load segment")
                if flags & 1 and addr <= entry < addr + length:
                    executable = True
        require(entry and executable, "missing executable entry point")


def programs(pins, rehearsal):
    # Recreate the expected programs at bind time without executing task code.
    interpreter = sys.executable if rehearsal else "/usr/bin/python3"
    require(not any(c.isspace() for c in interpreter), "invalid interpreter path")
    shebang = f"#!{interpreter} -I\n".encode()
    scripts = {}
    for role in ("train", "qualify"):
        prog = BytesIO()
        prog.write(shebang)
        with ZipFile(prog, "a") as app:
            for file in (HERE.parent / "restore_result.py", HERE / "workload.py", HERE / "device.py"):
                app.writestr(ZipInfo(file.name), file.read_bytes())
            code = ("from pathlib import Path\nimport sys\nfrom device import launch\n"
                    f"launch(Path(sys.argv[0]).resolve().parents[1], {pins!r}, {role!r})\n")
            app.writestr(ZipInfo("__main__.py"), code)
        scripts[role] = prog.getvalue()
    entries = {k: "sha256:" + hashlib.sha256(b).hexdigest() for k, b in scripts.items()}
    scripts["start"] = shebang + (HERE / "start.py").read_bytes() + f"\nstart({entries!r}, {rehearsal!r})\n".encode()
    return scripts, entries


def describe(dest, rehearsal, create=False):
    root = dest / "runtime"
    work = dest / "oracle"
    paths = {*PROGRAMS, "experiment.json", "fixtures/restore-small.json",
             *("fixture/" + name for name in DATA.values())}
    expected = paths | {"bin/train", "bin/qualify", "bin/start", "bin", "fixtures", "fixture"}
    if rehearsal:
        expected.add("rehearsal.json")
    if not create:
        require(root.is_dir() and not root.is_symlink(), "unsafe runtime")
        items = list(root.rglob("*"))
        require({str(p.relative_to(root)) for p in items} == expected and
                all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in items),
                "unexpected runtime inventory")
        for name in PROGRAMS + ("bin/train", "bin/qualify", "bin/start"):
            require((root / name).stat().st_mode & 0o7777 == 0o555, "unsafe executable mode")
        if rehearsal:
            require(sha(root / "rehearsal.json") == sha(dest / "descriptor.json"), "rehearsal drift")
    if not rehearsal:
        for name in PROGRAMS:
            check_elf(root / name, standalone=name == "jaws-gpu-transfer")
    mode = "cpu-reference" if rehearsal else "cuda"
    pins = dict(backend=mode, engine=pin(), files={name: sha(root / name) for name in sorted(paths)})
    require(sha(root / "fixtures/restore-small.json") == sha(work / "fixture.json") == FIXTURE,
            "changed fixture")
    require(read(work / "fixture.json")["data"] == {name: sha(root / "fixture" / name) for name in DATA.values()},
            "changed fixture data")
    require(sha(root / "experiment.json") == sha(ROOT / "experiments/restore-small.json") and read(root / "experiment.json") == CONFIG,
            "experiment drift")
    require(sha(dest / "project.hcl") == sha(ROOT / ".jaws/project.hcl"), "changed project")
    scripts, entries = programs(pins, rehearsal)
    for name, body in scripts.items():
        path = root / "bin" / name
        if create:
            with path.open("xb") as f:
                f.write(body)
            path.chmod(0o555)
        else:
            require(path.read_bytes() == body, "changed launcher or backend")
    return dict(
        project=PROJECT, project_sha256=sha(dest / "project.hcl"), backend=mode,
        runtime=pins, format=FORMAT, model=MODEL, next=9,
        schema=dict(type="object", additionalProperties=False, required=list(CONFIG), properties={
            k: dict(type="integer" if type(v) is int else "number", minimum=v, maximum=v)
            for k, v in CONFIG.items()}),
        entries=entries, start="sha256:" + sha(root / "bin/start"),
        fixture="sha256:" + FIXTURE, config=CONFIG, data=DATA,
        state=CHECKPOINT, results=OUTPUT,
        locks={name: sha(ROOT / name) for name in ("Cargo.lock", "trainer/Cargo.lock")})


def stage(args):
    dest = args.directory.resolve()
    dest.mkdir()
    cpu = args.control.resolve()
    require(backend(cpu) == "cpu-reference", "expected independent CPU control")
    source = args.bin_dir.resolve()
    mode = "cpu-reference" if args.rehearsal else "cuda"
    require(backend(source / "braveheart-trainer", cuda=not args.rehearsal) == mode, "incorrect trainer backend")
    shutil.copyfile(ROOT / ".jaws/project.hcl", dest / "project.hcl")
    work = dest / "oracle"
    work.mkdir()
    fixture(cpu, work)
    root = dest / "runtime"
    (root / "bin").mkdir(parents=True)
    (root / "fixtures").mkdir()
    shutil.copytree(work / "fixture", root / "fixture")
    shutil.copyfile(work / "fixture.json", root / "fixtures/restore-small.json")
    shutil.copyfile(ROOT / "experiments/restore-small.json", root / "experiment.json")
    for name in PROGRAMS:
        shutil.copyfile(source / name, root / name)
        (root / name).chmod(0o555)
    descriptor = describe(dest, args.rehearsal, create=True)
    # Control is never an attempt or a candidate. Compare every update with
    # an uninterrupted independent run before packaging any expected bytes.
    for mode in ("normal", "segmented"):
        out = work / mode
        env = {"PATH":"/usr/bin:/bin"}
        if mode == "segmented":
            env["BRAVEHEART_MANAGED_BACKEND"] = "cpu-reference"
        with (work / (mode + ".log")).open("xb") as log:
            subprocess.run(command(cpu, "cpu-reference", work / "fixture", out, "control"),
                           input=b"committed\n", stdout=log, stderr=subprocess.STDOUT,
                           env=env, check=True, timeout=30)
        reference(out, 24)
    for name in ("updates.jsonl", "net.nnue", "eval_check.json", "val_losses.txt"):
        require(sha(work / "normal" / name) == sha(work / "segmented" / name), "split changed " + name)
    require(sha(work / "normal/net.nnue") == "8c7717b1350c4088b1fb44efc361376b3f3ff30ef96e26ff91a5957c46915a62",
            "control net changed")
    descriptor["control_sha256"] = control_digest(work)
    write(dest / "descriptor.json", descriptor)
    if args.rehearsal:
        shutil.copyfile(dest / "descriptor.json", root / "rehearsal.json")
    for item in root.rglob("*"):
        if item.is_dir():
            item.chmod(0o755)
        elif not item.stat().st_mode & 0o111:
            item.chmod(0o444)
    root.chmod(0o755)
    print("Staged", descriptor["backend"], "descriptor SHA-256", sha(dest / "descriptor.json"))


def bind(args):
    dest = args.directory.resolve()
    descriptor = dest / "descriptor.json"
    pin = sha(descriptor)
    desc = read(descriptor)
    require(HASH.fullmatch(args.image), "expected a pinned OCI digest")
    rehearsal = desc["backend"] == "cpu-reference"
    if rehearsal:
        require(args.image == "sha256:" + pin and args.epsilon == 0, "CPU rehearsal accepts only its synthetic identity")
    else:
        require(desc["backend"] == "cuda" and 0 <= args.epsilon <= 0.00001, "invalid comparison limit")
        require(pin == args.descriptor_sha256 and args.image != "sha256:" + pin, "expected independent CUDA descriptor pin")
    expected = describe(dest, rehearsal)
    expected["control_sha256"] = control_digest(dest / "oracle")
    require(expected["control_sha256"] == desc["control_sha256"], "changed control")
    require(descriptor.read_bytes() == (json.dumps(expected, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
            "foreign descriptor")
    desc = expected
    # Compile the trusted control into the separate inspector. It never
    # imports a task binary, reads the network or needs a GPU runtime.
    table = dict(image=args.image, descriptor=desc, epsilon=args.epsilon, offsets={})
    payload = bytearray()
    work = dest / "oracle"
    control = work / "normal"
    for name in OUTPUT.values():
        section, rel = name.split("/", 1)
        if section == "binding":
            continue
        if section == "next":
            src = work / "segmented/next" / rel
        elif section == "result":
            if rel not in ("eval_check.json", "val_losses.txt", "split.json", "net.nnue"):
                continue
            src = (work / "fixture" if rel == "split.json" else control) / rel
        else:
            step = {"state":8,"parent":4,"terminal":12}[section]
            src = control / f"{NET}-{step}" / rel
        data = src.read_bytes()
        table["offsets"][name] = [len(payload), len(data)]
        payload.extend(data)
    table["validation"] = read(control / "validation.json")
    table["validation"].pop("seconds")
    # Refuse to bless a substituted post-update witness.
    row = json.loads((control / "updates.jsonl").read_bytes().splitlines()[24])
    reference(control, 24)
    expected = [sha(work / "segmented/next" / PROBE[k]) for k in ("weights", "momentum", "velocity")]
    require(expected == row["state_sha256"], "wrong post-update state")
    table["payload"] = "sha256:" + hashlib.sha256(payload).hexdigest()
    require(control_digest(work) == desc["control_sha256"], "control changed during bind")
    with (dest / "reference.bin").open("xb") as f:
        f.write(json.dumps(table, separators=(",", ":"), sort_keys=True).encode() + b"\n")
        f.write(payload)
    print("Reference SHA-256", sha(dest / "reference.bin"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(required=True)
    run = sub.add_parser("stage")
    run.add_argument("directory", type=Path)
    run.add_argument("--control", type=Path, required=True)
    run.add_argument("--bin-dir", type=Path, required=True)
    run.add_argument("--rehearsal", action="store_true")
    run.set_defaults(func=stage)
    bind_cli = sub.add_parser("bind")
    bind_cli.add_argument("directory", type=Path)
    bind_cli.add_argument("--image", required=True)
    bind_cli.add_argument("--descriptor-sha256", help="reviewed stage digest, required for CUDA")
    bind_cli.add_argument("--epsilon", type=float, default=0.0)
    bind_cli.set_defaults(func=bind)
    args = cli.parse_args()
    args.func(args)

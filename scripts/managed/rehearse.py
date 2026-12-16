"""Create local protocol records using the real CPU package and client.

This test double implements only the guard's socket framing. No credentials,
approvals, provider calls, remote storage or installable configuration.
"""
import base64
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

from test_device import encode, read, sha


def digest(data):
    return "sha256:" + sha(data)


def attempt(package, records, label, qualification, prior=None):
    runtime = package / "runtime"
    desc = read(package / "descriptor.json")
    if desc["backend"] != "cpu-reference" or not (runtime / "rehearsal.json").is_file():
        raise ValueError("only a CPU rehearsal may use a socket fixture")
    work = records / label
    work.mkdir()
    campaign = "test-restore" if qualification else "test-training"
    role = "qualify" if qualification else "train"
    ordinal = 1 if prior is None else 2
    prefix = desc["project"] + "/"
    suffix = f"/{campaign}/{ordinal}/"
    x = dict(Project=desc["project"], Operation=campaign, Plan=digest(campaign.encode()),
             Executable=desc["entries"][role], Image=digest((package / "descriptor.json").read_bytes()),
             Ordinal=ordinal, Raw=None, Effective=None, Dataset=None, Manifest=None, Restore=None,
             Fixture=desc["fixture"] if qualification else "", Timeout=60, Cutoff=1,
             Recovery=prefix + ("qualification" if qualification else "checkpoints") + suffix,
             Output="" if qualification else prefix + "candidates" + suffix)
    correlation = digest(label.encode())
    snapshot = prefix + "fixtures/test/"
    index = dict(Data=None, State=None, Next=0)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, socket.socket(socket.AF_UNIX) as server:
        root = Path(tmp).resolve()
        stage = root / "staged"
        stage.mkdir()

        def obj(kind, key, data):
            return dict(Role=kind, Key=key, Bytes=len(data), SHA256=digest(data), Version="local-1")

        def part(kind, name, data):
            (stage / name).write_bytes(data)
            return dict(Role=kind, Name=name, Bytes=len(data), SHA256=digest(data))

        if not qualification:
            members, index["Data"] = [], []
            for n, (kind, rel) in enumerate(desc["data"].items()):
                data = (runtime / "fixture" / rel).read_bytes()
                members.append(obj(kind, snapshot + kind, data))
                index["Data"].append(part(kind, f"data-{n:06}", data))
            dataset = dict(ID="test", Dataset=prefix + "fixtures", Producer="test", Split="train",
                           Rows=49, Audit=desc["fixture"], Members=members)
            manifest = encode(dataset)
            (stage / "snapshot.json").write_bytes(manifest)
            x.update(Dataset=dataset, Manifest=obj("data-manifest", snapshot + "manifest.json", manifest),
                     Effective=desc["config"], Raw=base64.b64encode((runtime / "experiment.json").read_bytes()).decode())
        if prior:
            saved, blobs = prior
            x["Restore"] = dict(Manifest=saved["Object"], Step=8, Ordinal=1)
            index.update(Next=9, State=[part(k, f"state-{i:06}", b) for i, (k, b) in enumerate(blobs.items())])
        (stage / "index.json").write_bytes(encode(index))
        (root / "inputs.json").write_bytes(encode(x))
        server.bind(str(root / "commit.sock"))
        server.listen()
        server.settimeout(15)
        env = dict(JAWS_GPU_INPUTS=str(root / "inputs.json"), AWS_BATCH_JOB_ID=label, JAWS_GPU_CORRELATION=correlation)
        expected = ["restore" if prior else "checkpoint"]
        if not qualification:
            expected.append("model")
        checkpoint = None
        with subprocess.Popen([runtime / "bin/start"], cwd=work, env=env) as proc:
            try:
                for action in expected:
                    conn, _ = server.accept()
                    with conn, conn.makefile("rb") as stream:
                        conn.settimeout(5)
                        size, = struct.unpack(">I", stream.read(4))
                        if size > 1 << 20:
                            raise ValueError("oversized transfer")
                        update = json.loads(stream.read(size))
                        if update["Kind"] != action:
                            raise ValueError("unexpected transfer")
                        roles = {"checkpoint": desc["state"], "model": desc["results"], "restore": {}}[action]
                        blobs = {}
                        for f in update.get("Parts") or []:
                            if not 0 < f["Bytes"] <= 1 << 20 or f["Role"] in blobs:
                                raise ValueError("invalid part")
                            data = stream.read(f["Bytes"])
                            if len(data) != f["Bytes"] or digest(data) != f["SHA256"]:
                                raise ValueError("invalid bytes")
                            blobs[f["Role"]] = data
                        if blobs.keys() != roles.keys():
                            raise ValueError("wrong role inventory")
                        note = {k: update[k] for k in ("Kind", "Reference", "Step", "Restored", "Negative")}
                        note.update(Job=label, Correlation=correlation)
                        data = encode(update["Parts"])
                        if action == "checkpoint":
                            note["Object"] = obj("checkpoint", x["Recovery"] + "8/manifest.json", data)
                            checkpoint = note, blobs
                        elif action == "model":
                            note["Object"] = obj("model-manifest", x["Output"] + "manifest.json", data)
                        elif note["Negative"] != qualification or note["Reference"] != saved["Reference"]:
                            raise ValueError("failed restore proof")
                        conn.sendall(encode(note))
                if proc.wait(timeout=15):
                    raise ValueError("launcher failed")
            finally:
                if proc.poll() is None:
                    proc.kill()
        (work / "inputs.json").write_bytes(encode(x))
        updates = (work / "out/updates.jsonl").read_bytes().splitlines()
        control = (package / "oracle/normal/updates.jsonl").read_bytes().splitlines()
        if len(control) != 36 or updates != control[24 if prior else 0:]:
            raise ValueError("changed update sequence")
        return checkpoint


if __name__ == "__main__":
    package, records, checker = [Path(a).resolve() for a in sys.argv[1:]]
    records.mkdir()
    attempt(package, records, "restore", True, attempt(package, records, "control", True))
    attempt(package, records, "spot-resumed", False, attempt(package, records, "spot-first", False))
    subprocess.run([sys.executable, "-B", Path(__file__).with_name("test_device.py"), package, records, checker],
                   check=True)

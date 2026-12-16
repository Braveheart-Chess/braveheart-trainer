"""Run the packaged inspector against real staged records with repaired outer hashes."""
import hashlib
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest


def encode(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check(checker, tmp, request, fault=False):
    raw = encode(request)
    start = time.monotonic()
    r = subprocess.run([checker], input=raw, cwd=tmp, capture_output=True, timeout=4,
                       env={"LANG": "C", "TMPDIR": str(tmp), "HOME": str(tmp)})
    if fault:
        if r.returncode == 0 or r.stdout:
            raise ValueError("a foreign image passed the readiness check")
        return
    r.check_returncode()
    reply = json.loads(r.stdout)
    if reply.pop("Digest") != "sha256:" + sha(raw) or len(r.stdout) > 4096:
        raise ValueError("wrong response binding")
    if reply.get("Loaded"):
        print(request["Kind"], "inspected in", round(1000 * (time.monotonic() - start)), "ms", flush=True)
    return reply


class Protocol(unittest.TestCase):
    def test_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = dict(Kind="restore", Project=control["Project"], Image=control["Image"],
                           Plan="sha256:" + sha(b"nonce"), Format="", Step=0, Config={}, Files=[])
            self.assertEqual(check(checker, tmp, request), {"Rejected": True})
            request["Image"] = "sha256:" + sha(b"other")
            check(checker, tmp, request, fault=True)

    def attempt(self, kind, change=None):
        restore = kind == "restore"
        run = records / ("control" if restore else "spot-resumed")
        x = read(run / "inputs.json")
        roles = descriptor["state" if restore else "results"]
        parts = {name: (run / name).read_bytes() for name in roles.values()}
        if change == "scope":
            path = "binding/context.json"
            parts[path] = encode(dict(json.loads(parts[path]), Operation="another"))
        if change == "parent":
            path = "state/checkpoint.json"
            pin = json.loads(parts[path])["parent_sha256"].encode()
            parts[path] = parts[path].replace(pin, b"0" * 64)
        if change in ("next", "velocity"):
            key = "next/optimiser_state/weights.bin" if change == "next" else "state/optimiser_state/velocity.bin"
            old = parts[key]
            parts[key] = old[:12] + struct.pack("<f", 1.0) + old[16:]
            if change == "velocity":
                parts["state/checkpoint.json"] = parts["state/checkpoint.json"].replace(
                    sha(old).encode(), sha(parts[key]).encode())
        if not restore and change:
            record = json.loads(parts["result/training.json"])
            if change == "model":
                parts["result/net.nnue"] = b"bad"
                record["net_sha256"] = sha(b"bad")
            elif change == "build":
                record["binding"]["trainer_sha256"] = "0" * 64
            elif change == "scores":
                record["validation"]["points"][0]["val_loss"] = 0
            elif change == "operation":
                record["managed"]["Operation"] = "another"
            elif change == "check":
                record["check_passed"] = False
            elif change == "scorer":
                record["validation"]["scorer_max_diff_cp"] = 0.49
            elif change == "extra-log":
                parts["result/train.log"] += b"checkpoint committed superbatch=12 sha256=bad\n"
            elif change == "log":
                parts["result/train.log"] = b"no evidence"
            elif change == "positions":
                parts["result/eval_check.json"] = b"[]"
            elif change == "history":
                parts["result/losses.txt"] = b"forged"
            parts["result/training.json"] = encode(record)
            if change == "duplicate-record":
                parts["result/training.json"] = parts["result/training.json"].replace(
                    b'"check_passed":true', b'"check_passed":false,"check_passed":true')
            inv = json.loads(parts["result/result.json"])
            for name in inv["files"]:
                raw = parts["result/" + name]
                inv["files"][name] = dict(sha256=sha(raw), bytes=len(raw))
            parts["result/result.json"] = encode(inv)
            if change == "conflicting-candidate":
                parts["result/result.json"] = b'{"candidate":true,' + parts["result/result.json"][1:]
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for index, (role, path) in enumerate(roles.items()):
                data = parts[path]
                name = f"part-{index:06d}"
                if not (change == "absent" and index == 0):
                    (Path(tmp) / name).write_bytes(data)
                files.append(dict(Name=name, Role=role, SHA256="sha256:" + sha(data), Bytes=len(data)))
            request = dict(Kind=kind, Project=x["Project"], Plan=x["Plan"], Image=x["Image"],
                           Format=descriptor["format" if restore else "model"], Config=x["Effective"],
                           Step=8 if restore else 0, Files=files)
            if change == "duplicate":
                files[1]["Role"] = files[0]["Role"]
            if change == "traversal":
                files[0]["Name"] = "../part-000000"
            if change == "plan":
                request["Plan"] = "sha256:" + sha(b"wrong")
            if change == "backend":
                request["Format"] = "braveheart-cpu-restore-1"
            verdict = check(checker, tmp, request)
            if change:
                self.assertEqual(verdict, {"Rejected": True})
            else:
                expected = dict(Loaded=True, Compatible=True)
                if restore:
                    expected.update(Next=9, Reference=read(run / "checkpoint.ack")["Reference"])
                self.assertEqual(verdict, expected)

    def test_restore(self):
        for change in (None, "plan", "scope", "parent", "velocity", "next", "absent", "duplicate", "traversal", "backend"):
            with self.subTest(change=change):
                self.attempt("restore", change)

    def test_model(self):
        for change in (None, "plan", "scope", "build", "model", "scores", "check", "operation", "history",
                       "log", "positions", "scorer", "extra-log", "duplicate-record", "conflicting-candidate",
                       "absent", "duplicate", "traversal"):
            with self.subTest(change=change):
                self.attempt("model", change)


class Client(unittest.TestCase):
    def test_relabelled_package(self):
        script = Path(__file__).resolve().with_name("package_device.py")
        for change, reason in (("backend", (b"need Linux amd64", b"changed launcher or backend")),
                               ("extra", (b"unexpected runtime inventory",)),
                               ("schema", (b"foreign descriptor",)),
                               ("mode", (b"unsafe executable mode",))):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                clone = Path(tmp) / "package"
                shutil.copytree(package, clone, ignore=shutil.ignore_patterns("reference.bin", "*inspector*", "worker-linux-*"))
                target = clone / "descriptor.json"
                desc = read(target)
                label = clone / "runtime/rehearsal.json"
                if change == "backend":
                    desc["backend"] = desc["runtime"]["backend"] = "cuda"
                    label.unlink()
                if change == "schema":
                    desc["schema"]["properties"]["hidden"]["maximum"] = 512
                if change == "extra":
                    (clone / "runtime/extra").write_text("unexpected")
                if change == "mode":
                    (clone / "runtime/bin/start").chmod(0o777)
                target.write_text(json.dumps(desc, indent=2, sort_keys=True) + "\n")
                pin = sha(target.read_bytes())
                if label.exists():
                    label.chmod(0o600)
                    shutil.copyfile(target, label)
                image = "sha256:" + (sha(b"foreign") if change == "backend" else pin)
                result = subprocess.run([sys.executable, "-B", script, "bind", clone, "--image", image,
                                         "--descriptor-sha256", pin], capture_output=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(any(msg in result.stderr for msg in reason), result.stderr)
                self.assertFalse((clone / "reference.bin").exists())

    def test_changed_reference(self):
        script = Path(__file__).resolve().with_name("package_device.py")
        with tempfile.TemporaryDirectory() as tmp:
            clone = Path(tmp) / "package"
            shutil.copytree(package, clone, ignore=shutil.ignore_patterns("reference.bin", "*inspector*", "worker-linux-*"))
            (clone / "oracle/segmented/next/log.txt").write_text("9,0,0.125\n")
            result = subprocess.run([sys.executable, "-B", script, "bind", clone, "--image", control["Image"]],
                                    capture_output=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"changed control", result.stderr)
            self.assertFalse((clone / "reference.bin").exists())

    def test_rehearsal_is_not_cuda(self):
        script = Path(__file__).resolve().with_name("package_device.py")
        runtime = package / "runtime"
        with tempfile.TemporaryDirectory() as tmp:
            for args, reason in (
                (["stage", Path(tmp) / "gpu", "--bin-dir", runtime, "--control", runtime / "braveheart-trainer"],
                 b"incorrect trainer backend"),
                (["bind", package, "--image", "sha256:" + sha(b"foreign")], b"synthetic identity"),
                (["bind", package, "--image", control["Image"], "--epsilon", "0.000001"], b"synthetic identity"),
            ):
                result = subprocess.run([sys.executable, "-B", script, *args], capture_output=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)

    def test_untrusted_mount(self):
        campaign = read(records / "spot-resumed/inputs.json")
        for change, reason in (("role", b"unapproved managed entry point"), ("experiment", b"unreviewed experiment"),
                               ("version", b"invalid snapshot"), ("object", b"part mismatch"),
                               ("member-version", b"changed object"), ("bad-key", b"changed object"),
                               ("same-key", b"snapshot inventory"), ("no-time", b"expired attempt"),
                               ("ambiguous", b"ambiguous input")):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                work = root / "work"
                work.mkdir()
                staged = root / "staged"
                staged.mkdir()
                x = dict(campaign)
                x["Dataset"] = json.loads(encode(campaign["Dataset"]))
                members = x["Dataset"]["Members"]
                if change == "member-version":
                    members[0]["Version"] = None
                elif change == "bad-key":
                    members[0]["Key"] += "/../other"
                elif change == "same-key":
                    members[1]["Key"] = members[0]["Key"]
                elif change == "no-time":
                    x["Timeout"] = 0
                payload = encode(x["Dataset"])
                x["Manifest"] = dict(x["Manifest"], SHA256="sha256:" + sha(payload), Bytes=len(payload))
                index = []
                for i, member in enumerate(members):
                    name = f"data-{i:06d}"
                    path = package / "runtime/fixture" / descriptor["data"][member["Role"]]
                    (staged / name).write_bytes(path.read_bytes() if change != "object" else b"substituted")
                    index.append(dict(member, Name=name))
                (staged / "index.json").write_bytes(encode(dict(Data=index, State=[], Next=9)))
                (staged / "snapshot.json").write_bytes(encode(x["Dataset"]))
                if change == "role":
                    x["Executable"] = descriptor["entries"]["qualify"]
                elif change == "experiment":
                    x["Raw"] = "e30="
                elif change == "version":
                    x["Manifest"] = dict(x["Manifest"], Version="null")
                path = root / "inputs.json"
                path.write_bytes(b'{"Ordinal":1,' + encode(x)[1:] if change == "ambiguous" else encode(x))
                env = dict(JAWS_GPU_INPUTS=str(path), AWS_BATCH_JOB_ID="local",
                           JAWS_GPU_CORRELATION="sha256:" + sha(b"untrusted"))
                result = subprocess.run([package / "runtime/bin/start"], capture_output=True, env=env,
                                        cwd=work, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
                self.assertFalse((work / "train.log").exists())

    def test_wrong_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "inputs"
            path.write_bytes(encode(dict(control, Executable=descriptor["entries"]["train"])))
            for args, reason in (([], b"unapproved managed entry point"), (["train"], b"unexpected command override")):
                result = subprocess.run([package / "runtime/bin/start", *args], env=dict(JAWS_GPU_INPUTS=str(path)),
                                        capture_output=True, timeout=3)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)

    def test_lost_reply(self):
        self.transfer_failure("lost")

    def test_deadline(self):
        self.transfer_failure("timeout")

    def test_cancellation(self):
        self.transfer_failure("cancel")

    def transfer_failure(self, mode):
        self.assertEqual(descriptor["backend"], "cpu-reference")
        # Read the complete transfer then lose its acknowledgement. No second
        # connection, continuation or candidate is permitted after this point.
        with tempfile.TemporaryDirectory(dir="/tmp") as root, socket.socket(socket.AF_UNIX) as server:
            folder = Path(root).resolve()
            work = folder / "attempt"
            work.mkdir()
            (folder / "staged").mkdir()
            (folder / "staged/index.json").write_bytes(encode(dict(Data=None, State=None, Next=0)))
            (folder / "inputs.json").write_bytes(encode(dict(control, Timeout=3 if mode == "timeout" else 30)))
            server.bind(str(folder / "commit.sock"))
            server.listen()
            server.settimeout(8)
            env = dict(JAWS_GPU_INPUTS=str(folder / "inputs.json"), AWS_BATCH_JOB_ID="local",
                       JAWS_GPU_CORRELATION="sha256:" + sha(b"lost"))
            with subprocess.Popen([package / "runtime/bin/start"], cwd=work, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as child:
                try:
                    conn, _ = server.accept()
                    with conn, conn.makefile("rb") as stream:
                        conn.settimeout(4)
                        update = json.loads(stream.read(struct.unpack(">I", stream.read(4))[0]))
                        self.assertEqual(update["Kind"], "checkpoint")
                        for item in update["Parts"]:
                            self.assertEqual("sha256:" + sha(stream.read(item["Bytes"])), item["SHA256"])
                        if mode != "lost":
                            if mode == "cancel":
                                child.terminate()
                            self.assertNotEqual(child.wait(timeout=5), 0)
                            self.assertIn(b"deadline" if mode == "timeout" else b"cancelled", child.stderr.read())
                            self.assertEqual(stream.read(1), b"")
                    self.assertNotEqual(child.wait(timeout=5), 0)
                finally:
                    if child.poll() is None:
                        child.kill()
            server.settimeout(0.1)
            with self.assertRaises(TimeoutError):
                server.accept()
            self.assertEqual(len((work / "out/updates.jsonl").read_bytes().splitlines()), 25)
            self.assertFalse((work / "checkpoint.ack").exists())
            self.assertFalse((work / "out/net.nnue").exists())


if __name__ == "__main__":
    package, records, checker = [Path(item).resolve() for item in sys.argv[1:4]]
    descriptor = read(package / "descriptor.json")
    control = read(records / "control/inputs.json")
    unittest.main(argv=[sys.argv[0], *sys.argv[4:]], verbosity=2)

"""Exercise the packaged inspector with untrusted, self-consistent submissions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workload import CONFIG, FORMAT, MODEL, RESULT, STATE, digest


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()


class Protocol(unittest.TestCase):
    def check_report(self, kind, fault=None):
        restored = kind == "restore"
        root = records / ("restore" if restored else "spot-resumed")
        src = root / ("transfer" if restored else "result")
        inputs = json.loads((root / "inputs.json").read_bytes())
        roles = STATE if restored else RESULT
        parts = {name:(src / name).read_bytes() for name in roles.values()}
        if fault == "foreign-parent":
            manifest = json.loads(parts["checkpoint.json"])
            parent = manifest["parent_sha256"].encode()
            self.assertEqual(len(parent), 64)
            parts["checkpoint.json"] = parts["checkpoint.json"].replace(parent, b"0" * 64, 1)
        if fault in ("incompatible", "forged-history", "wrong-build", "wrong-terminal"):
            # Repair every producer-controlled hash. Only the independent
            # comparison with the pinned format and reference can catch this.
            record = json.loads(parts["training.json"])
            if fault == "incompatible":
                parts["net.nnue"] = parts["net.nnue"][:-128]
                record["net_sha256"] = hashlib.sha256(parts["net.nnue"]).hexdigest()
            elif fault == "wrong-terminal":
                record["checkpoint_sha256"] = "0" * 64
            elif fault == "wrong-build":
                record["binding"]["trainer_sha256"] = "f" * 64
            else:
                parts["losses.txt"] = parts["losses.txt"].split(b"\n", 1)[1]
            parts["training.json"] = encode(record)
            receipt = json.loads(parts["result.json"])
            for name in receipt["files"]:
                data = parts[name]
                receipt["files"][name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            parts["result.json"] = encode(receipt)
        staged = []
        with tempfile.TemporaryDirectory() as tmp:
            for n,(role,name) in enumerate(roles.items()):
                raw = parts[name]
                base = f"part-{n:06d}"
                staged.append(dict(Name=base, Role=role, Bytes=len(raw), SHA256=digest(raw)))
                if fault!="absent" or n:
                    (Path(tmp)/base).write_bytes(raw)
            if fault=="escape":
                staged[0]["Name"]="../part-000000"
            if fault=="duplicate":
                staged[-1]["Role"]=staged[0]["Role"]
            query = encode(dict(Kind=kind,Project=inputs["Project"],Image=inputs["Image"],
                                Plan=digest(b"foreign") if fault=="plan" else inputs["Plan"],
                                Format=FORMAT if restored else MODEL,Config=None if restored else CONFIG,
                                Step=8 if restored else 0,Files=staged))
            result = subprocess.run([package/"inspect"], env={"LANG":"C","HOME":tmp,"TMPDIR":tmp},
                                    cwd=tmp, input=query, capture_output=True,timeout=4)
        self.assertEqual(result.returncode,0,result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report.pop("Digest"), digest(query))
        if fault:
            self.assertEqual(report,{"Rejected":True})
        else:
            self.assertTrue(report["Loaded"] and report["Compatible"])
            if restored:
                self.assertEqual(report["Next"],9)
                self.assertEqual(report["Reference"], json.loads((root/"restore.json").read_bytes())["Reference"])
        print(kind, fault or "positive", "verified")

    def test_guard_absent(self):
        # Use a valid qualification input with no guard socket. A failed
        # transfer must stop the trainer while it waits at the boundary.
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            inputs = cwd / "inputs"
            inputs.write_bytes((records / "control/inputs.json").read_bytes())
            (cwd / "staged").mkdir()
            (cwd / "staged/index.json").write_bytes((records / "control/index.json").read_bytes())
            result = subprocess.run([package / "launch"], cwd=cwd, timeout=15, capture_output=True,
                                    env={"JAWS_GPU_INPUTS": str(inputs), "GORACE": "atexit_sleep_ms=0"})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"gpu-transfer", result.stderr)
            self.assertEqual(len((cwd / "out/updates.jsonl").read_bytes().splitlines()), 25)
            self.assertFalse((cwd / "checkpoint.json").exists())
            self.assertFalse((cwd / "out/net.nnue").exists())
        print("absent guard halted before the next update")

    def test_restore(self):
        for case in (None,"absent","foreign-parent","escape","duplicate"):
            with self.subTest(case=case):
                self.check_report("restore",case)

    def test_model(self):
        for case in (None,"incompatible","forged-history","wrong-build","wrong-terminal","plan","escape","duplicate"):
            with self.subTest(case=case):
                self.check_report("model",case)


if __name__ == "__main__":
    package, records = [Path(arg).resolve() for arg in sys.argv[1:]]
    unittest.main(argv=[sys.argv[0]])

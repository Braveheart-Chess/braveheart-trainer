"""Independent JAWS format inspector, limited to the synthetic CPU profile."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from restore_result import read, require, sha, verify
from workload import CONFIG, FORMAT, MODEL, NET, RESULT, STATE, checked_files, digest, reference


def reproduce(package, dest, campaign, source=None):
    subprocess.run(package.command(package.data, dest, campaign, source), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
    return dest


def inspect(package, request, dest):
    """Use only the pinned binaries and fixed paths. The Trainer validates the campaign label."""
    require(request["Project"] == "rook" and request["Image"] == "sha256:" + sha(package.root / "binding.json"),
            "wrong inspection identity")
    if request["Kind"] == "restore":
        require(request["Format"] == FORMAT and request["Step"] == 8, "wrong checkpoint type")
        source = dest / "checkpoint"
        checked_files(Path.cwd(), request["Files"], STATE, "part", source)
        doc = read(source / "checkpoint.json")
        require(doc["attempt"] == 1 and doc["completed_superbatch"] == 8, "wrong checkpoint")
        campaign = doc["binding"]["campaign"]
        # The first update alone cannot detect a replaced parent or scoring
        # history. Recreate the full checkpoint from the independent fixture.
        control = reproduce(package, dest / "reference", campaign)
        expected = control / (NET + "-8")
        for name in STATE.values():
            require(sha(source / name) == sha(expected / name), "checkpoint mismatch")
        output = reproduce(package, dest / "resumed", campaign, source)
        return dict(Next=9, Reference=reference(output, 0))

    require(request["Kind"] == "model" and request["Format"] == MODEL and request["Config"] == CONFIG,
            "wrong model type")
    result = dest / "result"
    checked_files(Path.cwd(), request["Files"], RESULT, "part", result)
    record = verify(result, sha(result / "result.json"))
    binding = record["binding"]
    context = record["managed"]
    require(all(context[key] == request[key] for key in ("Project", "Plan", "Image"))
            and context["Operation"] == binding["campaign"] and context["Ordinal"] in (1, 2),
            "foreign operation")
    require(binding["trainer_sha256"] == package.builds["trainer"]
            and record["engine_sha256"] == package.builds["engine"]
            and binding["backend"] == "cpu-reference" and binding["net_id"] == NET,
            "wrong build")
    # Reconstruct the expected fixture independently. Never trust submitted
    # test positions, claimed losses or the trainer's compatibility flag.
    campaign = binding["campaign"]
    out = reproduce(package, dest / "reference", campaign)
    if context["Ordinal"] == 2:
        out = reproduce(package, dest / "resumed", campaign, out / (NET + "-8"))
    terminal = out / (NET + "-12")
    expected = read(terminal / "checkpoint.json")
    require(expected["binding"] == binding, "binding mismatch")
    require(sha(terminal / "checkpoint.json") == record["checkpoint_sha256"], "wrong terminal checkpoint")
    for name in ("net.nnue", "eval_check.json", "val_losses.txt"):
        require(sha(out / name) == sha(result / name), "model mismatch")
    require(sha(terminal / "log.txt") == sha(result / "losses.txt"), "loss mismatch")
    require(sha(package.data / "split.json") == sha(result / "split.json"), "split mismatch")
    validation, submitted = read(out / "validation.json"), record["validation"]
    for item in (validation, submitted):
        item.pop("seconds", None)
    require(validation == submitted, "validation mismatch")
    check = subprocess.run([package.engine, "--net", result / "net.nnue", "--check", out / "eval_check.json"],
                           capture_output=True, text=True, timeout=2)
    message = (check.stdout + check.stderr).strip()
    require(check.returncode == 0 and "4 positions;" in message and "beyond max(50 cp, 5%): 0" in message
            and record["check"] == message, "engine refused the model")
    return {}


def report(package):
    raw = sys.stdin.buffer.read(1 << 20)
    request = json.loads(raw)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            response = inspect(package, request, Path(tmp))
        except (ValueError, KeyError, TypeError):
            # Only a known data rejection is a negative result. Timeouts,
            # failed processes and checker faults are never evidence.
            response = dict(Rejected=True)
        else:
            response.update(Loaded=True, Compatible=True)
    print(json.dumps(dict(Digest=digest(raw), **response)))

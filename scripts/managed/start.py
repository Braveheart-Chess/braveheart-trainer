"""One Batch entry point. The guard selects one of two embedded digests."""
import hashlib
import json
import os
import signal
from pathlib import Path
import sys
import time


def cancel(_signum, _frame):
    raise SystemExit("attempt cancelled during startup")


def start(entries, rehearsal):
    signal.signal(signal.SIGTERM, cancel)
    if len(sys.argv) != 1:
        raise SystemExit("unexpected command override")
    fixed = Path("/run/jaws-gpu/inputs.json")
    path = Path(os.environ.get("JAWS_GPU_INPUTS", fixed))
    if not path.is_absolute() or (not rehearsal and (path != fixed or os.getuid() != 65532 or os.getgid() != 65532)):
        raise SystemExit("invalid managed channel")
    deadline = time.monotonic() + 25
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 1 << 20:
        raise SystemExit("missing managed input")
    request = json.loads(path.read_bytes())
    role = "qualify" if request["Dataset"] is None else "train"
    program = Path(__file__).resolve().parent / role
    if entries[role] != request["Executable"] or entries[role] != "sha256:" + hashlib.sha256(program.read_bytes()).hexdigest():
        raise SystemExit("unapproved managed entry point")
    env = {k: os.environ[k] for k in ("AWS_BATCH_JOB_ID", "JAWS_GPU_CORRELATION",
                                      "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES") if k in os.environ}
    env["JAWS_GPU_INPUTS"] = str(path)
    os.execve(program, [str(program)], env)

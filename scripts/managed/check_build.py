"""Inspect local managed image inputs without building, running or fetching an image."""
import os
from pathlib import Path
import platform
import re
import shutil
import sys

from package_device import ROOT, check_elf, require, sha
from verify_oci import parse, verify_base


def toolkit(compiler, configured):
    require(compiler, "nvcc is missing from PATH")
    resolved = Path(compiler).resolve(strict=True)
    root = Path(configured).resolve(strict=True) if configured else resolved.parent.parent
    require(resolved.is_file() and (root / "bin/nvcc").resolve() == resolved and os.access(resolved, os.X_OK)
            and not any(c in str(root) for c in "\r\n")
            and (root / "lib64").is_dir(), "nvcc and CUDA_PATH must select the same toolkit with lib64")
    return root


def inputs(env, root=ROOT):
    if "RELEASE_TAG" in env:
        version = parse((root / ".release-please-manifest.json").read_bytes())["."]
        require(env["RELEASE_TAG"] == "v" + version, "tag differs from the source release")
    runtime = env["CUDA_RUNTIME"]
    require(re.fullmatch(r"[a-zA-Z0-9./:_-]+@sha256:[0-9a-f]{64}", runtime), "expected a pinned CUDA base")
    verify_base(Path(env["CUDA_BASE_DIR"]), runtime.split("@")[1])
    client = Path(env["TRANSFER"])
    require(sha(client) == env["TRANSFER_SHA256"], "wrong transfer client")
    check_elf(client, standalone=True)


if __name__ == "__main__":
    try:
        require((platform.system(), platform.machine()) == ("Linux", "x86_64"), "need a Linux amd64 builder")
        inputs(os.environ)
        print(toolkit(shutil.which("nvcc"), os.environ.get("CUDA_PATH")))
    except (KeyError, ValueError, OSError, TypeError) as error:
        sys.exit(f"Managed image preflight failed: {error}")

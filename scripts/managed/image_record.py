"""Check the finished release archive. This record grants no enrollment or execution."""
import os
from pathlib import Path
import re
import subprocess
import sys

from package_device import ROOT, control_digest, describe, require, sha, write
from verify_oci import hash_stream, parse, verify_archive


def read(path):
    return parse(path.read_bytes())


def verify_config(config, labels):
    spec = config["config"]
    require(config["architecture"] == "amd64" and config["os"] == "linux"
            and spec["User"] == "65532:65532" and spec["WorkingDir"] == "/work"
            and spec["Entrypoint"] == ["/opt/braveheart/bin/start"]
            and spec.get("Cmd") in (None, []) and not spec.get("Volumes")
            and not spec.get("Healthcheck") and not spec.get("OnBuild") and all(spec["Labels"].get(k) == v for k, v in labels.items()),
            "unexpected task identity, entry point or labels")


def release(out):
    stage = out / "stage"
    descriptor = stage / "descriptor.json"
    desc = read(descriptor)
    require(desc["backend"] == "cuda", "a rehearsal cannot be released")
    expected = describe(stage, rehearsal=False)
    expected["control_sha256"] = control_digest(stage / "oracle")
    require(desc == expected and desc["runtime"]["files"]["jaws-gpu-transfer"] == os.environ["TRANSFER_SHA256"],
            "stage or transfer client changed")
    revision, tag, base = (os.environ[k] for k in ("SOURCE_SHA", "RELEASE_TAG", "CUDA_RUNTIME"))
    require(re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag) and re.fullmatch("[0-9a-f]{40}", revision)
            and re.fullmatch("[a-zA-Z0-9./:_-]+@sha256:[0-9a-f]{64}", base), "unversioned release")
    require(subprocess.check_output(["git", "rev-parse", "HEAD", f"refs/tags/{tag}^{{commit}}"],
                                    cwd=ROOT, text=True).splitlines() == [revision, revision]
            and read(ROOT / ".release-please-manifest.json")["."] == tag[1:], "wrong tagged source")
    archive = out / "image.oci.tar"
    image = read(out / "build.json")["containerimage.digest"]
    cfg, config_digest = verify_archive(archive, image, Path(os.environ["CUDA_BASE_DIR"]),
                                        base.split("@")[1], stage / "runtime")
    verify_config(cfg, {"org.opencontainers.image.revision": revision,
                        "org.opencontainers.image.version": tag,
                        "io.braveheart.trainer.descriptor.sha256": sha(descriptor)})
    with archive.open("rb") as f:
        checksum = hash_stream(f)[7:]
    record = dict(format="braveheart-image-build/1", project=desc["project"], tag=tag, revision=revision,
                  platform="linux/amd64", base=base, digest=image, config=config_digest,
                  archive_sha256=checksum, descriptor_sha256=sha(descriptor), locks=desc["locks"],
                  engine=desc["runtime"]["engine"], transfer_sha256=os.environ["TRANSFER_SHA256"],
                  containerfile_sha256=sha(ROOT / "scripts/managed/Containerfile"))
    write(out / "record.json", record)
    print("Verified build", record["digest"], "record SHA-256", sha(out / "record.json"))


if __name__ == "__main__":
    release(Path(sys.argv[1]).resolve())

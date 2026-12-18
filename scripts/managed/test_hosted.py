"""Local CPU runner tests. No GPU, downloads, Docker or AWS."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import hosted
from package_device import backend
import test_image_record as fixtures


class Hosted(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        key = b"-----BEGIN PGP PUBLIC KEY BLOCK-----\nfixture"
        self.env = dict(CUDA_RUNTIME="example.invalid/runtime@sha256:" + "a" * 64,
                        BUILDKIT_IMAGE="example.invalid/builder@sha256:" + "b" * 64,
                        CUDA_VERSION="12.8.1", CUDA_REDIST_SHA256="c" * 64,
                        RECIPIENT=base64.b64encode(key).decode(),
                        RECIPIENT_SHA256=hosted.digest(key)[7:])

    def test_pins(self):
        hosted.settings(self.env)
        for name, value in [("CUDA_RUNTIME", "cuda:latest"), ("BUILDKIT_IMAGE", "other"),
                            ("CUDA_VERSION", "../12"), ("CUDA_REDIST_SHA256", "unknown"),
                            ("RECIPIENT", "wrong"), ("RECIPIENT_SHA256", "a"*64)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                hosted.settings({**self.env, name: value})

    def test_redist(self):
        manifest = {"release_label": "12.8.1"}
        for component in ("cuda_cudart", "cuda_nvcc", "cuda_nvrtc", "libcublas"):
            item = dict(relative_path=f"{component}/linux-x86_64/bundle.tar.xz", sha256="a"*64)
            manifest[component] = {"linux-x86_64": {"cuda12": item} if component == "libcublas" else item}
        self.assertEqual(len(list(hosted.archives(manifest, "12.8.1"))), 4)
        with self.assertRaisesRegex(ValueError, "wrong CUDA release"):
            list(hosted.archives(manifest, "12.8.0"))
        item["relative_path"] = "libcublas/windows/bundle.tar.xz"
        with self.assertRaisesRegex(ValueError, "wrong CUDA archive"):
            list(hosted.archives(manifest, "12.8.1"))
        with patch.object(hosted.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                hosted.fetch("../other", "a"*64, self.work/"in")
            run.assert_not_called()
            (self.work/"in").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                hosted.fetch("test.tar.xz", "a"*64, self.work/"in")

    def test_toolkit_layout(self):
        archive = self.work/"input.tar.xz"
        root = self.work/"toolkit"
        root.mkdir()
        for name in ("bundle/lib/stubs/libcuda.so", "bundle/../out"):
            with tarfile.open(archive, "w:xz") as t:
                for path in ("bundle/lib/unused.a", name):
                    header = tarfile.TarInfo(path)
                    header.size = 4
                    t.addfile(header, io.BytesIO(b"data"))
            if ".." in name:
                with self.assertRaises(ValueError):
                    hosted.install_archive(archive, root)
            else:
                hosted.install_archive(archive, root)
                self.assertEqual((root/"lib/stubs/libcuda.so").read_bytes(), b"data")
                self.assertFalse((root/"lib/unused.a").exists())

    def test_base_from_local_layout(self):
        fixture = fixtures.ArchiveTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        archive, _, original, pin, _ = fixture.build()
        blobs = self.work/"layout/blobs/sha256"
        blobs.mkdir(parents=True)
        (blobs/pin[7:]).write_bytes((original/"manifest.json").read_bytes())
        with tarfile.open(archive) as t:
            for member in t:
                if member.name.startswith("blobs/sha256/"):
                    (blobs/Path(member.name).name).write_bytes(t.extractfile(member).read())
        hosted.stage_base(self.work, "test@" + pin)
        self.assertEqual((self.work/"config.json").read_bytes(), (original/"config.json").read_bytes())
        layer = json.loads((original/"manifest.json").read_bytes())["layers"][0]
        (blobs/layer["digest"][7:]).write_bytes(b"substituted")
        with self.assertRaisesRegex(ValueError, "runtime layer mismatch"):
            hosted.stage_base(self.work, "test@" + pin)

    def test_probe_only(self):
        with patch.dict(os.environ, {"TRAINER_CPU_BUILD": "1", "CUDA_PATH": "/toolkit"}, clear=True), \
                patch("package_device.subprocess.check_output", return_value="cuda\n") as run:
            self.assertEqual(backend("trainer", cuda=True), "cuda")
            self.assertEqual(run.call_args.kwargs["env"]["LD_LIBRARY_PATH"], "/toolkit/probe:/toolkit/lib64")
            backend("control")
            self.assertIsNone(run.call_args.kwargs["env"])
        recipe = (hosted.ROOT/"scripts/managed/Containerfile").read_text()
        self.assertIn("RUN --mount=type=secret,id=driver", recipe)
        self.assertNotIn("ENV LD_LIBRARY_PATH", recipe)

    def test_encrypt_and_recover_only_review_files(self):
        private = self.work/"private"
        private.mkdir(mode=0o700)
        self.addCleanup(subprocess.run, ["gpgconf", "--homedir", private, "--kill", "gpg-agent"], check=False)
        def gpg(*args):
            return subprocess.check_output(["gpg", "--homedir", private, "--batch", "--no-options",
                                            "--no-auto-key-locate", *args], stderr=subprocess.PIPE)
        gpg("--pinentry-mode", "loopback", "--passphrase", "", "--quick-generate-key",
            "Offline fixture <test@example.invalid>", "rsa2048", "encr", "1d")
        (self.work/"review.asc").write_bytes(gpg("--armor", "--export"))
        paths = ["out/stage/runtime/task", "out/stage/runtime/input", "out/build.json", "out/image.oci.tar", "out/stage/descriptor.json",
                 "out/record.json", "base/manifest.json", "base/config.json", "hosted.json"]
        for name in [*paths, "out/cuda/stubs/libcuda.so", "unrelated"]:
            path = self.work/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"private fixture contents")
        (self.work/"out/stage/runtime/task").chmod(0o555)
        (self.work/"out/stage/runtime/input").chmod(0o444)
        dest = self.work/"encrypted"
        hosted.encrypt(self.work, dest)
        self.assertNotIn(b"private fixture contents", dest.read_bytes())
        plain = self.work/"plain.tar"
        plain.write_bytes(gpg("--decrypt", dest))
        recovered = self.work/"recovered"
        hosted.unpack(plain, recovered)
        self.assertEqual((recovered/"stage/runtime/task").stat().st_mode & 0o777, 0o555)
        self.assertEqual((recovered/"stage/runtime/input").stat().st_mode & 0o777, 0o444)
        with tarfile.open(plain) as tar:
            self.assertEqual({m.name for m in tar if m.isfile()}, {p.removeprefix("out/") for p in paths})
        with self.assertRaises(FileExistsError):
            hosted.encrypt(self.work, dest)

    def test_refuse_unsafe_return(self):
        archive = self.work/"bad.tar"
        for i, name in enumerate(("../escape", "duplicate", "link", "stage/runtime/task")):
            with tarfile.open(archive, "w") as tar:
                item = tarfile.TarInfo(name)
                if name == "link":
                    item.type = tarfile.SYMTYPE
                    item.linkname = "other"
                tar.addfile(item)
                if name == "duplicate":
                    tar.addfile(item)
            with self.subTest(name=name), self.assertRaises(ValueError):
                hosted.unpack(archive, self.work/str(i))

    def test_tag_preflight(self):
        env = dict(self.env, RUNNER_TEMP=str(self.work), SOURCE_SHA="a"*40,
                   RELEASE_TAG="v"+json.loads((hosted.ROOT/".release-please-manifest.json").read_bytes())["."])
        refs = env["SOURCE_SHA"] + "\n" + env["SOURCE_SHA"]
        with patch.object(hosted.platform, "system", return_value="Linux"), \
                patch.object(hosted.platform, "machine", return_value="x86_64"), \
                patch.object(hosted.shutil, "disk_usage") as disk, patch.object(hosted, "output") as git:
            disk.return_value.free = 16 * 2**30
            git.side_effect = [refs, ""]
            self.assertEqual(hosted.preflight(env), hosted.settings(env))
            for responses in ([refs, "M source"], ["b"*40+"\n"+env["SOURCE_SHA"]]):
                git.side_effect = responses
                with self.assertRaisesRegex(ValueError, "clean release"):
                    hosted.preflight(env)
            with self.assertRaisesRegex(ValueError, "clean release"):
                hosted.preflight(dict(env, RELEASE_TAG="main"))
            git.side_effect = [refs, ""]
            disk.return_value.free = 0
            with self.assertRaisesRegex(ValueError, "free"):
                hosted.preflight(env)

    def test_return_verifier(self):
        for name in ("base", "stage"):
            (self.work/name).mkdir()
        for name in ("build.json", "image.oci.tar", "record.json"):
            (self.work/name).write_bytes(b"fixture")
        (self.work/"stage/descriptor.json").write_bytes(b'{"backend":"cpu-reference"}')
        receipt = self.work/"hosted.json"
        hosted.write(receipt, dict(format="braveheart-hosted-build/1",
                     record_sha256=hosted.checksum(self.work/"record.json"),
                     build_sha256=hosted.checksum(self.work/"build.json"),
                     cuda=self.env["CUDA_VERSION"], redist_sha256=self.env["CUDA_REDIST_SHA256"],
                     buildkit=self.env["BUILDKIT_IMAGE"], gpu_tested=False, publication_authorized=False))
        env = dict(self.env, RECEIPT_SHA256=hosted.checksum(receipt), PATH=os.environ["PATH"],
                   RELEASE_TAG="v0.0.1", SOURCE_SHA="a"*40)
        with self.assertRaisesRegex(ValueError, "wrong protected receipt"):
            hosted.verify(self.work, dict(env, RECEIPT_SHA256="0"*64))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            hosted.verify(self.work, dict(env, CUDA_VERSION="0.0.1"))
        # Run the real release reader. Even internally consistent outer hashes
        # cannot make a CPU reference eligible for release.
        result = subprocess.run([sys.executable, "-B", "scripts/managed/hosted.py", "verify", self.work],
                                cwd=hosted.ROOT, env=env, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"a rehearsal cannot be released", result.stderr)
        (self.work/"stage/other").symlink_to(receipt)
        with self.assertRaisesRegex(ValueError, "unsafe bundle member"):
            hosted.verify(self.work, env)

    def test_shell_routes_stub_only_to_cuda_and_probe(self):
        # Record the real shared build script at its compiler and BuildKit
        # boundaries. There is no actual compiler or image exporter in this test.
        tools = self.work/"tools"
        tools.mkdir()
        def tool(name, body):
            path = tools/name
            path.write_text("#!/bin/bash\nset -eu\n"+body+"\n")
            path.chmod(0o700)
        tool("git", 'if [[ $1 == rev-parse ]]; then echo "$SOURCE_SHA"; fi')
        tool("cargo", 'echo "${LIBRARY_PATH-empty} $*" >> "$CAPTURE"; mkdir -p "$6/release"')
        tool("python3", """
case "$2" in
  */check_build.py) echo "$CUDA_PATH" ;;
  */package_device.py) mkdir -p "$4/runtime"; echo fixture > "$4/descriptor.json" ;;
  */image_record.py) echo readback >> "$CAPTURE" ;;
  *) exit 1 ;;
esac""")
        tool("docker", 'echo "$*" >> "$CAPTURE"; test ! -e "${!#}/runtime/libcuda.so.1"')
        if not shutil.which("sha256sum"):
            tool("sha256sum", 'exec shasum -a 256 "$@"')
        root = self.work/"toolkit"
        stub = root/"lib64/stubs/libcuda.so"
        stub.parent.mkdir(parents=True)
        stub.write_bytes(b"synthetic link input")
        (root/"probe").mkdir()
        probe = root/"probe/libcuda.so.1"
        probe.symlink_to(stub)
        (self.work/"layout").mkdir()
        client = self.work/"client"
        client.write_bytes(b"synthetic client")
        capture = self.work/"calls"
        env = dict(PATH=str(tools)+":"+os.environ["PATH"], CAPTURE=str(capture), SOURCE_SHA="a"*40,
                   RELEASE_TAG="v0.0.1", TRANSFER=str(client), TRANSFER_SHA256=hosted.checksum(client),
                   CUDA_RUNTIME=self.env["CUDA_RUNTIME"], CUDA_PATH=str(root), CUDA_BASE_DIR=str(self.work),
                   TRAINER_CPU_BUILD="1")
        def build(name):
            return subprocess.run(["bash","ci/build-managed-image.sh",self.work/name], env=env,
                                  cwd=hosted.ROOT, capture_output=True)
        result = build("hosted")
        self.assertEqual(result.returncode, 0, result.stderr)
        cpu, cuda, evaluator, docker, last = capture.read_text().splitlines()
        self.assertTrue(cpu.startswith("empty ") and evaluator.startswith("empty "))
        self.assertIn(str(stub.parent), cuda)
        self.assertIn("--features cuda", cuda)
        self.assertIn("--secret id=driver,src=" + str(probe), docker)
        self.assertIn("oci-layout://" + str(self.work/"layout") + "@sha256:", docker)
        self.assertIn("--network none", docker)
        self.assertEqual(last, "readback")
        capture.unlink()
        probe.unlink()
        self.assertNotEqual(build("refused").returncode, 0)
        self.assertFalse(capture.exists())
        del env["TRAINER_CPU_BUILD"]
        self.assertEqual(build("private").returncode, 0)
        self.assertNotIn("--secret", capture.read_text())
        self.assertIn(self.env["CUDA_RUNTIME"], capture.read_text())

    def test_workflow_boundary(self):
        workflow = (hosted.ROOT/".github/workflows/hosted-cuda.yml").read_text()
        for expected in ("workflow_dispatch:", "ubuntu-24.04", "github.ref_protected", "environment: cuda-build",
                         "contents: read", "persist-credentials: false", "retention-days: 1"):
            self.assertIn(expected, workflow)
        for forbidden in ("id-token:", "secrets.", "pull_request:", "push:", "self-hosted", "aws-actions/"):
            self.assertNotIn(forbidden, workflow)
        self.assertEqual([line.strip() for line in workflow.splitlines() if line.strip().startswith("path:")],
                         ["path: ${{ runner.temp }}/trainer-cuda.tar.gpg"])


if __name__ == "__main__":
    unittest.main()

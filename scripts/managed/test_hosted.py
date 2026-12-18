"""Local CPU runner tests. No GPU, downloads, Docker or AWS."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import hosted
from package_device import backend
import test_image_record as fixtures


LIBRARIES = ["libcuda.so.1", "libcublas.so.12", "libnvrtc.so.12"]


class Hosted(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        key = b"-----BEGIN PGP PUBLIC KEY BLOCK-----\nfixture"
        self.env = dict(GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="2", CUDA_RUNTIME="example.invalid/runtime@sha256:" + "a" * 64,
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

    def test_prepare_pinned_components(self):
        from check_build import toolkit
        manifest = {"release_label": self.env["CUDA_VERSION"]}
        downloads = {}
        for name, paths in {
            "cuda_cudart": ["lib/stubs/libcuda.so", "lib/libcudart.so"],
            "cuda_nvcc": ["bin/nvcc", "bin/unrelated"],
            "cuda_nvrtc": ["lib/libnvrtc.so"],
            "libcublas": ["lib/libcublas.so"],
        }.items():
            path = f"{name}/linux-x86_64/toolkit.tar.xz"
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w:xz") as tar:
                for file in paths:
                    item = tarfile.TarInfo("bundle/" + file)
                    item.mode = 0o755 if file.startswith("bin/") else 0o644
                    item.size = 4
                    tar.addfile(item, io.BytesIO(b"test"))
            downloads[hosted.REDIST + path] = data = stream.getvalue()
            manifest[name] = {"linux-x86_64": dict(relative_path=path, sha256=hosted.digest(data)[7:])}
        downloads[hosted.REDIST + "redistrib_12.8.1.json"] = raw = json.dumps(manifest).encode()
        env = dict(self.env, CUDA_REDIST_SHA256=hosted.digest(raw)[7:])

        def transport(cmd, **kwargs):
            if cmd[0] == "gpg":
                return
            self.assertEqual(cmd[0], "curl")
            self.assertEqual(cmd[cmd.index("--proto-redir")+1], "=https")
            cmd[-2].write_bytes(downloads.pop(cmd[-1]))

        with patch.object(hosted, "preflight", return_value=b"fixture"), \
                patch.object(hosted, "output", return_value="Library soname: [libcuda.so.1]"), \
                patch.object(hosted.subprocess, "run", side_effect=transport):
            hosted.prepare(self.work, env)
        self.assertFalse(downloads)
        root = self.work/"toolkit"
        self.assertEqual(toolkit(root/"probe/bin/nvcc", root), root)
        self.assertEqual([item.name for item in (root/"probe/bin").iterdir()], ["nvcc"])
        self.assertTrue((root/"probe/libcuda.so.1").samefile(root/"lib64/stubs/libcuda.so"))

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

    def local_layout(self, stub=False):
        fixture = fixtures.ArchiveTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        if stub:
            fixture.tar = lambda items: fixtures.ArchiveTest.tar(
                [("usr/local/cuda/lib64/stubs/libcuda.so", b"stub")] if items == [("base", b"base")] else items)
        archive, _, original, pin, _ = fixture.build()
        blobs = self.work/"layout/blobs/sha256"
        blobs.mkdir(parents=True)
        (blobs/pin[7:]).write_bytes((original/"manifest.json").read_bytes())
        with tarfile.open(archive) as t:
            for member in t:
                if member.name.startswith("blobs/sha256/"):
                    (blobs/Path(member.name).name).write_bytes(t.extractfile(member).read())
        return original, pin, blobs

    def test_base_from_local_layout(self):
        original, pin, blobs = self.local_layout()
        hosted.stage_base(self.work, "test@" + pin)
        self.assertEqual((self.work/"config.json").read_bytes(), (original/"config.json").read_bytes())
        layer = json.loads((original/"manifest.json").read_bytes())["layers"][0]
        (blobs/layer["digest"][7:]).write_bytes(b"substituted")
        with self.assertRaisesRegex(ValueError, "runtime layer mismatch"):
            hosted.stage_base(self.work, "test@" + pin)

    def test_reject_driver_stub_in_runtime_base(self):
        _, pin, _ = self.local_layout(stub=True)
        with self.assertRaisesRegex(ValueError, "stub in runtime"):
            hosted.stage_base(self.work, "test@" + pin)

    def test_driver_links(self):
        libs = LIBRARIES
        dynamic = "".join(f"  (NEEDED) Shared library: [{lib}]\n" for lib in libs)
        with patch.object(hosted, "output", return_value=dynamic):
            self.assertEqual(hosted.check_cuda_links("trainer"), sorted(libs))
        for text in [dynamic + " (RUNPATH) [/tmp]", dynamic + " (RPATH) [/tmp]",
                     dynamic + " (NEEDED) [/tmp/other.so]", *(dynamic.replace(lib, "other") for lib in libs)]:
            with patch.object(hosted, "output", return_value=text), self.assertRaises(ValueError):
                hosted.check_cuda_links("trainer")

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
        key = self.work/"review.asc"
        key.write_bytes(gpg("--armor", "--export"))
        paths = ["out/stage/runtime/task", "out/stage/runtime/input", "out/build.json", "out/image.oci.tar",
                 "out/stage/descriptor.json", "out/stage/oracle/log", "out/record.json",
                 "base/manifest.json", "base/config.json", "hosted.json"]
        for name in [*paths[:-1], "toolkit/probe/libcuda.so.1", "unrelated"]:
            path = self.work/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"private fixture contents")
        (self.work/"out/stage/runtime/task").chmod(0o555)
        (self.work/"out/stage/runtime/input").chmod(0o444)
        env = dict(self.env, RUNNER_TEMP=str(self.work), SOURCE_SHA="1"*40, RELEASE_TAG="v0.0.1",
                   RECIPIENT_SHA256=hosted.checksum(key), PATH=os.environ["PATH"])
        env["CUDA_RUNTIME"] = "test.invalid/base@sha256:" + hosted.checksum(self.work/"base/manifest.json")
        record = dict(revision=env["SOURCE_SHA"], tag=env["RELEASE_TAG"], base=env["CUDA_RUNTIME"],
                      transfer_sha256=hosted.TRANSFER_SHA256, archive_sha256=hosted.checksum(self.work/"out/image.oci.tar"),
                      descriptor_sha256=hosted.checksum(self.work/"out/stage/descriptor.json"))
        (self.work/"out/record.json").write_text(json.dumps(record))
        with patch.object(hosted, "check_source"), patch.object(hosted, "check_cuda_links", return_value=LIBRARIES), \
                patch.object(hosted, "output", return_value="fixture"), patch("builtins.print"):
            hosted.seal(self.work, env)
        dest = self.work/"trainer-cuda.tar.gpg"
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

        # Exercise the handoff as a unit, substituting only the source and
        # record reconstruction here. The real reader rejects CPU input below.
        env["RECEIPT_SHA256"] = hosted.checksum(self.work/"hosted.json")
        def replay(cmd, **kwargs):
            shutil.copyfile(self.work/"out/record.json", cmd[-1]/"record.json")
        with patch.object(hosted, "check_source"), patch("builtins.print"), \
                patch.object(hosted.subprocess, "run", side_effect=replay) as reader:
            hosted.verify(recovered, env)
            for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "RECIPIENT_SHA256", "SOURCE_SHA"):
                with self.subTest(field=key), self.assertRaisesRegex(ValueError, "settings differ"):
                    hosted.verify(recovered, {**env, key:"3"*len(env[key])})
            for name in ("stage/oracle/log", "base/config.json", "build.json", "stage/unexpected"):
                path = recovered/name
                old = path.read_bytes() if path.exists() else None
                path.write_bytes(b"changed")
                with self.subTest(path=name), self.assertRaisesRegex(ValueError, "files differ"):
                    hosted.verify(recovered, env)
                if old is None:
                    path.unlink()
                else:
                    path.write_bytes(old)
            reader.assert_called_once()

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
        for name in ("config.json", "manifest.json"):
            (self.work/"base"/name).write_bytes(b"fixture")
        env = dict(self.env, PATH=os.environ["PATH"], RELEASE_TAG="v0.0.1", SOURCE_SHA="a"*40)
        hosted.write(receipt, dict(format="braveheart-hosted-build/1", identity=hosted.build_identity(env),
                      files=hosted.inventory(self.work, self.work/"base"), libraries=LIBRARIES,
                      driver_stub_sha256="a"*64, rust="fixture", buildx="fixture",
                      gpu_tested=False, publication_authorized=False))
        env["RECEIPT_SHA256"] = hosted.checksum(receipt)
        with self.assertRaisesRegex(ValueError, "wrong protected receipt"):
            hosted.verify(self.work, dict(env, RECEIPT_SHA256="0"*64))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            hosted.verify(self.work, dict(env, CUDA_VERSION="0.0.1"))
        # Run the real release reader. Even internally consistent outer hashes
        # cannot make a CPU reference eligible for release.
        with patch.object(hosted, "check_source"), self.assertRaises(subprocess.CalledProcessError) as exc:
            hosted.verify(self.work, env)
        self.assertIn(b"a rehearsal cannot be released", exc.exception.stderr)
        (self.work/"stage/other").symlink_to(receipt)
        with self.assertRaisesRegex(ValueError, "unsafe bundle member"):
            hosted.verify(self.work, env)

    def test_workflow_commands(self):
        # Execute the workflow's actual shell fragments with recording adapters.
        text = (hosted.ROOT/".github/workflows/hosted-cuda.yml").read_text()
        def script(label):
            step = text.split("- name: " + label, 1)[1].split("\n      - ", 1)[0]
            return textwrap.dedent(step.split("run: |\n", 1)[1])

        tools = self.work/"tools"
        tools.mkdir()
        def tool(name, body):
            path = tools/name
            path.write_text("#!/bin/bash\nset -eu\n"+body+"\n")
            path.chmod(0o700)
        # Only local shell utilities are real. GitHub and build tools record calls.
        for name in ("jq", "bash", "env"):
            (tools/name).symlink_to(shutil.which(name))
        tool("gh", 'echo "$RELEASE_JSON"')
        tool("rustup", 'echo "rustup $*" >> "$RUNNER_TEMP/trace"')
        tool("cargo", 'echo "cargo $*" >> "$RUNNER_TEMP/trace"')
        tool("git", """
case "$1" in
  clone) mkdir "${!#}" ;;
  rev-parse) echo d6308c74e948076b36ca21036ad8bb3749b84fbf ;;
  *) exit 1 ;;
esac
""")
        tool("go", 'test "$GOTOOLCHAIN $GOOS $GOARCH" = "go1.27.5 linux amd64"; echo -n client > "$TRANSFER"')
        tool("sha256sum", 'exec shasum -a 256 -c')
        tool("skopeo", 'echo "skopeo $*" >> "$RUNNER_TEMP/trace"')
        tool("docker", 'echo "docker $*" >> "$RUNNER_TEMP/trace"')
        tool("python3", """
test -z "${GH_TOKEN-}${AWS_ACCESS_KEY_ID-}${ACTIONS_ID_TOKEN_REQUEST_URL-}"
test "$GITHUB_RUN_ID.$GITHUB_RUN_ATTEMPT" = 123.2
echo "python $3" >> "$RUNNER_TEMP/trace"
if [[ $3 == client-pin ]]; then echo -n client | shasum -a 256 | cut -d' ' -f1; fi
""")
        for name in ("mkdir", "dirname", "mktemp", "tr", "shasum", "cut"):
            (tools/name).symlink_to(shutil.which(name))
        env = dict(self.env, PATH=str(tools), HOME=str(self.work), RUNNER_TEMP=str(self.work),
                   GITHUB_REPOSITORY="Braveheart-Chess/braveheart-trainer", GITHUB_REF_NAME="v0.0.1",
                   RELEASE_TAG="v0.0.1", SOURCE_SHA="a"*40, GH_TOKEN="fixture",
                   AWS_ACCESS_KEY_ID="fixture", ACTIONS_ID_TOKEN_REQUEST_URL="fixture")
        release = dict(tagName=env["RELEASE_TAG"], isDraft=False, isPrerelease=False, publishedAt="2026-01-01T00:00:00Z")
        for changes in ({}, {"isDraft":True}, {"isPrerelease":True}, {"publishedAt":None}, {"tagName":"v0.0.2"}):
            result = subprocess.run(["bash","-c",script("Require a published stable release")],
                                    env=dict(env, RELEASE_JSON=json.dumps({**release,**changes})), capture_output=True)
            self.assertEqual(result.returncode == 0, not changes, result.stderr)
        # Stop at the shared build entry. The next test covers its full command sequence.
        result = subprocess.run(["bash","-c",script("Build and seal a private review bundle")],
                                cwd=hosted.ROOT,env=env,capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        trace = (self.work/"trace").read_text()
        self.assertIn("python prepare", trace)
        self.assertEqual(trace.count("cargo fetch --locked"), 2)
        self.assertIn("--preserve-digests docker://"+env["CUDA_RUNTIME"], trace)
        self.assertIn("--driver-opt image="+env["BUILDKIT_IMAGE"], trace)
        self.assertIn("docker buildx rm trainer-", trace)
        self.assertNotIn("python seal", trace)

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

"""Local controls for the managed image build. No GPU or registry needed."""
import gzip
import io
import json
import struct
import tarfile
from pathlib import Path
import tempfile
import unittest

from check_build import inputs, toolkit
from image_record import release, verify_config
from verify_oci import OCI, digest, parse, verify_archive, verify_base


class BuildRecord(unittest.TestCase):
    def setUp(self):
        self.labels = {"org.opencontainers.image.revision": "a" * 40,
                       "org.opencontainers.image.version": "v0.0.1",
                       "io.braveheart.trainer.descriptor.sha256": "b" * 64}
        self.spec = {"User": "65532:65532", "WorkingDir": "/work",
                     "Entrypoint": ["/opt/braveheart/bin/start"], "Labels": self.labels}
        self.config = dict(os="linux", architecture="amd64", config=self.spec)

    def test_task(self):
        verify_config(self.config, self.labels)
        for key, value in [("User", "root"), ("WorkingDir", "/"), ("Entrypoint", ["/bin/sh"]),
                           ("Cmd", ["train"]), ("Volumes", {"/work": {}}), ("OnBuild", ["run"]),
                           ("Healthcheck", {"Test": ["CMD", "sh"]}),
                           ("Labels", {}), ("Labels", dict(self.labels, **{"org.opencontainers.image.version": "v2"}))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_config(dict(self.config, config={**self.spec, key: value}), self.labels)
        with self.assertRaises(ValueError):
            verify_config(dict(self.config, architecture="arm64"), self.labels)

    def test_rehearsal_cannot_make_a_release_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "stage").mkdir()
            (work / "stage/descriptor.json").write_text('{"backend":"cpu-reference"}')
            with self.assertRaisesRegex(ValueError, "rehearsal cannot be released"):
                release(work)
            self.assertFalse((work / "record.json").exists())


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.runtime = self.work / "runtime"
        self.runtime.mkdir()
        self.file = self.runtime / "trainer"
        self.file.write_bytes(b"approved")
        self.file.chmod(0o555)
        self.archive = self.work / "image.tar"

    @staticmethod
    def tar(entries):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as tar:
            for name, data in entries:
                item = tarfile.TarInfo(name)
                if data is None:
                    item.type = tarfile.SYMTYPE
                    item.linkname = "/host"
                    tar.addfile(item)
                else:
                    item.mode = 0o555
                    item.size = len(data)
                    tar.addfile(item, io.BytesIO(data))
        return stream.getvalue()

    def build(self, change=""):
        # Recompute the outer hashes even when the payload has been substituted.
        blobs = {}

        def blob(kind, data):
            raw = data if isinstance(data, bytes) else json.dumps(data).encode()
            blobs["blobs/sha256/" + digest(raw)[7:]] = raw
            return dict(digest=digest(raw), mediaType=OCI + kind, size=len(raw))

        original = self.tar([("base", b"base")])
        cfg = dict(os="linux", architecture="amd64", config={"Env": ["PATH=/usr/bin"]},
                   rootfs=dict(type="layers", diff_ids=[digest(original)]))
        base = blob("layer.v1.tar", original)
        cfg_bytes = json.dumps(cfg).encode()
        manifest = dict(schemaVersion=2, mediaType=OCI + "manifest.v1+json",
                        config=blob("config.v1+json", cfg_bytes), layers=[base])
        raw = json.dumps(manifest).encode()
        (self.work / "manifest.json").write_bytes(raw)
        (self.work / "config.json").write_bytes(cfg_bytes)
        name = "opt/braveheart/trainer"
        items = [(name, b"approved")]
        if change == "extra":
            items.append(("opt/braveheart/other", b"other"))
        if change == "duplicate":
            items += items
        if change == "substitution":
            items = [(name, b"replaced")]
        if change == "link":
            items = [(name, None)]
        if change == "traversal":
            items = [("../trainer", b"approved")]
        if change == "base":
            base = blob("layer.v1.tar", self.tar([("base", b"other")]))
        if change == "env":
            cfg["config"]["Env"].append("LD_PRELOAD=other")
        if change == "alias":
            cfg["config"]["entrypoint"] = ["/bin/other"]
        payload = self.tar(items) if change != "missing" else self.tar([])
        extra = self.tar([])
        layers = [base, blob("layer.v1.tar+gzip", gzip.compress(payload)), blob("layer.v1.tar", extra)]
        cfg["rootfs"]["diff_ids"] += [digest(original if change == "diff" else payload), digest(extra)]
        image = blob("manifest.v1+json", dict(manifest, config=blob("config.v1+json", cfg), layers=layers))
        if change == "corrupt":
            blobs["blobs/sha256/" + base["digest"][7:]] = bytes(len(original))
        blobs["index.json"] = json.dumps(dict(schemaVersion=2, manifests=[image])).encode()
        blobs["oci-layout"] = b'{"imageLayoutVersion":"1.0.0"}'
        self.archive.write_bytes(self.tar(blobs.items()))
        return self.archive, image["digest"], self.work, digest(raw), self.runtime

    def test_toolkit_uses_the_compiler_on_path(self):
        root = self.work / "cuda"
        compiler = root / "bin/nvcc"
        compiler.parent.mkdir(parents=True)
        compiler.touch(mode=0o755)
        alias = self.work / "nvcc"
        alias.symlink_to(compiler)
        with self.assertRaises(ValueError):
            toolkit(None, root)
        with self.assertRaises(ValueError):
            toolkit(alias, None)
        (root / "lib64").mkdir()
        self.assertEqual(toolkit(alias, None), root.resolve())
        self.assertEqual(toolkit(alias, root), root.resolve())
        with self.assertRaises(ValueError):
            toolkit(alias, self.work)
        compiler.chmod(0o644)
        with self.assertRaises(ValueError):
            toolkit(alias, root)

    @staticmethod
    def elf(machine=62, kind=2, flags=5, segment=1):
        header = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01", kind, machine, 1,
                             0x400078, 64, 0, 0, 64, 56, 1, 0, 0, 0)
        load = struct.pack("<IIQQQQQQ", segment, flags, 0, 0x400000, 0, 121, 121, 4096)
        return header + load + b"\xc3"

    def test_reject_unsafe_build_inputs_before_compiling(self):
        _, _, directory, pin, _ = self.build()
        client = directory / "client"
        client.write_bytes(self.elf())
        env = dict(CUDA_RUNTIME="base@" + pin, CUDA_BASE_DIR=directory,
                   TRANSFER=client, TRANSFER_SHA256=digest(client.read_bytes())[7:])
        (directory / ".release-please-manifest.json").write_text('{".":"0.1.0"}')
        inputs(dict(env, RELEASE_TAG="v0.1.0"), directory)
        with self.assertRaisesRegex(ValueError, "source release"):
            inputs(dict(env, RELEASE_TAG="v0.1.1"), directory)
        for field, value in (("CUDA_RUNTIME", "base:latest"), ("TRANSFER_SHA256", "a" * 64)):
            with self.assertRaises(ValueError):
                inputs({**env, field: value})
        for payload in (self.elf()[:20], self.elf()[:-1], self.elf(machine=183), self.elf(kind=1),
                        self.elf(flags=4), self.elf(segment=3)):
            client.write_bytes(payload)
            with self.assertRaises(ValueError):
                inputs(dict(env, TRANSFER_SHA256=digest(payload)[7:]))

    def test_inherited_settings(self):
        _, _, directory, _, _ = self.build()
        original = json.loads((directory / "config.json").read_bytes())
        manifest = json.loads((directory / "manifest.json").read_bytes())
        for overrides in (dict(OnBuild=["RUN false"]), dict(Volumes={"/work": {}}),
                          dict(Healthcheck={"Test": ["CMD", "false"]}), dict(Env=[]),
                          dict(Env=["PATH=/usr/bin", "PATH=/tmp"]), dict(Env=["PATH=.:/usr/bin"]),
                          dict(Env=["PATH=/usr/bin", "LD_PRELOAD=other"]), dict(onbuild=["RUN false"]),
                          dict(Shell=["/bin/other"])):
            raw = json.dumps(dict(original, config={**original["config"], **overrides})).encode()
            (directory / "config.json").write_bytes(raw)
            manifest["config"].update(size=len(raw), digest=digest(raw))
            meta = json.dumps(manifest).encode()
            (directory / "manifest.json").write_bytes(meta)
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                verify_base(directory, digest(meta))

    def test_invalid_base_descriptors(self):
        for part, key, value in (("config", "urls", ["https://example.invalid"]), ("config", "data", "AA=="),
                                 ("manifest", "artifactType", "other"), ("layer", "size", True),
                                 ("layer", "mediaType", "unknown"), ("layer", "digest", "sha256:" + "a" * 64)):
            self.build()
            path = self.work / "manifest.json"
            obj = json.loads(path.read_bytes())
            {"config": obj["config"], "manifest": obj, "layer": obj["layers"][0]}[part][key] = value
            path.write_text(json.dumps(obj))
            with self.subTest(part=part, key=key), self.assertRaises(ValueError):
                verify_base(self.work, digest(path.read_bytes()))

    def test_verified_base_and_gzip_runtime(self):
        args = self.build()
        cfg, _ = verify_archive(*args)
        self.assertEqual(cfg["architecture"], "amd64")
        self.file.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "mode changed"):
            verify_archive(*args)

    def test_rehashed_changes_are_refused(self):
        for change in ("substitution", "extra", "duplicate", "link", "traversal", "base", "diff",
                       "missing", "corrupt", "env", "alias"):
            args = self.build(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_archive(*args)

    def test_duplicate_metadata_and_wrong_pins(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            parse(b'{"config": {}, "config": {}}')
        args = list(self.build())
        for i in (1, 3):
            changed = args.copy()
            changed[i] = "sha256:" + "a" * 64
            with self.assertRaises(ValueError):
                verify_archive(*changed)


if __name__ == "__main__":
    unittest.main()

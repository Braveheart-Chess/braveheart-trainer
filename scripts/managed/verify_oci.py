"""Verify a single-platform Buildx archive against the reviewed base and runtime."""
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
import tempfile

from package_device import require, sha


OCI = "application/vnd.oci.image."
LAYER = OCI + "layer.v1.tar"


def parse(raw):
    def distinct(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON field")
        return obj
    return json.loads(raw, object_pairs_hook=distinct)


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def hash_stream(stream, dest=None, limit=None):
    h = hashlib.sha256()
    length = 0
    for block in iter(lambda: stream.read(1 << 20), b""):
        length += len(block)
        require(limit is None or length <= limit, "oversized layer")
        h.update(block)
        if dest is not None:
            dest.write(block)
    return "sha256:" + h.hexdigest()


def blob(archive, spec, types):
    require(spec["mediaType"] in types and "urls" not in spec and "data" not in spec
            and re.fullmatch("sha256:[0-9a-f]{64}", spec["digest"]), "unexpected blob descriptor")
    member = archive.getmember("blobs/sha256/" + spec["digest"][7:])
    require(member.isfile() and member.size == spec["size"] > 0, "bad blob size")
    stream = archive.extractfile(member)
    require(hash_stream(stream) == spec["digest"], "blob digest mismatch")
    stream.seek(0)
    return stream


def metadata(archive, name):
    member = archive.getmember(name)
    require(member.isfile() and member.size <= 1 << 20, "bad OCI metadata")
    return parse(archive.extractfile(member).read())


def check_layer(stream, kind, diff_id, runtime):
    # The only non-empty change over the reviewed base must be COPY runtime/.
    # Never extract tar members to the host. Allow empty BuildKit RUN layers.
    files = {"opt/braveheart/" + p.relative_to(runtime).as_posix(): p
             for p in runtime.rglob("*") if p.is_file()}
    directories = {str(parent) for name in files for parent in Path(name).parents if str(parent) != "."}
    limit = sum(path.stat().st_size for path in files.values()) + (1 << 20)
    seen = set()
    with tempfile.TemporaryFile() as raw:
        source = gzip.GzipFile(fileobj=stream, mode="rb") if kind == LAYER + "+gzip" else stream
        require(hash_stream(source, raw, limit) == diff_id, "wrong uncompressed layer digest")
        raw.seek(0)
        with tarfile.open(fileobj=raw, mode="r:") as layer:
            for member in layer:
                name = member.name
                require(name not in seen and member.uid == member.gid == 0
                        and not any("xattr" in key.lower() for key in member.pax_headers),
                        "duplicate path, unsafe owner or extended attributes")
                seen.add(name)
                if member.isdir():
                    require(name in directories and member.mode == 0o755, "unexpected directory")
                    continue
                require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and name in files,
                        "unexpected runtime path or link")
                staged = files[name]
                require(member.size == staged.stat().st_size and member.mode == (staged.stat().st_mode & 0o7777)
                        and member.mode in (0o444, 0o555)
                        and hash_stream(layer.extractfile(member)) == "sha256:" + sha(staged),
                        "runtime payload or mode changed")
            raw.seek(layer.offset)
            require(not any(raw.read()), "trailing layer data")
    require(not seen or files.keys() <= seen, "missing runtime files")
    return bool(seen)


def verify_archive(path, expected, base_dir, base_digest, runtime):
    base_raw = (base_dir / "manifest.json").read_bytes()
    require(digest(base_raw) == base_digest, "wrong base image")
    base = parse(base_raw)
    original = (base_dir / "config.json").read_bytes()
    require(base["schemaVersion"] == 2 and base["mediaType"] == OCI + "manifest.v1+json"
            and base["config"]["mediaType"] == OCI + "config.v1+json"
            and base["config"]["size"] == len(original) and base["config"]["digest"] == digest(original),
            "wrong base config")
    original = parse(original)
    n = len(base["layers"])
    require(n and original["os"] == "linux" and original["architecture"] == "amd64"
            and original["rootfs"]["type"] == "layers" and len(original["rootfs"]["diff_ids"]) == n
            and not original["config"].get("OnBuild"), "unsupported base")
    with tarfile.open(path, mode="r:") as archive:
        members = archive.getmembers()
        require(len({m.name for m in members}) == len(members)
                and all(m.isdir() or m.type in (tarfile.REGTYPE, tarfile.AREGTYPE) for m in members),
                "duplicate or linked archive member")
        require(metadata(archive, "oci-layout")["imageLayoutVersion"] == "1.0.0", "wrong OCI layout")
        index = metadata(archive, "index.json")
        require(index["schemaVersion"] == 2 and len(index["manifests"]) == 1, "expected one image")
        spec = index["manifests"][0]
        require(spec["digest"] == expected and spec["size"] <= 1 << 20, "wrong Buildx digest")
        manifest = parse(blob(archive, spec, {OCI + "manifest.v1+json"}).read())
        require(manifest["mediaType"] == OCI + "manifest.v1+json" and manifest["schemaVersion"] == 2
                and "subject" not in manifest and "artifactType" not in manifest
                and manifest["config"]["size"] <= 1 << 20, "invalid image manifest")
        cfg = parse(blob(archive, manifest["config"], {OCI + "config.v1+json"}).read())
        layers = manifest["layers"]
        ids = cfg["rootfs"]["diff_ids"]
        require(cfg["rootfs"]["type"] == "layers" and len(ids) == len(layers)
                and n < len(layers) <= n + 4 and ids[:n] == original["rootfs"]["diff_ids"]
                and cfg["config"].get("Env") == original["config"].get("Env"),
                "changed base, environment or layer inventory")
        payloads = 0
        for i, item in enumerate(layers):
            data = blob(archive, item, {LAYER, LAYER + "+gzip"})
            if i < n:
                require(all(item[k] == base["layers"][i][k] for k in ("mediaType", "size", "digest")),
                        "substituted base layer")
            else:
                payloads += check_layer(data, item["mediaType"], ids[i], runtime)
        require(payloads == 1, "expected exactly one runtime layer")
        return cfg, manifest["config"]["digest"]

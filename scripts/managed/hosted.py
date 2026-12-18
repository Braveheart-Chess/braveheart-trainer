"""Prepare a GPU-less Linux build and seal its output. No publishing or GPU access."""
import base64
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from package_device import ROOT, require, write
from verify_oci import digest, hash_stream, parse, verify_base

TRANSFER_SHA256 = "74b382b15cfa8188a56df6b4b0c657e1ca155fd4fea669bf498a56b0fa485126"
REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
HEX = r"[0-9a-f]{64}"
IMAGE = r"[a-z0-9.-]+/[a-z0-9._/-]+@sha256:" + HEX


def checksum(path):
    require(path.is_file() and not path.is_symlink(), "expected regular file")
    with path.open("rb") as stream:
        return hash_stream(stream)[7:]


def output(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def settings(env):
    for name in ("CUDA_RUNTIME", "BUILDKIT_IMAGE"):
        require(re.fullmatch(IMAGE, env[name]) and ".." not in env[name], "pin " + name + " by digest")
    require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", env["CUDA_VERSION"]), "pin CUDA x.y.z")
    require(re.fullmatch(HEX, env["CUDA_REDIST_SHA256"]), "pin the NVIDIA redistrib manifest")
    key = base64.b64decode(env["RECIPIENT"], validate=True)
    require(key.startswith(b"-----BEGIN PGP PUBLIC KEY BLOCK-----") and
            hashlib.sha256(key).hexdigest() == env["RECIPIENT_SHA256"], "wrong review encryption key")
    return key


def check_source(env):
    tag, commit = env["RELEASE_TAG"], env["SOURCE_SHA"]
    require(re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag) and re.fullmatch("[a-f0-9]{40}", commit)
            and output("git", "rev-parse", "HEAD", f"refs/tags/{tag}^{{commit}}").splitlines() == [commit, commit]
            and parse((ROOT / ".release-please-manifest.json").read_bytes()) == {".": tag[1:]}
            and not output("git", "status", "--porcelain", "--untracked-files=all"), "expected clean release tag")


def build_identity(env):
    for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
        require(re.fullmatch("[1-9][0-9]*", env[key]), "invalid GitHub run or attempt")
    return dict(repository="Braveheart-Chess/braveheart-trainer", tag=env["RELEASE_TAG"],
                commit=env["SOURCE_SHA"], run=env["GITHUB_RUN_ID"], attempt=env["GITHUB_RUN_ATTEMPT"],
                runtime=env["CUDA_RUNTIME"], cuda=env["CUDA_VERSION"], redist_sha256=env["CUDA_REDIST_SHA256"],
                buildkit=env["BUILDKIT_IMAGE"], recipient_sha256=env["RECIPIENT_SHA256"])


def preflight(env):
    require((platform.system(), platform.machine()) == ("Linux", "x86_64"), "need Linux amd64")
    require(sys.version_info >= (3, 12), "need Python 3.12 or newer")
    check_source(env)
    build_identity(env)
    require(shutil.disk_usage(env["RUNNER_TEMP"]).free >= 10 * 2**30, "need 10 GiB free for staging")
    return settings(env)


def fetch(relative, expected, dest):
    require(re.fullmatch(r"[A-Za-z0-9_./-]+", relative) and ".." not in relative
            and not relative.startswith("/") and re.fullmatch(HEX, expected), "invalid redistribution pin")
    subprocess.run(["curl", "--disable", "--fail", "--silent", "--show-error", "--proto", "=https",
                    "--location", "--max-redirs", "4", "--proto-redir", "=https",
                    "--retry", "2", "--max-time", "600", "--output", dest, REDIST + relative], check=True)
    require(checksum(dest) == expected, "CUDA download digest mismatch")


def archives(manifest, version):
    require(manifest["release_label"] == version, "wrong CUDA release")
    packages = ["cuda_cudart", "cuda_nvcc", "cuda_nvrtc", "libcublas"]
    if "libnvjitlink" in manifest:
        packages.append("libnvjitlink")
    for package in packages:
        spec = manifest[package]["linux-x86_64"]
        if "relative_path" not in spec:
            spec = spec["cuda" + version.split(".")[0]]
        path = spec["relative_path"]
        require(path.startswith(package + "/linux-x86_64/") and path.endswith(".tar.xz")
                and re.fullmatch(HEX, spec["sha256"]), "wrong CUDA archive")
        yield path, spec["sha256"]


def install_archive(archive, toolkit):
    # Only authenticated NVIDIA redistributions. Keep the shared libraries and tools.
    with tarfile.open(archive, "r:xz") as tar:
        for item in tar:
            top, _, rel = item.name.partition("/")
            require(top and top not in (".", "..") and ".." not in Path(rel).parts
                    and not rel.startswith("/"), "invalid CUDA path")
            if not rel.startswith(("lib/", "bin/", "include/", "nvvm/")) or rel.endswith(".a"):
                continue
            require(item.isdir() or item.isfile() or item.issym(), "unexpected CUDA member")
            tar.extract(item.replace(name=rel), path=toolkit, filter="data")


def prepare(work, env):
    key = preflight(env)
    recipient = work / "review.asc"
    recipient.write_bytes(key)
    # Reject an expired, malformed or non-encryption key before downloading CUDA.
    with tempfile.TemporaryDirectory(dir=work) as home:
        subprocess.run(gpg_command(home, recipient), input=b"recipient test",
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    version = env["CUDA_VERSION"]
    manifest = work / "redist.json"
    fetch(f"redistrib_{version}.json", env["CUDA_REDIST_SHA256"], manifest)
    root = work / "toolkit"
    root.mkdir()
    for path, pin in archives(parse(manifest.read_bytes()), version):
        archive = work / "component.tar.xz"
        fetch(path, pin, archive)
        install_archive(archive, root)
        archive.unlink()
    (root / "lib64").symlink_to("lib")
    # Link using libcuda.so. Only the backend probe needs the driver's runtime name.
    lib = root / "lib"
    for name in ("stubs/libcuda.so", "libcudart.so", "libnvrtc.so", "libcublas.so"):
        target = (lib / name).resolve(strict=True)
        require(target.is_relative_to(root) and target.is_file(), "invalid CUDA library")
    stub = lib / "stubs/libcuda.so"
    require("Library soname: [libcuda.so.1]" in output("readelf", "-d", stub), "wrong CUDA driver stub")
    compiler = (root / "bin/nvcc").resolve(strict=True)
    require(compiler.is_relative_to(root) and compiler.is_file() and os.access(compiler, os.X_OK),
            "invalid CUDA compiler")
    # Only nvcc belongs on PATH. Other toolkit programs must not shadow host tools.
    (root / "probe/bin").mkdir(parents=True)
    (root / "probe/bin/nvcc").symlink_to(compiler)
    (root / "probe/libcuda.so.1").symlink_to(stub.resolve())


def check_cuda_links(binary):
    # Check the built executable without starting it. A compile-time backend
    # string alone cannot establish which GPU libraries the linker retained.
    dynamic = output("readelf", "--wide", "--dynamic", binary)
    libs = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", dynamic)
    require("(RPATH)" not in dynamic and "(RUNPATH)" not in dynamic, "unexpected library search path")
    validate_links(libs)
    return sorted(libs)


def validate_links(libs):
    require(isinstance(libs, list) and all(isinstance(lib, str) and "/" not in lib for lib in libs),
            "unexpected library search path")
    require("libcuda.so.1" in libs and
            all(any(re.fullmatch(name + r"\.so(?:\.[0-9]+)+", lib) for lib in libs)
                for name in ("libnvrtc", "libcublas")), "missing CUDA driver, NVRTC or cuBLAS dependency")


def stage_base(base, runtime):
    pin = runtime.split("@")[1]
    blobs = base / "layout/blobs/sha256"
    raw = (blobs / pin[7:]).read_bytes()
    require(digest(raw) == pin, "wrong runtime manifest")
    cfg = parse(raw)["config"]["digest"]
    require(re.fullmatch("sha256:" + HEX, cfg), "invalid config digest")
    (base / "manifest.json").write_bytes(raw)
    (base / "config.json").write_bytes((blobs / cfg[7:]).read_bytes())
    manifest, _ = verify_base(base, pin)
    for layer in manifest["layers"]:
        blob = blobs / layer["digest"][7:]
        require(blob.stat().st_size == layer["size"] and checksum(blob) == layer["digest"][7:],
                "runtime layer mismatch")
        # A driver stub belongs exclusively to the link and loader probes.
        with tarfile.open(blob, "r|*") as archive:
            for member in archive:
                name = Path(member.name)
                require(not ("stubs" in name.parts and re.fullmatch(r"libcuda\.so(?:\.[0-9]+)*", name.name)),
                        "CUDA driver stub in runtime base")


def gpg_command(home, recipient):
    return ["gpg", "--no-options", "--homedir", home, "--batch", "--no-auto-key-locate",
            "--trust-model", "always", "--recipient-file", recipient,
            "--cipher-algo", "AES256", "--compress-algo", "none", "--encrypt"]


def encrypt(work, dest):
    home = work / "gnupg"
    home.mkdir(mode=0o700)
    # Stream straight into GPG. Never create a plaintext tar of the handoff.
    with dest.open("xb") as encrypted:
        with subprocess.Popen(gpg_command(home, work / "review.asc"),
                              stdin=subprocess.PIPE, stdout=encrypted, stderr=subprocess.DEVNULL) as gpg:
            try:
                with tarfile.open(fileobj=gpg.stdin, mode="w|") as tar:
                    for name in ("build.json", "image.oci.tar", "record.json", "stage"):
                        tar.add(work / "out" / name, arcname=name)
                    for name in ("config.json", "manifest.json"):
                        tar.add(work / "base" / name, arcname="base/" + name)
                    tar.add(work / "hosted.json", arcname="hosted.json")
            finally:
                gpg.stdin.close()
            require(gpg.wait() == 0, "review bundle encryption failed")


def unpack(archive, folder):
    # The standard data filter adds owner write permission to read-only
    # files. Preserve the exact two modes covered by the image verifier.
    def safe(member, dest):
        path = Path(member.name)
        require(path.parts and not path.is_absolute()
                and ".." not in path.parts and path.as_posix() == member.name
                and (member.isdir() or member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)),
                "unsafe handoff member")
        checked = tarfile.data_filter(member, dest)
        if member.isfile() and member.name.startswith("stage/runtime/"):
            require(member.mode in (0o444, 0o555), "unexpected runtime file mode")
            return checked.replace(mode=member.mode)
        return checked

    folder.mkdir(mode=0o700)
    with tarfile.open(archive, "r:") as tar:
        members = tar.getmembers()
        require(len({m.name for m in members}) == len(members), "duplicate handoff member")
        tar.extractall(folder, members=members, filter=safe)


def inventory(out, base):
    # Hash the complete return, including auxiliary control files that are
    # deliberately outside the training descriptor. Never follow links.
    require(all(p.is_dir() and not p.is_symlink() for p in (out, base, out / "stage")), "unsafe bundle root")
    files = {}

    def add(name, path):
        require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1, "unsafe bundle member")
        files[name] = checksum(path)
    for name in ("manifest.json", "config.json"):
        add("base/" + name, base / name)
    for name in ("build.json", "record.json", "image.oci.tar"):
        add(name, out / name)
    for parent, dirs, names in os.walk(out / "stage", onerror=raise_error):
        for name in dirs + names:
            path = Path(parent) / name
            rel = path.relative_to(out).as_posix()
            if name in dirs:
                require(not path.is_symlink(), "unsafe bundle member")
                files[rel] = None
            else:
                add(rel, path)
    return files


def raise_error(error):
    raise error


def verify(folder, env):
    # Only the trusted checkout executes code. The decrypted bundle is data.
    require(folder.is_dir() and not folder.is_symlink() and
            {p.name for p in folder.iterdir()} ==
            {"build.json", "record.json", "image.oci.tar", "hosted.json", "base", "stage"}, "wrong inventory")
    base = folder / "base"
    require(base.is_dir() and not base.is_symlink() and
            {p.name for p in base.iterdir()} == {"config.json", "manifest.json"}, "wrong base inventory")
    path = folder / "hosted.json"
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1 and
            path.stat().st_size <= 1 << 20, "unsafe receipt")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == env["RECEIPT_SHA256"], "wrong protected receipt")
    receipt = parse(raw)
    require(receipt["format"] == "braveheart-hosted-build/1" and
            receipt["identity"] == build_identity(env) and receipt["gpu_tested"] is False and
            receipt["publication_authorized"] is False, "protected build settings differ")
    validate_links(receipt["libraries"])
    require(re.fullmatch(HEX, receipt["driver_stub_sha256"]) and receipt["rust"] and receipt["buildx"],
            "missing hosted toolchain evidence")
    require(receipt["files"] == inventory(folder, base), "returned files differ from receipt")
    check_source(env)
    with tempfile.TemporaryDirectory() as directory:
        replay = Path(directory)
        for name in ("build.json", "image.oci.tar", "stage"):
            (replay / name).symlink_to(folder / name)
        trusted = {key: env[key] for key in ("PATH", "SOURCE_SHA", "RELEASE_TAG", "CUDA_RUNTIME")}
        trusted.update(CUDA_BASE_DIR=str(folder / "base"), TRANSFER_SHA256=TRANSFER_SHA256,
                       GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1", GIT_ALLOW_PROTOCOL="file",
                       GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1")
        subprocess.run([sys.executable, "-B", "scripts/managed/image_record.py", replay],
                       cwd=ROOT, env=trusted, check=True, capture_output=True)
        require(checksum(replay / "record.json") == receipt["files"]["record.json"], "different build record")
    print("Verified hosted archive and stage. GPU qualification and publication remain separate.")


def seal(work, env):
    check_source(env)
    require(checksum(work / "review.asc") == env["RECIPIENT_SHA256"], "recipient changed")
    out = work / "out"
    files = inventory(out, work / "base")
    record = parse((out / "record.json").read_bytes())
    require(record["revision"] == env["SOURCE_SHA"] and record["tag"] == env["RELEASE_TAG"]
            and record["base"] == env["CUDA_RUNTIME"] and record["transfer_sha256"] == TRANSFER_SHA256
            and record["archive_sha256"] == files["image.oci.tar"]
            and record["descriptor_sha256"] == files["stage/descriptor.json"]
            and "sha256:" + files["base/manifest.json"] == env["CUDA_RUNTIME"].split("@")[1],
            "changed return bundle")
    dependencies = check_cuda_links(out / "stage/runtime/braveheart-trainer")
    receipt = dict(format="braveheart-hosted-build/1", identity=build_identity(env), files=files,
                   libraries=dependencies,
                   rust=output("rustc", "-vV"), buildx=output("docker", "buildx", "version"),
                   driver_stub_sha256=checksum((work / "toolkit/probe/libcuda.so.1").resolve(strict=True)),
                   gpu_tested=False, publication_authorized=False)
    write(work / "hosted.json", receipt)
    require((work / "hosted.json").stat().st_size <= 1 << 20, "oversized receipt")
    dest = Path(env["RUNNER_TEMP"]) / "trainer-cuda.tar.gpg"
    encrypt(work, dest)
    print("Encrypted bundle SHA-256", checksum(dest))
    print("Hosted receipt SHA-256", checksum(work / "hosted.json"))


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["client-pin"]:
            print(TRANSFER_SHA256)
        elif len(sys.argv) == 4 and sys.argv[1] == "unpack":
            unpack(Path(sys.argv[2]), Path(sys.argv[3]))
        elif len(sys.argv) == 3 and sys.argv[1] == "verify":
            verify(Path(sys.argv[2]).absolute(), os.environ)
        elif sys.argv[1:] == ["preflight"]:
            preflight(os.environ)
        else:
            action, folder = sys.argv[1:]
            work = Path(folder).resolve(strict=True)
            require(work.parent == Path(os.environ["RUNNER_TEMP"]).resolve() and work.name.startswith("trainer-cuda."),
                    "wrong staging path")
            if action == "prepare":
                prepare(work, os.environ)
            elif action == "base":
                stage_base(work / "base", os.environ["CUDA_RUNTIME"])
            elif action == "seal":
                seal(work, os.environ)
            else:
                raise ValueError("unknown hosted build step")
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError, tarfile.TarError) as error:
        sys.exit(f"Hosted build stopped: {error}")

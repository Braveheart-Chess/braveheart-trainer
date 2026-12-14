"""Assemble a local CPU fixture. No image publication, cloud role or signing authority."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from restore_result import read, sha, write
from workload import CONFIG, DATA, FORMAT, MODEL, RESULT, STATE

def build(directory, worker, binary_dir):
    directory.mkdir()
    spec = importlib.util.spec_from_file_location("fixture", HERE.parent / "check-restore.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    for name in ("braveheart-trainer", "nnue-eval"):
        shutil.copyfile(binary_dir / name, directory / name)
    shutil.copyfile(worker, directory / "jaws-worker")
    for name in ("braveheart-trainer", "nnue-eval", "jaws-worker"):
        (directory / name).chmod(0o555)
    fixture.TRAINER = directory / "braveheart-trainer"
    for name in ("Cargo.lock", "trainer/Cargo.lock", "ci/engine-pin.sh"):
        (directory / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, directory / name)
    prep = directory.parent / "preparation"
    prep.mkdir()
    prepared = fixture.prepare(prep, 1)
    (directory / "fixture").mkdir()
    for name in DATA.values():
        if name == "split.json":
            split = read(prepared / name)
            for k in ("source", "seconds"):
                split.pop(k, None)
            write(directory / "fixture" / name, split)
        else:
            shutil.copyfile(prepared / name, directory / "fixture" / name)
    write(directory / "fixture.json", dict(config=CONFIG, data={name: sha(directory / "fixture" / name)
                                                               for name in DATA.values()}))
    pins = {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    for name in ("launch", "inspect"):
        target = directory / name
        target.write_text(f"#!{sys.executable} -I\n")
        with ZipFile(target, "a") as app:
            modules = [HERE / "workload.py", HERE.parent / "restore_result.py"]
            if name == "inspect":
                modules.append(HERE / "inspector.py")
            for src in modules:
                app.writestr(ZipInfo(src.name), src.read_bytes())
            code = ("import os, sys\nfrom pathlib import Path\nfrom workload import Package\n"
                    "os.environ['PATH'] = '/usr/bin:/bin'\n"
                    f"package = Package(Path(sys.argv[0]).resolve().parent, {pins!r})\n")
            if name == "launch":
                code += "package.launch()\n"
            else:
                code += "from inspector import report\nreport(package)\n"
            app.writestr(ZipInfo("__main__.py"), code)
        target.chmod(0o555)
    write(directory / "binding.json", dict(
        data=DATA, state=STATE, result=RESULT, format=FORMAT, model=MODEL,
        hashes={name: "sha256:" + sha(directory / name)
                for name in ("launch", "inspect", "fixture.json", "Cargo.lock", "trainer/Cargo.lock")},
    ))

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("worker", type=Path)
    cli.add_argument("--bin-dir", type=Path, default=ROOT / "target/managed/release")
    args = cli.parse_args()
    build(args.directory.resolve(), args.worker, args.bin_dir)

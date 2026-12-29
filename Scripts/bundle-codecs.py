"""Relocate the local codec tools and their Mach-O dependencies into the app."""
from pathlib import Path
import os
import shutil
import stat
import subprocess

PREFIX = Path(os.environ.get("FFCONVERT_CODEC_PREFIX", "/opt/homebrew"))
DEST = Path(os.environ["TARGET_BUILD_DIR"]) / os.environ["UNLOCALIZED_RESOURCES_FOLDER_PATH"] / "Codecs"
TOOLS = ("cjpeg", "cwebp", "cjxl", "djxl", "heif-enc", "ssimulacra2")
copies = {}


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def rpaths(path):
    lines = run("otool", "-l", str(path)).splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "cmd LC_RPATH":
            yield lines[index + 2].strip().removeprefix("path ").split(" (offset ", 1)[0]


def resolve(name, origin):
    if name.startswith("@rpath/"):
        suffix = name.removeprefix("@rpath/")
        for root in (*rpaths(origin), str(origin.parent), str(origin.parent.parent / "lib")):
            root = root.replace("@loader_path", str(origin.parent)).replace("@executable_path", str(origin.parent))
            candidate = Path(root) / suffix
            if candidate.is_file():
                return candidate.resolve()
        raise RuntimeError(f"Cannot resolve {name} from {origin}")
    return Path(name.replace("@loader_path", str(origin.parent))).resolve(strict=True)


def bundle(source, name):
    if name in copies:
        if copies[name] != source:
            raise RuntimeError(f"Conflicting codec libraries named {name}")
        return
    copies[name] = source
    dest = DEST / name
    if dest.exists():
        dest.unlink()
    shutil.copyfile(source, dest)
    dest.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    install = ["install_name_tool"]
    if name.endswith(".dylib"):
        install += ["-id", f"@loader_path/{name}"]
    dylib_id = run("otool", "-D", str(source)).splitlines()[1:] if name.endswith(".dylib") else []
    for line in run("otool", "-L", str(source)).splitlines()[1:]:
        dependency = line.strip().split(" (compatibility", 1)[0]
        if dependency in dylib_id or dependency.startswith(("/usr/lib/", "/System/Library/")):
            continue
        library_name = Path(dependency).name
        bundle(resolve(dependency, source), library_name)
        install += ["-change", dependency, f"@loader_path/{library_name}"]
    for path in dict.fromkeys(rpaths(source)):
        install += ["-delete_rpath", path]
    if len(install) > 1:
        subprocess.run([*install, str(dest)], check=True)


DEST.mkdir(parents=True, exist_ok=True)
for tool in TOOLS:
    location = PREFIX / "bin" / tool
    if not location.is_file():
        raise SystemExit(f"error: Missing {location}. Install jpeg-turbo, webp, jpeg-xl and libheif.")
    bundle(location.resolve(), tool)

notices = DEST / "Notices"
notices.mkdir(exist_ok=True)
for formula in sorted({source.parent.parent for source in copies.values()}):
    for item in formula.iterdir():
        if item.is_file() and item.name.lower().startswith(("license", "copying", "notice", "copyright")):
            shutil.copyfile(item, notices / f"{formula.parent.name}-{item.name}")

for name in copies:
    subprocess.run(["codesign", "--force", "--sign", "-", str(DEST / name)], check=True)

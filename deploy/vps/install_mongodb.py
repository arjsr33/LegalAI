#!/usr/bin/env python3
"""Install one pinned MongoDB userspace binary; no sudo, service or DB changes."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    metadata = json.loads(Path(__file__).with_name("mongodb_source.json").read_text())
    release = platform.freedesktop_os_release()
    if release.get("ID") != "ubuntu" or release.get("VERSION_ID") != "26.04" or platform.machine() != "x86_64":
        raise RuntimeError("This pinned archive is for Ubuntu 26.04 x86_64 only")
    destination = Path.home() / ".local/opt/bharat-legal-ai" / ("mongodb-" + metadata["version"])
    stamp = destination / "verified_source.json"
    if destination.exists():
        if not stamp.is_file() or json.loads(stamp.read_text()).get("sha256") != metadata["sha256"]:
            raise RuntimeError("Existing destination lacks a matching installation receipt; inspect it rather than overwriting it")
        subprocess.run([str(destination / "bin/mongod"), "--version"], check=True)
        print("Preserved the existing matching installation:", destination)
        return
    cache = Path(__file__).resolve().parents[2] / ".cache/vps-downloads"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / metadata["archive_name"]
    if not archive.exists():
        partial = archive.with_suffix(archive.suffix + ".partial")
        request = urllib.request.Request(metadata["archive_url"], headers={"User-Agent": "Bharat-Legal-AI-deployment/1"})
        with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        partial.replace(archive)
    if digest(archive) != metadata["sha256"]:
        raise RuntimeError("MongoDB archive checksum mismatch; no binary was extracted or executed")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mongodb-verified-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        with tarfile.open(archive, "r:gz") as package:
            package.extractall(staging, filter="data")
        roots = list(staging.iterdir())
        if len(roots) != 1 or not (roots[0] / "bin/mongod").is_file():
            raise RuntimeError("Unexpected MongoDB archive layout")
        # Only the verified extracted binary is executed; this does not start a DB.
        subprocess.run([str(roots[0] / "bin/mongod"), "--version"], check=True)
        (roots[0] / "verified_source.json").write_text(json.dumps(metadata, indent=2) + "\n")
        os.rename(roots[0], destination)
    print("Verified userspace MongoDB installed:", destination)
    print("No database, system package or service was started.")


if __name__ == "__main__":
    main()

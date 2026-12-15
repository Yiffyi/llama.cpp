#!/usr/bin/env python3
"""Stage checksummed GGUF files from shared storage to a local directory."""

import argparse
import concurrent.futures as cf
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

CHUNK = 512 << 20
BUFFER = 8 << 20


def digest(path, offset=0, length=None):
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as src:
        src.seek(offset)
        while length is None or length:
            data = src.read(BUFFER if length is None else min(length, BUFFER))
            if not data:
                if length:
                    raise EOFError(path)
                break
            h.update(data)
            if length is not None:
                length -= len(data)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".new")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def copy_slice(src, dest, i, size, expected, resume):
    off = i * CHUNK
    length = min(CHUNK, size - off)
    if resume and expected and digest(dest, off, length) == expected:
        return 0, expected
    for attempt in range(3):
        try:
            h = hashlib.sha256()
            with (
                open(src, "rb", buffering=0) as inp,
                open(dest, "r+b", buffering=0) as out,
            ):
                inp.seek(off)
                out.seek(off)
                left = length
                while left:
                    buf = inp.read(min(BUFFER, left))
                    if not buf:
                        raise EOFError(src)
                    h.update(buf)
                    view = memoryview(buf)
                    while view:
                        n = out.write(view)
                        if not n:
                            raise OSError("short write")
                        view = view[n:]
                    left -= len(buf)
            if expected and h.hexdigest() != expected:
                raise OSError(f"SHA256 mismatch {src.name} slice {i}")
            return length, h.hexdigest()
        except (OSError, EOFError):
            if attempt == 2:
                raise
            time.sleep(1 << attempt)


def stage(args):
    start = time.monotonic()
    dest = args.dest.resolve()
    base = args.source.resolve()
    if dest == base or base in dest.parents or dest in base.parents:
        raise ValueError("Destination must be separate from the source")
    manifest_path = base / "slices.json"
    manifest = read_json(manifest_path)
    state_path = dest / ".verified.json"
    state = read_json(state_path)
    jobs, files, checks, hashes, remaining = {}, {}, {}, {}, {}
    total = needed = copied = 0
    dest.mkdir(parents=True, exist_ok=True)
    lines = (base / "SHA256SUMS").read_text().splitlines()
    if not lines:
        raise ValueError(f"Empty SHA256SUMS in {base}")
    seen = set()
    for line in lines:
        sha, name = line.split("  ", 1)
        if (
            Path(name).name != name
            or name in seen
            or not name.endswith(".gguf")
            or len(sha) != 64
            or len(bytes.fromhex(sha)) != 32
        ):
            raise ValueError(line)
        seen.add(name)
        sha = sha.lower()
        key = name
        src, final = base / key, dest / key
        size = src.stat().st_size
        if final.is_symlink() or not size:
            raise ValueError(key)
        if final.exists() and final.stat().st_size == size and not args.index:
            if not args.verify and state.get(key) == [sha, stamp(final)]:
                print("Verified previously, unchanged", name)
                continue
            if digest(final) == sha:
                state[key] = [sha, stamp(final)]
                write_json(state_path, state)
                print("Verified local file", name)
                continue
        part = final.with_suffix(".gguf.incomplete")
        if part.is_symlink() or (part.exists() and part.stat().st_nlink != 1):
            raise ValueError(part)
        resume = part.exists() and part.stat().st_size == size
        if not resume:
            with part.open("wb") as out:
                out.truncate(size)
        needed += max(0, size - part.stat().st_blocks * 512)
        total += size
        count = (size + CHUNK - 1) // CHUNK
        entry = manifest.get(sha, {})
        known = (
            entry.get("slices", [])
            if entry.get("bytes") == size and entry.get("step") == CHUNK
            else []
        )
        if len(known) != count or args.index:
            known = [None] * count
        remaining[key] = count
        hashes[key] = [None] * count
        files[key] = src, part, final, size, sha, resume, known
    if shutil.disk_usage(dest).free < needed:
        raise OSError(f"Need at least {needed / 2**30:.1f} GiB free on {dest}")
    print(
        f"{args.jobs} workers, {CHUNK >> 20} MiB per slice, {total / 1e9:.2f} GB to stage"
    )

    def check(key):
        _src, part, final, _size, sha, _resume, known = files[key]
        if (args.verify or not all(known)) and digest(part) != sha:
            raise OSError("Full SHA256 mismatch: " + str(part))
        os.replace(part, final)
        return sha, stamp(final)

    def commit(future, key):
        sha, info = future.result()
        state[key] = [sha, info]
        write_json(state_path, state)
        if args.index:
            manifest[sha] = {"step": CHUNK, "bytes": info[2], "slices": hashes[key]}
            write_json(manifest_path, manifest)
        print(f"OK {Path(key).name} {time.monotonic() - start:.1f}s")

    with (
        cf.ThreadPoolExecutor(args.jobs) as workers,
        cf.ThreadPoolExecutor(min(args.jobs, 6)) as verifier,
    ):
        try:
            for key, (src, part, final, size, sha, resume, known) in files.items():
                for i, expected in enumerate(known):
                    fut = workers.submit(
                        copy_slice, src, part, i, size, expected, resume
                    )
                    jobs[fut] = (key, i)
            mark = 0
            for fut in cf.as_completed(jobs):
                key, i = jobs[fut]
                amount, hashes[key][i] = fut.result()
                copied += amount
                remaining[key] -= 1
                if not remaining[key]:
                    checks[verifier.submit(check, key)] = key
                if copied >= mark + 20e9:
                    secs = time.monotonic() - start
                    print(
                        f"{copied / 1e9:.2f} GB copied in {secs:.1f}s ({copied / 1e9 / secs:.3f} GB/s)"
                    )
                    mark = copied
                for check_fut in list(checks):
                    if check_fut.done():
                        commit(check_fut, checks.pop(check_fut))
            print(f"Copy finished after {time.monotonic() - start:.1f}s")
            for check_fut in cf.as_completed(checks):
                commit(check_fut, checks[check_fut])
        finally:
            for fut in jobs:
                fut.cancel()
    for meta in ["SHA256SUMS", "MODEL-INFO.json"]:
        if (base / meta).exists():
            tmp = dest / (meta + ".new")
            if tmp.exists() or tmp.is_symlink():
                tmp.unlink()
            shutil.copyfile(base / meta, tmp)
            os.replace(tmp, dest / meta)
    print(
        f"Ready in {dest}, {copied / 1e9:.2f} GB transferred, {time.monotonic() - start:.1f}s total"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument("--jobs", "-j", type=int, default=16)
    cli.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Stage a directory of GGUFs listed in SHA256SUMS directly into --dest",
    )
    cli.add_argument(
        "--verify", action="store_true", help="also reread and SHA256 all local files"
    )
    cli.add_argument(
        "--index",
        action="store_true",
        help="generate a shared slice index after verifying full SHA256 hashes",
    )
    args = cli.parse_args()
    if not 1 <= args.jobs <= 128:
        cli.error("choose 1-128 workers")
    args.dest.mkdir(parents=True, exist_ok=True)
    if args.dest.is_symlink():
        cli.error("Use an explicit, local destination instead of a symlink")
    with (args.dest / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage(args)

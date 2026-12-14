"""Attach the target's Q8_0 token embedding and LM head to a copy of the 1017 DSpark GGUF."""

import argparse
import os
import struct
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


class GGUFHeader:
    def __init__(self, f):
        def unpack(fmt):
            fmt = "<" + fmt
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def string(keep=True):
            size = unpack("Q")
            if keep:
                return f.read(size).decode("utf-8")
            f.seek(size, 1)

        scalars = {
            0: "B",
            1: "b",
            2: "H",
            3: "h",
            4: "I",
            5: "i",
            6: "f",
            7: "?",
            10: "Q",
            11: "q",
            12: "d",
        }

        def value(t, keep=False):
            if t == 8:
                return string(keep)
            if t == 9:
                subtype, n = unpack("I"), unpack("Q")
                if subtype in scalars:
                    f.seek(n * struct.calcsize("<" + scalars[subtype]), 1)
                else:
                    for _ in range(n):
                        value(subtype)
                return
            return unpack(scalars[t])

        if f.read(4) != b"GGUF" or unpack("I") != 3:
            raise ValueError("expected little-endian GGUF v3")
        nt, nk = unpack("Q"), unpack("Q")
        self.meta = {}
        for _ in range(nk):
            key = string()
            typ = unpack("I")
            keep = key in (
                "general.alignment",
                "general.architecture",
                "split.no",
                "split.count",
                "split.tensors.count",
            )
            v = value(typ, keep)
            if keep:
                self.meta[key] = v
        self.tensors = {}
        for _ in range(nt):
            name = string()
            dim = unpack("I")
            shape = tuple(unpack("Q") for _ in range(dim))
            typ = unpack("I")
            off = unpack("Q")
            if name in self.tensors:
                raise ValueError("duplicate " + name)
            self.tensors[name] = (shape, typ, off)
        align = self.meta.get("general.alignment", 32)
        self.data_offset = (f.tell() + align - 1) // align * align


def blocks(source, size):
    while size:
        block = source.read(min(size, 8 << 20))
        if not block:
            raise ValueError("Incomplete GGUF tensor payload")
        yield block
        size -= len(block)


def digest(stream, size):
    result = sha256()
    for block in blocks(stream, size):
        result.update(block)
    return result.digest()


def build(draft, target_shard, destination):
    if destination.resolve() in {draft.resolve(), target_shard.resolve()}:
        raise ValueError("Choose a separate output file for the standalone draft")
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        temporary = Path(scratch) / "draft.gguf"
        with draft.open("rb") as original, target_shard.open("rb") as target:
            draft_header = GGUFHeader(original)
            header_end = original.tell()
            target_header = GGUFHeader(target)
            if draft_header.meta.get("general.architecture") != "dflash":
                raise ValueError("Expected a dflash draft")
            if "output.scale" in target_header.tensors:
                raise ValueError(
                    "This builder expects a Q8_0 output head without an external scale"
                )

            alignment = draft_header.meta.get("general.alignment", 32)
            payload_size = draft.stat().st_size - draft_header.data_offset
            offset = payload_size + (-payload_size % alignment)
            additions = []
            for name in ("token_embd.weight", "output.weight"):
                if name in draft_header.tensors:
                    raise ValueError(f"Draft already contains {name}")
                (columns, rows), qtype, src_offset = target_header.tensors[name]
                if qtype != 8 or columns != 5120 or rows != 129280:
                    raise ValueError(
                        f"{name} must be Q8_0 with complete 32-element blocks"
                    )
                size = (columns // 32) * 34 * rows
                name_bytes = name.encode()
                descriptor = struct.pack("<Q", len(name_bytes)) + name_bytes
                descriptor += struct.pack("<IQQIQ", 2, columns, rows, qtype, offset)
                additions.append(
                    (descriptor, offset, target_header.data_offset + src_offset, size)
                )
                offset += size
                offset += -offset % alignment

            with temporary.open("wb") as output:
                original.seek(0)
                header = bytearray(original.read(header_end))
                struct.pack_into(
                    "<Q", header, 8, len(draft_header.tensors) + len(additions)
                )
                output.write(header)
                for descriptor, *_ in additions:
                    output.write(descriptor)
                output.write(bytes(-output.tell() % alignment))
                data_start = output.tell()
                original.seek(draft_header.data_offset)
                output.writelines(blocks(original, payload_size))
                for _, offset, src_offset, size in additions:
                    output.write(bytes(data_start + offset - output.tell()))
                    target.seek(src_offset)
                    output.writelines(blocks(target, size))

            with temporary.open("rb") as result:
                if GGUFHeader(result).data_offset != data_start:
                    raise ValueError(
                        "Standalone draft header has an unexpected data offset"
                    )
                for _, offset, src_offset, size in additions:
                    result.seek(data_start + offset)
                    target.seek(src_offset)
                    if digest(result, size) != digest(target, size):
                        raise ValueError("Copied tensor checksum mismatch")
        os.link(temporary, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("draft", "target_shard", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(args.draft, args.target_shard, args.destination)
    print(args.destination, args.destination.stat().st_size)

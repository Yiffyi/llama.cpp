"""Exercise the local staging logic with tiny synthetic shards and interrupted transfers."""

import argparse
import hashlib
import importlib.util
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

spec = importlib.util.spec_from_file_location(
    "stage", Path(__file__).with_name("stage-model.py")
)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class Staging(unittest.TestCase):
    def test_flat_manifest_and_resume(self):
        with TemporaryDirectory() as wd, redirect_stdout(io.StringIO()):
            source = Path(wd) / "share"
            source.mkdir()
            dest = Path(wd) / "local"
            args = argparse.Namespace(
                source=source, dest=dest, jobs=16, index=True, verify=False
            )
            data = bytes(range(239)) * 7
            src = source / "example.gguf"
            src.write_bytes(data)
            checksum = hashlib.sha256(data).hexdigest()
            sums = source / "SHA256SUMS"
            line = f"{checksum}  {src.name}\n"
            sums.write_text(line)
            stage.CHUNK, stage.BUFFER = 64, 13
            stage.stage(args)
            self.assertTrue((source / "slices.json").exists())
            args.index = False
            final = dest / src.name
            partial = final.with_suffix(".gguf.incomplete")
            final.rename(partial)
            with partial.open("r+b") as fp:
                fp.seek(70)
                fp.write(b"wrong")
            original = stage.copy_slice
            written = []

            def count(*values):
                result = original(*values)
                written.append(result[0])
                return result

            try:
                stage.copy_slice = count
                stage.stage(args)
            finally:
                stage.copy_slice = original
            self.assertEqual(sum(written), stage.CHUNK)
            self.assertEqual(final.read_bytes(), data)
            self.assertEqual(src.read_bytes(), data)
            for invalid in ["", line + line, f"{checksum}  ../example.gguf\n"]:
                sums.write_text(invalid)
                with self.assertRaises(ValueError):
                    stage.stage(args)
            sums.write_text(line)
            args.dest = source / "nested"
            with self.assertRaises(ValueError):
                stage.stage(args)

    def test_stage_resume_repair(self):
        with TemporaryDirectory() as wd, redirect_stdout(io.StringIO()):
            root = Path(wd)
            stage.CHUNK, stage.BUFFER = 64, 13
            source = root / "models" / "dspark"
            source.mkdir(parents=True)
            dest = root / "dest"
            args = argparse.Namespace(
                dest=dest, jobs=16, source=source, index=True, verify=True
            )
            contents = bytes(range(256)) * 10 + b"unaligned"
            name = "example.gguf"
            src, final = source / name, dest / name
            src.write_bytes(contents)
            (source / "SHA256SUMS").write_text(
                hashlib.sha256(contents).hexdigest() + "  " + name + "\n"
            )
            stage.stage(args)
            self.assertEqual(final.read_bytes(), contents)
            args.index = args.verify = False
            inode = final.stat().st_ino
            stage.stage(args)
            self.assertEqual(inode, final.stat().st_ino)
            partial = final.with_suffix(".gguf.incomplete")
            final.rename(partial)
            with partial.open("r+b") as f:
                f.seek(183)
                f.write(b"corrupt")
            stage.stage(args)
            self.assertEqual(final.read_bytes(), contents)
            final.write_bytes(b"x" * len(contents))
            stage.stage(args)
            self.assertEqual(final.read_bytes(), contents)
            self.assertEqual(src.read_bytes(), contents)
            src.write_bytes(b"y" * len(contents))
            final.unlink()
            with self.assertRaisesRegex(OSError, "SHA256 mismatch"):
                stage.stage(args)
            self.assertFalse(final.exists())


if __name__ == "__main__":
    unittest.main()

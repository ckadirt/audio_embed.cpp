"""Exercise seeking, pooling, and successful-result reuse through the CLI."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from fixtures import generate


def test(executable, model):
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        short = generate(folder, {"name": "a short file", "rate": 32000, "frequency": 224, "seconds": .33})
        long = generate(folder, {"name": "long\ntrack", "rate": 32000, "frequency": 334, "seconds": 10.2})
        manifest = folder / "songs"
        output = folder / "index"
        manifest.write_bytes(b"\0".join(str(path).encode() for path in (short, long, short)) + b"\0")
        command = [executable, "index", model, manifest, output, "2", "2"]
        first = json.loads(subprocess.check_output(command))
        assert (first["paths"], first["indexed"], first["resumed"], first["failed"]) == (2, 2, 0, 0)
        a = json.loads((output / "0.json").read_text())
        b = json.loads((output / "1.json").read_text())
        assert a["offsets_s"] == [0] and len(b["offsets_s"]) == 3
        assert all(math.isclose(actual, expected) for actual, expected in zip(b["offsets_s"], [.02, .1, .18]))
        assert all(math.isclose(sum(x*x for x in row["embedding"]), 1, abs_tol=1e-6) for row in (a, b))
        second = json.loads(subprocess.check_output(command))
        assert (second["indexed"], second["resumed"]) == (0, 2)
        a["embedding"] = [None] * 224
        (output / "0.json").write_text(json.dumps(a))
        repaired = json.loads(subprocess.check_output(command))
        assert (repaired["indexed"], repaired["resumed"]) == (1, 1)
        assert json.loads((output / "0.json").read_text())["embedding"][0] is not None
    print("Index seeking, pooling, and resume passed")


if __name__ == "__main__":
    test(*[Path(value).resolve() for value in sys.argv[1:]])

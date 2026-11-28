"""Exercise seeking, pooling, and successful-result reuse through the CLI."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from fixtures import generate


def test(executable, model, packed_q8=False):
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        short = generate(folder, {"name": "a short file", "rate": 32000, "frequency": 224, "seconds": .33})
        long = generate(folder, {"name": "long\ntrack", "rate": 32000, "frequency": 334, "seconds": 10.2})
        manifest = folder / "songs"
        output = folder / "index"
        manifest.write_bytes(b"\0".join(str(path).encode() for path in (short, long, short)) + b"\0")
        command = [executable, "index", model, manifest, output, "2", "2"]
        if packed_q8:
            command += ["22", "q8"]
        first = json.loads(subprocess.check_output(command))
        assert (first["paths"], first["indexed"], first["resumed"], first["failed"]) == (2, 2, 0, 0)
        a = json.loads((output / "0.json").read_text())
        b = json.loads((output / "1.json").read_text())
        assert a["offsets_s"] == [0] and len(b["offsets_s"]) == 3
        assert all(math.isclose(actual, expected) for actual, expected in zip(b["offsets_s"], [.02, .1, .18]))
        assert all(math.isclose(sum(x*x for x in row["embedding"]), 1, abs_tol=1e-6) for row in (a, b))
        second = json.loads(subprocess.check_output(command))
        assert (second["indexed"], second["resumed"]) == (0, 2)
        if packed_q8:
            mixed = subprocess.run(command[:-1], capture_output=True, text=True)
            assert mixed.returncode == 1 and "weight format" in mixed.stderr
            assert json.loads(subprocess.check_output(command))["resumed"] == 2
        a["embedding"] = [None] * len(a["embedding"])
        (output / "0.json").write_text(json.dumps(a))
        repaired = json.loads(subprocess.check_output(command))
        assert (repaired["indexed"], repaired["resumed"]) == (1, 1)
        assert json.loads((output / "0.json").read_text())["embedding"][0] is not None
    print("Index seeking, pooling, and resume passed")


if __name__ == "__main__":
    executable, model = (Path(value).resolve() for value in sys.argv[1:3])
    if sys.argv[3:] not in ([], ["--q8"]):
        raise SystemExit("usage: check_index.py AEMBED GGUF [--q8]")
    test(executable, model, packed_q8=bool(sys.argv[3:]))

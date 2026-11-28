"""Check the CLI against native and OpenCLIP vectors using generated PCM."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from fixtures import generate


def dot(a, b):
    return sum(a_i * b_i for a_i, b_i in zip(a, b, strict=True))


def neighbors(vectors, index):
    return set(sorted((i for i in range(len(vectors)) if i != index),
                      key=lambda i: -dot(vectors[index], vectors[i]))[:5])


def check_vectors(cases, actual, accelerated):
    native = [case["native"] for case in cases]
    torch = [case["pytorch"] for case in cases]
    max_delta = max(abs(x - y) for a, b in zip(actual, native, strict=True)
                    for x, y in zip(a, b, strict=True))
    min_cosine = min(dot(a, b) for a, b in zip(actual, torch, strict=True))
    overlap = sum(len(neighbors(actual, i) & neighbors(native, i)) for i in range(len(actual)))
    assert max_delta <= 2e-5, max_delta
    assert min_cosine >= .99, min_cosine
    assert overlap == 5 * len(actual), overlap
    fast_cosine = min(dot(a, b) for a, b in zip(accelerated, native, strict=True))
    assert fast_cosine >= .999, fast_cosine
    print(f"Experimental path min cosine against stock {fast_cosine:.6f}")
    print(f"{len(actual)} fixtures, native max error {max_delta:.3g}, PyTorch min cosine {min_cosine:.6f}, "
          f"native top-five overlap {overlap}/{5 * len(actual)}")



def main():
    exe, model = (Path(arg).resolve() for arg in sys.argv[1:])
    manifest = json.loads(Path(__file__).with_name("golden.json").read_text())
    with model.open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == manifest["gguf_sha256"]
    cases = manifest["cases"]
    actual = []
    accelerated = {flag: [] for flag in (22, 54, 118)}
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for case in cases:
            clip = generate(folder, case)
            assert hashlib.sha256(clip.read_bytes()).hexdigest() == case["audio_sha256"], case["name"]
            vector = json.loads(subprocess.check_output([exe, "embed", model, clip, "2"]))
            assert len(vector) == 224 and math.isclose(dot(vector, vector), 1, abs_tol=1e-5), case["name"]
            actual.append(vector)
            for flags, vectors in accelerated.items():
                fast = json.loads(subprocess.check_output([exe, "embed", model, clip, "2", str(flags)]))
                assert len(fast) == 224 and math.isclose(dot(fast, fast), 1, abs_tol=1e-5), case["name"]
                vectors.append(fast)
        bad = folder / "bad.gguf"
        bad.write_bytes(b"this file is an invalid GGUF header and contains no tensors")
        failed = subprocess.run([exe, "embed", bad, clip], capture_output=True)
        assert failed.returncode == 1 and b"GGUF" in failed.stderr

    check_vectors(cases, actual, accelerated[22])
    for flags in (54, 118):
        cosine = min(dot(a, b) for a, b in zip(accelerated[22], accelerated[flags], strict=True))
        assert cosine >= .99999, (flags, cosine)
        print(f"Flags {flags} minimum cosine against flags 22 {cosine:.6f}")


if __name__ == "__main__":
    main()

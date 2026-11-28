"""Check every published CLAP2 size against the stock reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from fixtures import CASES, generate
from verify import dot

VARIANTS = json.loads(Path(__file__).with_name("variants.json").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("aembed", type=Path)
    parser.add_argument("stock_clap", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--precision", choices=("f16", "f32"), default="f16")
    parser.add_argument("--flags", nargs="+", type=int, default=[0, 22])
    parser.add_argument("--sizes", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()

    exe, stock, weights = args.aembed.resolve(), args.stock_clap.resolve(), args.weights.resolve()
    report = {}
    with tempfile.TemporaryDirectory() as scratch:
        clip = generate(Path(scratch), CASES[0])
        for size in args.sizes:
            variant = VARIANTS[size]
            dimension = variant["dimensions"]
            file = variant["formats"][args.precision]
            model = weights / file["filename"]
            with model.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == file["sha256"], size
            expected = json.loads(subprocess.check_output([
                stock, "embedding", "--model", model, "--audio", clip, "--threads", "2",
            ]))
            modes = {}
            for flags in args.flags:
                actual = json.loads(subprocess.check_output([exe, "embed", model, clip, "2", str(flags)]))
                assert len(actual) == dimension and math.isclose(dot(actual, actual), 1, abs_tol=1e-5), size
                cosine = dot(actual, expected)
                error = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
                assert cosine >= .995, (size, flags, cosine)
                if flags == 0:
                    assert error < 2e-5, (size, error)
                modes[str(flags)] = {"cosine_to_stock": cosine, "max_abs_error": error}
            report[size] = {"dimensions": dimension, "modes": modes}

    print(json.dumps({"precision": args.precision, "variants": report}, indent=2))


if __name__ == "__main__":
    main()

"""Run the native parity suite on a connected Android device through ADB."""
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from fixtures import generate
from verify import check_vectors, dot


def main():
    binary_dir, checkpoint = (Path(arg).resolve() for arg in sys.argv[1:])
    manifest_path = Path(__file__).with_name("golden.json")
    manifest = json.loads(manifest_path.read_text())
    with checkpoint.open("rb") as weights:
        assert hashlib.file_digest(weights, "sha256").hexdigest() == manifest["gguf_sha256"]
    remote = subprocess.check_output(
        ["adb", "shell", "mktemp -d /data/local/tmp/aembed-smoke.XXXXXX"], text=True).strip()
    assert remote.startswith("/data/local/tmp/aembed-smoke.") and remote.rsplit("/", 1)[1].count(".") == 1
    remote_path = shlex.quote(remote)

    def shell(*args):
        command = f"cd {remote_path} && export LD_LIBRARY_PATH=. && {shlex.join(args)}"
        return subprocess.check_output(["adb", "shell", command], text=True)

    try:
        with tempfile.TemporaryDirectory() as scratch:
            cases = manifest["cases"]
            clips = [generate(Path(scratch), case) for case in cases]
            assets = ("aembed", "libaudio_embed.so", "ae_api_test", "ae_tower_test")
            subprocess.run(["adb", "push", *(binary_dir / name for name in assets), manifest_path,
                            *clips, remote + "/"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["adb", "push", checkpoint, remote + "/model.gguf"],
                           check=True, stdout=subprocess.DEVNULL)
            print(shell("./ae_api_test", "model.gguf"), end="")
            print(shell("./ae_tower_test", "model.gguf", "golden.json"), end="")
            results = []
            for flags in ("0", "22", "150", "406"):
                vectors = [json.loads(shell("./aembed", "embed", "model.gguf", clip.name, "2", flags))
                           for clip in clips]
                assert all(len(vector) == 224 and math.isclose(dot(vector, vector), 1, abs_tol=1e-5)
                           for vector in vectors)
                results.append(vectors)
            reference, flash, *arm_modes = results
            check_vectors(cases, reference, flash)
            for flag, arm in zip((150, 406), arm_modes, strict=True):
                cosines = []
                for case, expected, actual in zip(cases, flash, arm, strict=True):
                    cosine = dot(expected, actual)
                    assert cosine >= .995, (flag, case["name"], cosine)
                    if case["seconds"] < .15:
                        assert expected == actual, (flag, case["name"])
                    cosines.append(cosine)
                print(f"Flags {flag} minimum cosine {min(cosines):.6f}")
    finally:
        subprocess.run(["adb", "shell", f"rm -r -- {remote_path}"], check=True)


if __name__ == "__main__":
    main()

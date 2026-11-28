"""Refresh golden vectors from a pinned stock clap binary and OpenCLIP."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import wave

from fixtures import CASES, generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stock_clap", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("openclip_dir", type=Path)
    args = parser.parse_args()

    import open_clip
    import torch

    output = Path(__file__).with_name("golden.json")
    manifest = json.loads(output.read_text())
    with args.gguf.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["gguf_sha256"]:
            raise ValueError("incorrect GGUF checkpoint")

    torch.set_num_threads(2)
    model, factory = open_clip.create_model_from_pretrained(
        "local-dir:" + str(args.openclip_dir.resolve()), device="cpu")
    model.eval()
    preprocess = factory()
    cases = []
    with tempfile.TemporaryDirectory() as scratch, torch.inference_mode():
        for case in CASES:
            audio = generate(Path(scratch), case)
            native = json.loads(subprocess.check_output([
                args.stock_clap.resolve(), "embedding", "--model", args.gguf.resolve(),
                "--audio", audio, "--threads", "2",
            ]))
            with wave.open(str(audio), "rb") as clip:
                raw = clip.readframes(clip.getnframes())
                mono = torch.tensor(struct.unpack(f"<{len(raw) // 2}h", raw), dtype=torch.float32)[None] / 32768
                patches = preprocess((mono, clip.getframerate()))
            vector = model.encode_audio({name: value[None] for name, value in patches.items()}, normalize=True)[0]
            cases.append({**case, "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                          "native": native, "pytorch": [round(float(value), 9) for value in vector]})

    manifest["cases"] = cases
    tower = []
    with torch.inference_mode():
        for time in (1, 13, 63):
            count = time * 8
            values = torch.tensor([(i * 13 + j * 17) % 257 - 128
                                   for i in range(count) for j in range(256)], dtype=torch.float32) / 7
            inputs = {
                "patches": values.reshape(1, count, 256),
                "patch_coord": torch.tensor([(f, t) for f in range(8) for t in range(time)])[None],
                "patch_valid": torch.ones(1, count, dtype=torch.bool),
            }
            vector = model.encode_audio(inputs, normalize=True)[0]
            tower.append({"time": time, "pytorch": [round(float(value), 9) for value in vector]})
    manifest["tower"] = tower
    output.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

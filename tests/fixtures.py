"""Generate deterministic, redistributable PCM fixtures for the parity suite."""
from pathlib import Path
import json
import math
import struct
import wave


def generate(directory: Path, case: dict) -> Path:
    rate = case["rate"]
    frequency = case["frequency"]
    frames = round(rate * case["seconds"])
    path = directory / (case["name"] + ".wav")
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, frames, "NONE", "not compressed"))
        audio.writeframes(b"".join(
            struct.pack("<h", round(21000 * math.sin(math.tau * frequency * i / rate) *
                                     (.65 + .35 * math.sin(math.tau * 2.7 * i / rate))))
            for i in range(frames)
        ))
    return path


CASES = [
    {"name": f"tone-{number}", "rate": rate, "frequency": hz, "seconds": seconds}
    for number, (rate, hz, seconds) in enumerate((
        (32000, 90, .8), (32000, 215, 1.2), (32000, 353, 1.5),
        (44100, 513, 1.5), (44100, 786, .7), (32000, 1139, 1.2),
        (48000, 2390, .11), (32000, 3200, .05),
    ))
]

if __name__ == "__main__":
    import sys
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    print(json.dumps([str(generate(directory, case)) for case in CASES]))

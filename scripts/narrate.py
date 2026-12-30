"""Speak each line of the demo with Kokoro. Run with a Python that has kokoro-onnx:
    <tts venv>/bin/python scripts/narrate.py lines.json out_dir af_heart
lines.json is {caption: spoken text}. Writes out_dir/<n>.wav and out_dir/clips.json ({caption: [file, seconds]})."""
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro

models = Path(os.getenv("KOKORO_DIR", "~/.local/share/daad-tts/models")).expanduser()
lines, out, voice = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
tts, clips = Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin")), {}
for n, (caption, text) in enumerate(lines.items()):
    samples, rate = tts.create(text, voice=voice, speed=1.0, lang="en-us")
    path = out / f"{n}.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    clips[caption] = [str(path), len(samples) / rate]
(out / "clips.json").write_text(json.dumps(clips))
print(f"{len(clips)} lines, {sum(d for _, d in clips.values()):.0f} s of speech")

"""Compare two CTranslate2 models on exactly the same public waveforms."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
from faster_whisper import WhisperModel

HERE = Path(__file__).resolve().parent
FILES = {
    "silence.wav": ("en", "transcribe"),
    "hum.wav": ("en", "transcribe"),
    "late-speech.wav": ("en", "transcribe"),
    "spanish-sky.wav": ("es", "translate"),
    "french-thanks.wav": ("fr", "translate"),
}
DECODE = dict(beam_size=1, best_of=1, temperature=0,
              vad_filter=False, condition_on_previous_text=False)


def run(source, edited):
    clips = {}
    for name in FILES:
        path = HERE.parent / "docs" / "audio" / name
        with wave.open(str(path), "rb") as stream:
            if stream.getparams()[:3] != (1, 2, 16000):
                raise ValueError(f"Expected mono 16 kHz PCM16: {name}")
            samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        clips[name] = (samples.astype(np.float32) / 32768.0, hashlib.sha256(path.read_bytes()).hexdigest())
    rows = {name: {"sha256": sha, "seconds": len(wav) / 16000} for name, (wav, sha) in clips.items()}
    for key, path in (("original", source), ("unified", edited)):
        model = WhisperModel(str(path), device="cuda", compute_type="float16", local_files_only=True)
        for name, (wav, _) in clips.items():
            language, task = FILES[name]
            options = dict(language=language, task=task, word_timestamps=(task == "transcribe"))
            rows[name]["options"] = options
            segments, _ = model.transcribe(wav, **options, **DECODE)
            rows[name][key] = "".join(segment.text for segment in segments).strip()
        del model
        gc.collect()
    return {"device": "cuda", "compute_type": "float16", "decode": DECODE, "clips": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--edited", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.edited), indent=2))

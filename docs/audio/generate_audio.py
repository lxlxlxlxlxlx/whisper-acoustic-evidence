"""Generate the hum, silence and delayed English speech demos without external recordings."""
from pathlib import Path
import subprocess
import wave
import numpy as np

RATE = 16000
HERE = Path(__file__).resolve().parent


def speech(text):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
         f"flite=text='{text}':voice=slt", "-ac", "1", "-ar", str(RATE),
         "-f", "s16le", "pipe:1"], stdout=subprocess.PIPE, check=True,
    )
    return np.frombuffer(result.stdout, dtype="<i2")


def save(name, samples):
    with wave.open(str(HERE / name), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(samples.astype("<i2").tobytes())


if __name__ == "__main__":
    t = np.arange(6 * RATE) / RATE
    tone = np.sin(2 * np.pi * 120 * t) + 0.25 * np.sin(2 * np.pi * 240 * t)
    save("hum.wav", np.rint(700 * tone))
    save("silence.wav", np.zeros(10 * RATE))
    spoken = speech("Please close the blue door.")
    save("late-speech.wav", np.concatenate((np.zeros(8 * RATE), spoken)))

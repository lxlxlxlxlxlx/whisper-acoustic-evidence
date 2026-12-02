"""Feature extraction and trained heads for valid 20 ms encoder frames."""

import numpy as np
import torch
from torch import nn

from .alphabet import VOCAB


def load_model(source, device="cuda"):
    from transformers import WhisperForConditionalGeneration, AutoTokenizer

    model = (
        WhisperForConditionalGeneration.from_pretrained(
            str(source),
            local_files_only=True,
            dtype=torch.float16 if device.startswith("cuda") else torch.float32,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    return model, AutoTokenizer.from_pretrained(str(source), local_files_only=True)


def input_features(waveform, model):
    from faster_whisper.feature_extractor import FeatureExtractor
    from faster_whisper.audio import pad_or_trim

    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim != 1 or not 0 < len(x) <= 480000 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono audio <=30s, 16 kHz")
    extractor = FeatureExtractor(feature_size=model.config.num_mel_bins)
    return (
        torch.from_numpy(pad_or_trim(extractor(x)))
        .unsqueeze(0)
        .to(device=model.device, dtype=model.dtype)
    )


class CTCHead(nn.Module):
    def __init__(self, width=1280, hidden=0):
        super().__init__()
        self.projection = (
            nn.Linear(width, len(VOCAB))
            if hidden == 0
            else nn.Sequential(
                nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, len(VOCAB))
            )
        )

    def forward(self, x):
        return self.projection(x.float())


def predict(features, state):
    x = (features.float().cpu() - state["mean"]) / state["scale"]
    return torch.sigmoid(x @ state["weight"] + state["bias"]).numpy()


def window_ranges(samples, window_samples=480000):
    if samples <= 0 or window_samples <= 0:
        raise ValueError("Expected nonempty audio and positive window duration")
    return [
        (start, min(start + window_samples, samples))
        for start in range(0, samples, window_samples)
    ]


def consume_timeline(waveform, decode_window):
    if waveform.ndim != 1 or not np.isfinite(waveform).all():
        raise ValueError("Expected finite mono waveform")
    windows = []
    for index, (start, end) in enumerate(window_ranges(len(waveform))):
        result = decode_window(waveform[start:end], index)
        windows.append(
            dict(
                index=index,
                start_seconds=start / 16000,
                end_seconds=end / 16000,
                samples=end - start,
                **result,
            )
        )
    if sum(w["samples"] for w in windows) != len(waveform):
        raise AssertionError("Audio timeline was not fully consumed")
    return windows

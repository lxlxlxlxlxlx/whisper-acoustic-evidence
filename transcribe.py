"""Transcribe English audio with a frozen Whisper encoder and local CTC/VAD scoring."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
import numpy as np
import subprocess
from safetensors.torch import load_file

from acoustic_evidence.ctc_evidence import CTCPrefixScorer, vad_log_probs
from acoustic_evidence.decoding import (
    EvidenceProcessor,
    LocalEvidenceProcessor,
    generate,
    rejection_signal,
)
from acoustic_evidence.features import (
    CTCHead,
    consume_timeline,
    input_features,
    load_model,
    predict,
)

ASSETS = Path(__file__).resolve().parent / "acoustic_evidence"


def verify_file(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")


class LocalDecoder:
    def __init__(self, source, device):
        manifest = json.loads((ASSETS / "readouts.json").read_text())
        weights = ASSETS / "readouts.safetensors"
        verify_file(source / "model.safetensors", manifest["source_sha256"])
        verify_file(weights, manifest["readouts_sha256"])
        self.config = manifest["parameters"]
        self.model, self.tokenizer = load_model(source, device)
        self.head = CTCHead(hidden=512).to(device).eval()
        tensors = load_file(str(weights))
        self.head.load_state_dict(
            {k[4:]: v for k, v in tensors.items() if k.startswith("ctc.")}
        )
        self.probe = {k[4:]: v for k, v in tensors.items() if k.startswith("vad.")}
        self.eos = self.model.config.eos_token_id
        decoded = self.tokenizer.batch_decode(
            [[i] for i in range(self.eos)], skip_special_tokens=False
        )
        whitelist = re.compile(r"""^[A-Za-z\s'.,!?;:()"-]+$""")
        self.allowed = [
            i for i, token in enumerate(decoded) if whitelist.fullmatch(token)
        ] + [self.eos]
        self.initial = [
            i
            for i in self.allowed
            if i == self.eos or re.search("[A-Za-z]", decoded[i])
        ]

    @torch.inference_mode()
    def window(self, samples, compare):
        hidden = self.model.model.encoder(
            input_features(samples, self.model)
        ).last_hidden_state
        frames = hidden[0, : (len(samples) + 319) // 320]
        log_probs = self.head(frames).log_softmax(-1)
        speech = torch.from_numpy(predict(frames.cpu(), self.probe))
        gate = rejection_signal(log_probs, speech)
        scorer = CTCPrefixScorer(vad_log_probs(log_probs, speech, strength=1.0).cpu())
        processors = {}
        if compare:
            processors["matched"] = EvidenceProcessor(
                self.tokenizer,
                self.eos,
                self.allowed,
                topk=0,
                initial_allowed=self.initial,
            )
        processors["candidate"] = LocalEvidenceProcessor(
            self.tokenizer,
            self.eos,
            self.allowed,
            initial_allowed=self.initial,
            scorer=scorer,
            reject=gate["reject"],
            speech_probability=speech,
            threshold=self.config["threshold"],
            mode=self.config["mode"],
            weight=self.config["weight"],
            topk=self.config["topk"],
            penalty_floor=self.config["penalty_floor"],
        )
        outputs = {}
        for name, processor in processors.items():
            result = generate(
                self.model,
                self.tokenizer,
                hidden,
                processor,
                max_tokens=self.config["max_new_tokens"],
            )
            outputs[name] = {
                k: result[k] for k in ("text", "tokens", "hit_token_limit")
            }
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument(
        "--source", required=True, type=Path, help="Original Whisper Turbo snapshot"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also run the matched decoder on each window",
    )
    args = parser.parse_args()
    decoded = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(args.audio.resolve()),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    waveform = np.frombuffer(decoded.stdout, dtype="<f4")
    engine = LocalDecoder(args.source, args.device)
    windows = consume_timeline(
        waveform, lambda samples, _: engine.window(samples, args.compare)
    )
    text = " ".join(w["candidate"]["text"] for w in windows if w["candidate"]["text"])
    print(json.dumps({"text": text, "windows": windows}, indent=2))


if __name__ == "__main__":
    main()

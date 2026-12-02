"""Frozen Whisper decoding with local character and speech-activity evidence."""

import math
import time

import torch
from transformers import LogitsProcessor
from transformers.modeling_outputs import BaseModelOutput

from .alphabet import clean_text
from .ctc_local_support import local_support


class EvidenceProcessor(LogitsProcessor):
    def __init__(
        self,
        tokenizer,
        eos,
        allowed,
        scorer=None,
        weight=0.0,
        topk=16,
        initial_allowed=None,
        reject=False,
        penalty_floor=0.0,
    ):
        self.tokenizer = tokenizer
        self.eos = eos
        self.allowed = allowed
        self.scorer = scorer
        self.weight = weight
        self.topk = topk
        self.calls = 0
        self.seconds = 0.0
        self.initial_allowed = initial_allowed
        self.reject = reject
        self.penalty_floor = penalty_floor
        self.decisions = []

    def __call__(self, input_ids, scores):
        if scores.shape[0] != 1:
            raise ValueError("Initial experiment supports greedy batch=1 only")
        start = time.monotonic()
        if self.calls == 0 and self.reject:
            result = scores.new_full(scores.shape, float("-inf"))
            result[0, self.eos] = 0.0
            self.calls += 1
            self.seconds += time.monotonic() - start
            return result
        mask = scores.new_full(scores.shape, float("-inf"))
        active = (
            self.initial_allowed
            if self.calls == 0 and self.initial_allowed is not None
            else self.allowed
        )
        mask[:, active] = scores[:, active]
        if self.topk:
            k = min(self.topk, int(torch.isfinite(mask[0, : self.eos]).sum()))
            ids = mask[0, : self.eos].topk(k).indices.tolist() + [self.eos]
            result = scores.new_full(scores.shape, float("-inf"))
            result[0, ids] = mask[0, ids]
        else:
            result = mask
            ids = []
        if self.weight:
            tokens = input_ids[0].tolist()
            current = clean_text(
                self.tokenizer.decode(tokens, skip_special_tokens=True)
            )
            current_score = self.scorer.score(current)
            candidates = []
            if not math.isfinite(current_score):
                raise RuntimeError("Selected prefix has no finite acoustic path")
            for token in ids:
                if not torch.isfinite(result[0, token]):
                    continue
                if token == self.eos:
                    text = current
                    evidence = self.scorer.score(current, final=True)
                else:
                    text = clean_text(
                        self.tokenizer.decode(
                            tokens + [token], skip_special_tokens=True
                        )
                    )
                    evidence = self.scorer.score(text)
                delta = evidence - current_score
                units = max(1, len(text) - len(current))
                penalty = (
                    delta
                    if token == self.eos
                    else min(0.0, delta + self.penalty_floor * units)
                )
                before = float(result[0, token])
                result[0, token] += self.weight * penalty
                candidates.append(
                    dict(
                        token=token,
                        text=self.tokenizer.decode([token]),
                        raw_score=before,
                        evidence_delta=delta if math.isfinite(delta) else None,
                        characters=units,
                        penalty=penalty if math.isfinite(penalty) else None,
                    )
                )
            original = int(mask.argmax(-1)[0])
            selected = int(result.argmax(-1)[0])
            self.decisions.append(
                dict(
                    step=self.calls,
                    original=original,
                    selected=selected,
                    candidates=[
                        q for q in candidates if q["token"] in {original, selected}
                    ],
                )
            )
        self.calls += 1
        self.seconds += time.monotonic() - start
        return result


class LocalEvidenceProcessor(EvidenceProcessor):
    def __init__(self, *args, speech_probability, mode="hard", threshold=0.8, **kwargs):
        super().__init__(*args, **kwargs)
        if mode not in {"hard", "soft", "eos_only"} or not 0 <= threshold <= 1:
            raise ValueError("Invalid local support policy")
        self.probability = speech_probability
        self.mode = mode
        self.threshold = threshold

    def __call__(self, input_ids, scores):
        if not self.weight or (self.calls == 0 and self.reject):
            return super().__call__(input_ids, scores)
        if scores.shape[0] != 1 or not self.topk:
            raise ValueError("Supports batch=1 greedy topk decoding only")
        start = time.monotonic()
        mask = scores.new_full(scores.shape, -torch.inf)
        active = (
            self.initial_allowed
            if self.calls == 0 and self.initial_allowed is not None
            else self.allowed
        )
        mask[:, active] = scores[:, active]
        k = min(self.topk, int(torch.isfinite(mask[0, : self.eos]).sum()))
        ids = mask[0, : self.eos].topk(k).indices.tolist() + [self.eos]
        result = scores.new_full(scores.shape, -torch.inf)
        result[0, ids] = mask[0, ids]
        tokens = input_ids[0].tolist()
        current = clean_text(self.tokenizer.decode(tokens, skip_special_tokens=True))
        current_score = self.scorer.score(current)
        if not math.isfinite(current_score):
            raise RuntimeError("Current prefix has no CTC path")
        candidates = []
        for token in ids:
            if not torch.isfinite(result[0, token]):
                continue
            if token == self.eos:
                text = current
                evidence = self.scorer.score(current, final=True)
            else:
                text = clean_text(
                    self.tokenizer.decode(tokens + [token], skip_special_tokens=True)
                )
                evidence = self.scorer.score(text)
            delta = evidence - current_score
            units = max(1, len(text) - len(current))
            penalty = (
                delta
                if token == self.eos
                else min(0.0, delta + self.penalty_floor * units)
            )
            stats = None
            scale = 1.0
            if token != self.eos and math.isfinite(penalty) and penalty < 0:
                if self.mode == "eos_only":
                    scale = 0.0
                else:
                    stats = local_support(self.scorer, current, text, self.probability)
                    scale = (
                        float(stats["speech_support"] < self.threshold)
                        if self.mode == "hard"
                        else 1.0 - stats["speech_support"]
                    )
            before = float(result[0, token])
            result[0, token] += self.weight * scale * penalty
            candidates.append(
                dict(
                    token=token,
                    text=self.tokenizer.decode([token]),
                    raw_score=before,
                    evidence_delta=delta if math.isfinite(delta) else None,
                    characters=units,
                    penalty=penalty if math.isfinite(penalty) else None,
                    local_scale=scale,
                    local_support=stats,
                )
            )
        original = int(mask.argmax(-1)[0])
        selected = int(result.argmax(-1)[0])
        self.decisions.append(
            dict(
                step=self.calls,
                original=original,
                selected=selected,
                candidates=[
                    q for q in candidates if q["token"] in {original, selected}
                ],
            )
        )
        self.calls += 1
        self.seconds += time.monotonic() - start
        return result


def rejection_signal(log_probs, probabilities, threshold=0.5):
    n = min(5, len(probabilities))
    peak = float(
        torch.nn.functional.avg_pool1d(
            probabilities.float()[None, None, :], n, stride=1
        ).max()
    )
    blank = bool(torch.all(log_probs.argmax(-1) == 0))
    return dict(
        ctc_all_blank=blank,
        vad_peak100ms=peak,
        threshold=threshold,
        reject=blank and peak < threshold,
    )


@torch.inference_mode()
def generate(model, tokenizer, hidden, processor=None, native=False, max_tokens=128):
    kwargs = {}
    if not native:
        # Preserve the native beginning-space rule, but permit immediate EOT.
        # This change has its own matched baseline, independent of CTC.
        kwargs["begin_suppress_tokens"] = [220]
        kwargs["logits_processor"] = [processor]
    start = time.monotonic()
    out = model.generate(
        encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
        language="en",
        task="transcribe",
        return_timestamps=False,
        force_unique_generate_call=True,
        return_dict_in_generate=True,
        condition_on_prev_tokens=False,
        num_beams=1,
        do_sample=False,
        temperature=0.0,
        no_speech_threshold=None,
        logprob_threshold=None,
        compression_ratio_threshold=None,
        max_new_tokens=max_tokens,
        max_length=None,
        **kwargs,
    )
    tokens = out.sequences[0].tolist()
    return dict(
        text=tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        tokens=tokens,
        hit_token_limit=tokens[-1] != model.config.eos_token_id,
        seconds=time.monotonic() - start,
        scoring_seconds=processor.seconds if processor else 0.0,
        evidence_decisions=processor.decisions if processor else [],
    )

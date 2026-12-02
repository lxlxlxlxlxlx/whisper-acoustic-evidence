"""Acoustic sequence evidence from a frozen-encoder CTC head.

This is an evidence diagnostic and candidate scorer, not yet a complete Whisper
decoder. No reference transcript or oracle gap boundary is used by the search.
"""

import math
import torch
from torch.nn import functional as F
from .alphabet import encode, clean_text, min_frames


def vad_log_probs(log_probs, speech_probability, strength=0.0, floor=0.02):
    if log_probs.ndim != 2 or len(log_probs) != len(speech_probability):
        raise ValueError("Expected valid-frame [T,C] probabilities and [T] VAD")
    if not 0 < floor <= 1 or strength < 0:
        raise ValueError("Invalid VAD bias")
    if strength == 0:
        return log_probs
    p = speech_probability.to(log_probs).clamp(0, 1)
    delta = strength * (floor + (1 - floor) * p).log()
    biased = log_probs.clone()
    biased[:, 1:] += delta[:, None]
    # Blank is not downweighted on speech; CTC blank is not a silence label.
    return biased.log_softmax(-1)


@torch.no_grad()
def sequence_scores(log_probs, texts, batch_size=32):
    """Exact CTC log probabilities, summing alignments; impossible = -inf."""
    if log_probs.ndim != 2 or not torch.isfinite(log_probs).all():
        raise ValueError("Expected finite normalized [T,C] log probabilities")
    if not torch.allclose(
        log_probs.logsumexp(-1),
        torch.zeros(len(log_probs), device=log_probs.device),
        atol=1e-4,
    ):
        raise ValueError("Inputs must be log probabilities")
    targets = [encode(text) for text in texts]
    result = [float("-inf")] * len(texts)
    valid = [i for i, y in enumerate(targets) if min_frames(y) <= len(log_probs)]
    for start in range(0, len(valid), batch_size):
        indices = valid[start : start + batch_size]
        y = torch.tensor(
            [k for i in indices for k in targets[i]],
            dtype=torch.long,
            device=log_probs.device,
        )
        n = torch.full((len(indices),), len(log_probs), dtype=torch.long)
        m = torch.tensor([len(targets[i]) for i in indices], dtype=torch.long)
        lp = log_probs[:, None, :].expand(-1, len(indices), -1).contiguous().float()
        loss = F.ctc_loss(lp, y, n, m, blank=0, reduction="none", zero_infinity=False)
        if not torch.isfinite(loss).all():
            raise RuntimeError("Unexpected nonfinite CTC evidence")
        for i, value in zip(indices, loss):
            result[i] = -float(value)
    return result


def deletion_search(log_probs, text, penalty=8.0, max_steps=32):
    """Greedy complete-word deletions with a per-word preservation cost.

    Includes the empty hypothesis so an unsupported phrase need not be removed
    one word at a time. This diagnostic is deletion-only and cannot repair a
    baseline omission. Hitting max_steps is explicitly reported.
    """
    words = clean_text(text).split()
    original = list(range(len(words)))
    active = original[:]
    trace = []
    cache = {}

    def score_lists(lists):
        keys = [tuple(x) for x in lists]
        new = list(dict.fromkeys(k for k in keys if k not in cache))
        if new:
            vals = sequence_scores(
                log_probs, [" ".join(words[i] for i in key) for key in new]
            )
            cache.update(zip(new, vals))
        return [cache[k] + penalty * len(k) for k in keys]

    if penalty < 0:
        raise ValueError("Deletion penalty must be nonnegative")
    for step in range(max_steps):
        options = [active] + [active[:i] + active[i + 1 :] for i in range(len(active))]
        if active:
            options.append([])
        scores = score_lists(options)
        best = max(range(len(options)), key=lambda i: (scores[i], -i))
        if best == 0 or not scores[best] > scores[0] + 1e-5:
            break
        trace.append(
            dict(
                step=step + 1,
                removed=[i for i in active if i not in options[best]],
                gain=scores[best] - scores[0] if math.isfinite(scores[0]) else None,
            )
        )
        active = options[best]
    else:
        return dict(
            text=" ".join(words[i] for i in active),
            retained_indices=active,
            deleted_indices=[i for i in original if i not in active],
            trace=trace,
            hit_step_limit=True,
        )
    return dict(
        text=" ".join(words[i] for i in active),
        retained_indices=active,
        deleted_indices=[i for i in original if i not in active],
        trace=trace,
        hit_step_limit=False,
    )


class CTCPrefixScorer:
    """Cached exact CTC prefix mass and complete-sequence mass.

    Prefix mass sums over paths whose collapsed sequence starts with the prefix.
    It is NOT the likelihood of forcing the partial text to explain all frames.
    Forward recurrences use float64 cumulative log-sums to avoid thousands of
    per-frame Python/GPU dispatches. Repeated labels require a blank transition.
    """

    def __init__(self, log_probs):
        if (
            log_probs.ndim != 2
            or not len(log_probs)
            or not torch.isfinite(log_probs).all()
        ):
            raise ValueError("Expected finite valid-frame CTC log probabilities")
        self.lp = log_probs.double()
        self.blank = self.lp[:, 0].cumsum(0)
        self.blank_before = torch.cat([self.blank.new_zeros(1), self.blank[:-1]])
        neg = torch.full_like(self.blank, float("-inf"))
        self.cache = {"": (neg, self.blank, self.blank.new_zeros(()))}

    def state(self, text):
        text = clean_text(text)
        if text in self.cache:
            return self.cache[text]
        # Spaces inside the target must survive recursive prefix construction.
        prefix = ""
        for char in text:
            nxt = prefix + char
            if nxt not in self.cache:
                from .alphabet import CHAR_TO_ID

                nb, b, _ = self.cache[prefix]
                previous = (
                    b if prefix and prefix[-1] == char else torch.logaddexp(nb, b)
                )
                initial = 0.0 if not prefix else float("-inf")
                phi = torch.cat([previous.new_tensor([initial]), previous[:-1]])
                lc = self.lp[:, CHAR_TO_ID[char]]
                cum = lc.cumsum(0)
                before = torch.cat([cum.new_zeros(1), cum[:-1]])
                new_nb = cum + torch.logcumsumexp(phi - before, dim=0)
                nb_before = torch.cat([new_nb.new_tensor([float("-inf")]), new_nb[:-1]])
                new_b = self.blank + torch.logcumsumexp(
                    nb_before - self.blank_before, dim=0
                )
                mass = torch.logsumexp(phi + lc, dim=0)
                self.cache[nxt] = (new_nb, new_b, mass)
            prefix = nxt
        return self.cache[text]

    def score(self, text, final=False):
        nb, b, prefix_mass = self.state(text)
        return float(torch.logaddexp(nb[-1], b[-1]) if final else prefix_mass)

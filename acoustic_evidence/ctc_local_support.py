"""CTC-conditioned temporal support; frozen round2 scorer is unchanged.

Both arrival distributions condition on the SAME proposed prefix. No reference
alignment is required. The old prefix's last char anchors the temporal span.
"""

import torch
from .alphabet import CHAR_TO_ID, clean_text


def _future_events(log_stay, log_event):
    """Sum events strictly after each frame, with intervening stays."""
    cum = log_stay.cumsum(0)
    before = torch.cat((cum.new_zeros(1), cum[:-1]))
    suffix = torch.logcumsumexp((before + log_event).flip(0), 0).flip(0)
    return torch.cat((suffix[1:], suffix.new_full((1,), -torch.inf))) - cum


def arrival_posterior(scorer, text, first_index):
    """First-arrival posteriors for one earlier and the final character.

    first_index is zero based in clean_text(text). The result conditions on
    collapsed paths starting with text; frames after completing it are free.
    """
    text = clean_text(text)
    if not text or not 0 <= first_index < len(text):
        raise ValueError("Expected a nonempty prefix and valid character index")
    scorer.state(text)  # Populate exact parents, INCLUDING trailing spaces.
    lp = scorer.lp
    log_mass = scorer.cache[text][2]
    if not torch.isfinite(log_mass):
        raise ValueError("Prefix cannot be aligned to valid frames")

    def arrival(index):
        parent, char = text[:index], text[index]
        nb, blank, _ = scorer.cache[parent]
        previous = (
            blank if parent and parent[-1] == char else torch.logaddexp(nb, blank)
        )
        initial = 0.0 if not parent else -torch.inf
        phi = torch.cat((lp.new_tensor([initial]), previous[:-1]))
        return phi + lp[:, CHAR_TO_ID[char]]

    last = (arrival(len(text) - 1) - log_mass).exp()
    backward_nb = torch.zeros_like(lp[:, 0])
    for index in range(len(text) - 2, first_index - 1, -1):
        current, nxt = text[index : index + 2]
        emit_next = lp[:, CHAR_TO_ID[nxt]] + backward_nb
        backward_blank = _future_events(lp[:, 0], emit_next)
        exit_current = lp[:, 0] + backward_blank
        if current != nxt:
            exit_current = torch.logaddexp(exit_current, emit_next)
        backward_nb = _future_events(lp[:, CHAR_TO_ID[current]], exit_current)
    first = (arrival(first_index) + backward_nb - log_mass).exp()
    return first, last


def local_support(scorer, current, proposed, speech_probability):
    """Posterior expected VAD support of the proposed prefix extension."""
    current, proposed = clean_text(current), clean_text(proposed)
    if not proposed.startswith(current):
        raise ValueError("Text normalization revised an existing prefix")
    if proposed == current:
        return dict(
            speech_support=1.0,
            expected_span_frames=0.0,
            silence_mass=0.0,
            first_seconds=None,
            last_seconds=None,
        )
    p = speech_probability.to(scorer.lp)
    if (
        len(p) != len(scorer.lp)
        or not torch.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("VAD must be valid probability for each valid frame")
    first_index = max(0, len(current) - 1)
    first, last = arrival_posterior(scorer, proposed, first_index)
    occupancy = first.cumsum(0) - torch.cat((last.new_zeros(1), last.cumsum(0)[:-1]))
    if float(occupancy.min()) < -1e-6:
        raise AssertionError("Non-monotonic conditional arrival distributions")
    occupancy = occupancy.clamp(0.0, 1.0)
    frames = occupancy.sum()
    support = (occupancy * p).sum() / frames.clamp_min(1e-12)
    time = torch.arange(len(p), device=p.device, dtype=p.dtype) * 0.02
    return dict(
        speech_support=float(support),
        expected_span_frames=float(frames),
        silence_mass=float((occupancy * (1.0 - p)).sum()),
        first_seconds=float((first * time).sum()),
        last_seconds=float((last * time).sum()),
    )

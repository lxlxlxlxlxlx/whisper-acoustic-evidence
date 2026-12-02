"""Diagnose the exact 10 remaining gap errors in Pass 2, and test Native Deep-Pause Beacon +
properly scaled gentle Key/Value alignment (`0.05` - `0.15` instead of `1.0`, avoiding logit saturation!).

Strictly forward-only (`torch.set_grad_enabled(False)`). Zero gradient descent.
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from wsp.analyze_wsp_subspaces import find_dormant_ffn_neurons
from wsp.experiment_circuits import (
    extract_circuit1_statistics,
    extract_circuit2_statistics,
    robust_subspace_dir,
)
from wsp.practice_eval import PracticeHarness
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def build_calibrated_circuit1_edit(
    pt: WhisperTurboMechanistic,
    pos_X: torch.Tensor,
    neg_X: torch.Tensor,
    null_rank: int = 24,
    gain: float = 45.0,
    n_neurons: int = 8,
) -> Dict[str, np.ndarray]:
    """Bug-fixed threshold selection: places `tau_rel` proportionally in the gap `[max(neg), min(pos)]`!"""
    u_ns = robust_subspace_dir(pos_X, neg_X, null_rank=null_rank)
    mu_n_proj = float((neg_X @ u_ns).mean())
    p_scores = (pos_X @ u_ns - mu_n_proj).cpu().numpy()
    n_scores = (neg_X @ u_ns - mu_n_proj).cpu().numpy()

    n_max = float(n_scores.max())
    p_min = float(p_scores.min())
    p_05 = float(np.percentile(p_scores, 5))
    # Proportional midpoint biased slightly toward n_max -> safe speech margin AND 100% pos firing!
    if p_min > n_max:
        tau_rel = n_max + 0.38 * (p_min - n_max)
    else:
        tau_rel = 0.5 * (float(np.percentile(n_scores, 99.5)) + p_05)
    tau_abs = mu_n_proj + tau_rel
    print(f"  [C1] Pos=[{p_min:+.2f}, {p_scores.max():+.2f}] | Neg=[{n_scores.min():+.2f}, {n_max:+.2f}] (p99={np.percentile(n_scores,99):+.2f}) -> tau_rel={tau_rel:+.2f}")

    dormant_idxs, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", neg_X[:500], top_k=n_neurons)
    emb = pt.weights["decoder/embeddings/weight"].float()
    ln_gamma = pt.weights["decoder/layer_norm/gamma"].float()
    halluc_toks = ["ĠThank", "Ġyou", "ĠYou", "Ġso", "ĠSo", "Ġ.", "ĠI"]
    h_ids = [pt.tokenizer.token_to_id(t) for t in halluc_toks if pt.tokenizer.token_to_id(t) is not None]
    raw_dir = ln_gamma * (emb[pt.eot_id] - emb[h_ids].mean(dim=0))
    v_eot = F.normalize(raw_dir - raw_dir.mean(), dim=0)

    w0 = pt.weights["decoder/layer_3/ffn/linear_0/weight"].float().clone()
    b0 = pt.weights["decoder/layer_3/ffn/linear_0/bias"].float().clone()
    w1 = pt.weights["decoder/layer_3/ffn/linear_1/weight"].float().clone()

    # Scale alpha dynamically with gap width so alpha * (p_min - tau_rel) >= 4.0 and alpha * (n_max - tau_rel) <= -4.0
    half_gap = max(0.5, 0.5 * (p_min - n_max))
    alpha = max(2.0, 5.0 / half_gap)
    per_neuron_out = (gain / n_neurons) * v_eot
    for idx in dormant_idxs:
        w0[idx] = alpha * u_ns
        b0[idx] = -alpha * tau_abs
        w1[:, idx] = per_neuron_out

    return {
        "decoder/layer_3/ffn/linear_0/weight": w0.cpu().numpy(),
        "decoder/layer_3/ffn/linear_0/bias": b0.cpu().numpy(),
        "decoder/layer_3/ffn/linear_1/weight": w1.cpu().numpy(),
    }


def compute_native_pause_direction(pt: WhisperTurboMechanistic, harness: PracticeHarness) -> torch.Tensor:
    """Extract Whisper's OWN native pre-LayerNorm encoder representation of deep silence/pauses
    inside speech clips (using the middle of 3s leading silence in `stress_speech`!).
    """
    w = pt.weights
    pause_vecs = []
    for k, wav in harness.stress_speech.items():
        if "leadsil" not in k:
            continue
        mel = pt.extract_mel(wav)
        x = F.gelu(F.conv1d(mel, w["encoder/conv1/weight"], w["encoder/conv1/bias"], stride=1, padding=1))
        x = F.gelu(F.conv1d(x, w["encoder/conv2/weight"], w["encoder/conv2/bias"], stride=2, padding=1))
        x = x.transpose(1, 2) + w["encoder/position_encodings/encodings"].unsqueeze(0)
        B, T, D = x.shape
        for l in range(32):
            lp = f"encoder/layer_{l}"
            h = pt._layer_norm(x, f"{lp}/self_attention/layer_norm")
            q, k_t, v = F.linear(h, w[f"{lp}/self_attention/linear_0/weight"], w[f"{lp}/self_attention/linear_0/bias"]).chunk(3, dim=-1)
            ao = F.scaled_dot_product_attention(
                q.view(B, T, 20, 64).transpose(1, 2),
                k_t.view(B, T, 20, 64).transpose(1, 2),
                v.view(B, T, 20, 64).transpose(1, 2),
            ).transpose(1, 2).contiguous().view(B, T, D)
            x = x + F.linear(ao, w[f"{lp}/self_attention/linear_1/weight"], w[f"{lp}/self_attention/linear_1/bias"])
            h_ff = pt._layer_norm(x, f"{lp}/ffn/layer_norm")
            x = x + F.linear(F.gelu(F.linear(h_ff, w[f"{lp}/ffn/linear_0/weight"], w[f"{lp}/ffn/linear_0/bias"])), w[f"{lp}/ffn/linear_1/weight"], w[f"{lp}/ffn/linear_1/bias"])
        # Frames 25..110 (0.5s .. 2.2s inside 3s silence before speech!)
        pause_vecs.append(x[0, 25:110].float())
    v_p = torch.cat(pause_vecs, dim=0).mean(dim=0)
    v_p = v_p - v_p.mean()
    return F.normalize(v_p, dim=0)


def main():
    pt = WhisperTurboMechanistic()
    harness = PracticeHarness()

    gap_31, sp_31, sp_eo, q_hats = extract_circuit2_statistics(pt, harness, enc_layer=31)
    v_pause = compute_native_pause_direction(pt, harness)

    # Also compute gentle alignment-head key repulsion vector (unit norm)
    enc_gamma = pt.weights["encoder/layer_norm/gamma"].float()
    align_heads = [(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)]
    g_align_k = torch.zeros(1280, device=pt.device)
    for l, h in align_heads:
        wk = pt.weights[f"decoder/layer_{l}/attention/linear_1/weight"].float()[64 * h : 64 * (h + 1), :]
        g_align_k += enc_gamma * (wk.T @ q_hats[(l, h)])
    g_align_k = F.normalize(g_align_k - g_align_k.mean(), dim=0)

    # Null vector from Pass 2 for comparison
    _, _, Vh_eo = torch.linalg.svd(sp_eo - sp_eo.mean(0), full_matrices=False)
    v_null = Vh_eo[-16:].mean(dim=0)
    v_null = F.normalize(v_null - v_null.mean(), dim=0)

    u_gap = robust_subspace_dir(gap_31, sp_31, null_rank=32)
    mu_sp = float((sp_31 @ u_gap).mean())
    g_scores = (gap_31 @ u_gap - mu_sp).cpu().numpy()
    s_scores = (sp_31 @ u_gap - mu_sp).cpu().numpy()
    print(f"L31 scores: Gap[min={g_scores.min():+.2f}, p05={np.percentile(g_scores,5):+.2f}, p10={np.percentile(g_scores,10):+.2f}, p50={np.median(g_scores):+.2f}] | Speech[p99={np.percentile(s_scores,99):+.2f}, p99.8={np.percentile(s_scores,99.8):+.2f}, max={s_scores.max():+.2f}]")

    dormant_31, _ = find_dormant_ffn_neurons(pt, "encoder/layer_31", sp_31[:1000], top_k=16)

    candidates = [
        ("Pass2_null_repro",   v_null,  3.16, 60.0),
        ("NativePause_g60",    v_pause, 2.80, 60.0),
        ("NativePause_g120",   v_pause, 2.60, 120.0),
        ("Pause_plus_0.08Key", F.normalize(v_pause - 0.08 * g_align_k, dim=0), 2.60, 100.0),
        ("Pause_plus_0.15Key", F.normalize(v_pause - 0.15 * g_align_k, dim=0), 2.60, 100.0),
        ("Null_plus_0.08Key",  F.normalize(v_null  - 0.08 * g_align_k, dim=0), 2.60, 80.0),
    ]

    for tag, v_dir, tau_rel, gain in candidates:
        print(f"\n=== {tag} (tau_rel={tau_rel}, gain={gain}) ===")
        tau_abs = mu_sp + tau_rel
        w0 = pt.weights["encoder/layer_31/ffn/linear_0/weight"].float().clone()
        b0 = pt.weights["encoder/layer_31/ffn/linear_0/bias"].float().clone()
        w1 = pt.weights["encoder/layer_31/ffn/linear_1/weight"].float().clone()
        alpha = 2.5
        for idx in dormant_31:
            w0[idx] = alpha * u_gap
            b0[idx] = -alpha * tau_abs
            w1[:, idx] = (gain / 16.0) * v_dir
        c2_edits = {
            "encoder/layer_31/ffn/linear_0/weight": w0.cpu().numpy(),
            "encoder/layer_31/ffn/linear_0/bias": b0.cpu().numpy(),
            "encoder/layer_31/ffn/linear_1/weight": w1.cpu().numpy(),
        }

        pt.reload_edited_tensors(c2_edits)
        pos_c1, neg_c1 = extract_circuit1_statistics(pt, harness)
        c1_edits = build_calibrated_circuit1_edit(pt, pos_c1, neg_c1, null_rank=24, gain=45.0, n_neurons=8)
        pt.reload_edited_tensors({})

        res = harness.evaluate_edits({**c2_edits, **c1_edits}, verbose=True)
        print(json.dumps(res, indent=2))

    harness.ws.reset_to_baseline()


if __name__ == "__main__":
    main()

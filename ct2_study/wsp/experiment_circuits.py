"""Weight-Space Programming Laboratory: Testing Circuit 1 & Circuit 2 on Disjoint Practice Suite.

Strictly forward-only (`torch.set_grad_enabled(False)`) + closed-form SVD/subspace algebra.
Zero gradient descent, zero autograd, zero touch of held-out benchmarks!
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from wsp import MODEL_DIR
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from wsp.analyze_wsp_subspaces import find_dormant_ffn_neurons
from wsp.practice_eval import PracticeHarness
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def robust_subspace_dir(pos_X: torch.Tensor, neg_X: torch.Tensor, null_rank: int = 24) -> torch.Tensor:
    """Compute macroscopic mean-difference direction projected orthogonal to the top-`null_rank`
    principal subspace of `neg_X` (centered around `neg_X.mean(0)`).
    Avoids high-dimensional overfitting while suppressing variance across all negative (speech) states!
    """
    pos_f = pos_X.float()
    neg_f = neg_X.float()
    mu_p = pos_f.mean(dim=0)
    mu_n = neg_f.mean(dim=0)
    dn = neg_f - mu_n
    # Economy SVD of centered negative activations
    _, _, Vh = torch.linalg.svd(dn, full_matrices=False)
    V_k = Vh[:null_rank].T  # [D, null_rank]
    diff = mu_p - mu_n
    proj_diff = diff - V_k @ (V_k.T @ diff)
    return F.normalize(proj_diff, dim=0)


def extract_circuit1_statistics(pt: WhisperTurboMechanistic, harness: PracticeHarness):
    """Collect post-LN inputs at `decoder/layer_3/ffn` on practice non-speech vs speech/gap steps."""
    ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    pos_vecs = []
    for k, wav in harness.nonspeech.items():
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        for ts_off in (0, 25, 100):
            dec = pt.decode_step_detailed(enc, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id + ts_off])
            x_pre = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
            h_ln = pt._layer_norm(x_pre, "decoder/layer_3/ffn/layer_norm")[0, 3].float().cpu()
            pos_vecs.append(h_ln)

    neg_vecs = []
    all_sp = {**harness.speech, **harness.stress_speech}
    for k, wav in all_sp.items():
        feats = pad_or_trim(ct.feature_extractor(wav))
        enc_ct = ct.encode(feats)
        gen = ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        if len(seq_ids) < 2:
            continue
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        dec = pt.decode_step_detailed(enc, full_in)
        x_pre = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        h_ln = pt._layer_norm(x_pre, "decoder/layer_3/ffn/layer_norm")[0].float().cpu()
        for s_idx in range(3, len(full_in) - 1):
            neg_vecs.append(h_ln[s_idx])

    for item in harness.erasure_suite[:18]:
        wav = item["masked_wav"]
        feats = pad_or_trim(ct.feature_extractor(wav))
        enc_ct = ct.encode(feats)
        gen = ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        dec = pt.decode_step_detailed(enc, full_in)
        x_pre = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        h_ln = pt._layer_norm(x_pre, "decoder/layer_3/ffn/layer_norm")[0].float().cpu()
        for s_idx in range(3, len(full_in) - 1):
            neg_vecs.append(h_ln[s_idx])

    return torch.stack(pos_vecs).cuda(), torch.stack(neg_vecs).cuda()


def build_circuit1_edit(
    pt: WhisperTurboMechanistic,
    pos_X: torch.Tensor,
    neg_X: torch.Tensor,
    null_rank: int = 24,
    gain: float = 40.0,
    n_neurons: int = 8,
) -> Dict[str, np.ndarray]:
    """Program `n_neurons` dormant GELU units in `decoder/layer_3/ffn` to emit `<|endoftext|>` on Non-Speech."""
    u_ns = robust_subspace_dir(pos_X, neg_X, null_rank=null_rank)
    mu_n_proj = float((neg_X @ u_ns).mean())
    p_scores = (pos_X @ u_ns - mu_n_proj).cpu().numpy()
    n_scores = (neg_X @ u_ns - mu_n_proj).cpu().numpy()
    print(f"[Circuit 1 (rank={null_rank})] Pos=[{p_scores.min():+.2f}, {p_scores.max():+.2f}] (p05={np.percentile(p_scores,5):+.2f}) | Neg=[{n_scores.min():+.2f}, {n_scores.max():+.2f}] (p99={np.percentile(n_scores,99):+.2f})")

    # Place threshold safely above max(n_scores) and well below min(p_scores)
    tau_rel = float(max(n_scores.max() + 2.0, 0.42 * p_scores.min()))
    tau_abs = mu_n_proj + tau_rel
    print(f"  Chosen threshold tau_rel={tau_rel:+.2f} (tau_abs={tau_abs:+.2f})")

    dormant_idxs, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", neg_X[:500], top_k=n_neurons)

    # Optimal residual direction before decoder/layer_norm to boost EOT and suppress top hallucinations
    emb = pt.weights["decoder/embeddings/weight"].float()
    ln_gamma = pt.weights["decoder/layer_norm/gamma"].float()
    halluc_toks = ["ĠThank", "Ġyou", "ĠYou", "Ġso", "ĠSo", "Ġ.", "ĠI"]
    h_ids = [pt.tokenizer.token_to_id(t) for t in halluc_toks if pt.tokenizer.token_to_id(t) is not None]
    h_mean = emb[h_ids].mean(dim=0)
    raw_dir = ln_gamma * (emb[pt.eot_id] - h_mean)
    raw_dir = raw_dir - raw_dir.mean()
    v_eot = F.normalize(raw_dir, dim=0)

    w0 = pt.weights["decoder/layer_3/ffn/linear_0/weight"].float().clone()
    b0 = pt.weights["decoder/layer_3/ffn/linear_0/bias"].float().clone()
    w1 = pt.weights["decoder/layer_3/ffn/linear_1/weight"].float().clone()

    alpha = 2.0  # steep enough that 2.0 * (-2.0) = -4.0 -> GELU(-4.0) == 0.0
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


def extract_circuit2_statistics(pt: WhisperTurboMechanistic, harness: PracticeHarness, enc_layer: int = 31):
    """Collect encoder FFN_LN frame states at `enc_layer`, speech `enc_out` states, and decoder Q vectors."""
    ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    w = pt.weights

    def run_enc_to_layer(mel: torch.Tensor):
        x = F.gelu(F.conv1d(mel, w["encoder/conv1/weight"], w["encoder/conv1/bias"], stride=1, padding=1))
        x = F.gelu(F.conv1d(x, w["encoder/conv2/weight"], w["encoder/conv2/bias"], stride=2, padding=1))
        x = x.transpose(1, 2) + w["encoder/position_encodings/encodings"].unsqueeze(0)
        B, T, D = x.shape
        target_h = None
        for l in range(32):
            lp = f"encoder/layer_{l}"
            h = pt._layer_norm(x, f"{lp}/self_attention/layer_norm")
            qkv = F.linear(h, w[f"{lp}/self_attention/linear_0/weight"], w[f"{lp}/self_attention/linear_0/bias"])
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, T, 20, 64).transpose(1, 2)
            k = k.view(B, T, 20, 64).transpose(1, 2)
            v = v.view(B, T, 20, 64).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).contiguous().view(B, T, D)
            x = x + F.linear(ao, w[f"{lp}/self_attention/linear_1/weight"], w[f"{lp}/self_attention/linear_1/bias"])
            h_ff = pt._layer_norm(x, f"{lp}/ffn/layer_norm")
            if l == enc_layer:
                target_h = h_ff[0].float().cpu()
            ff = F.gelu(F.linear(h_ff, w[f"{lp}/ffn/linear_0/weight"], w[f"{lp}/ffn/linear_0/bias"]))
            x = x + F.linear(ff, w[f"{lp}/ffn/linear_1/weight"], w[f"{lp}/ffn/linear_1/bias"])
        enc_out = pt._layer_norm(x, "encoder/layer_norm")[0].float().cpu()
        return target_h, enc_out

    sp_h_list, sp_enc_out_list = [], []
    for scale in (1.0, 0.08):
        for clip_id, wav in harness.speech.items():
            wav_s = wav * scale
            segs, _ = ct.transcribe(wav_s, language="en", beam_size=1, best_of=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False, word_timestamps=True)
            words = [wd for s in segs if s.words for wd in s.words]
            th, eo = run_enc_to_layer(pt.extract_mel(wav_s))
            mask = np.zeros(1500, dtype=bool)
            for wd in words:
                f0 = max(0, int(round(wd.start * 50)))
                f1 = min(1500, max(f0 + 1, int(round(wd.end * 50))))
                mask[f0:f1] = True
            sp_h_list.append(th[mask])
            sp_enc_out_list.append(eo[mask])

    gap_h_list = []
    for item in harness.erasure_suite:
        th, _ = run_enc_to_layer(pt.extract_mel(item["masked_wav"]))
        f0 = int(round(item["start_sec"] * 50)) + 1
        f1 = int(round(item["end_sec"] * 50)) - 1
        if f1 <= f0:
            f0 = int(round(item["start_sec"] * 50))
            f1 = max(f0 + 1, int(round(item["end_sec"] * 50)))
        gap_h_list.append(th[f0:f1])

    # Compute mean Q directions per cross-attention head on speech
    q_hats = {}
    all_qs = [[[] for _ in range(20)] for _ in range(4)]
    for clip_id, wav in harness.speech.items():
        feats = pad_or_trim(ct.feature_extractor(wav))
        enc_ct = ct.encode(feats)
        gen = ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        S = len(full_in)
        tok_t = torch.tensor([full_in], dtype=torch.long, device=pt.device)
        x = w["decoder/embeddings/weight"][tok_t] + w["decoder/position_encodings/encodings"][:S].unsqueeze(0)
        causal_mask = torch.triu(torch.full((S, S), float("-inf"), device=pt.device), diagonal=1)
        for l in range(4):
            lp = f"decoder/layer_{l}"
            h_sa = pt._layer_norm(x, f"{lp}/self_attention/layer_norm")
            q, k, v = F.linear(h_sa, w[f"{lp}/self_attention/linear_0/weight"], w[f"{lp}/self_attention/linear_0/bias"]).chunk(3, dim=-1)
            q = q.view(1, S, 20, 64).transpose(1, 2)
            k = k.view(1, S, 20, 64).transpose(1, 2)
            v = v.view(1, S, 20, 64).transpose(1, 2)
            sa_p = F.softmax((q.float() @ k.float().transpose(-2, -1)) * (64**-0.5) + causal_mask, dim=-1).to(pt.dtype)
            x = x + F.linear((sa_p @ v).transpose(1, 2).contiguous().view(1, S, 1280), w[f"{lp}/self_attention/linear_1/weight"], w[f"{lp}/self_attention/linear_1/bias"])
            h_ca = pt._layer_norm(x, f"{lp}/attention/layer_norm")
            q_ca = F.linear(h_ca, w[f"{lp}/attention/linear_0/weight"], w[f"{lp}/attention/linear_0/bias"]).view(1, S, 20, 64).transpose(1, 2)
            for h in range(20):
                all_qs[l][h].append(q_ca[0, h, 3:, :].float().cpu())
            kv_ca = F.linear(enc, w[f"{lp}/attention/linear_1/weight"], w[f"{lp}/attention/linear_1/bias"])
            k_ca, v_ca = kv_ca.chunk(2, dim=-1)
            k_ca = k_ca.view(1, 1500, 20, 64).transpose(1, 2)
            v_ca = v_ca.view(1, 1500, 20, 64).transpose(1, 2)
            ca_p = F.softmax((q_ca.float() @ k_ca.float().transpose(-2, -1)) * (64**-0.5), dim=-1).to(pt.dtype)
            x = x + F.linear((ca_p @ v_ca).transpose(1, 2).contiguous().view(1, S, 1280), w[f"{lp}/attention/linear_2/weight"], w[f"{lp}/attention/linear_2/bias"])
            h_ff = pt._layer_norm(x, f"{lp}/ffn/layer_norm")
            x = x + F.linear(F.gelu(F.linear(h_ff, w[f"{lp}/ffn/linear_0/weight"], w[f"{lp}/ffn/linear_0/bias"])), w[f"{lp}/ffn/linear_1/weight"], w[f"{lp}/ffn/linear_1/bias"])

    for l in range(4):
        for h in range(20):
            Q = torch.cat(all_qs[l][h], dim=0)
            q_hats[(l, h)] = F.normalize(Q.mean(0), dim=0).cuda()

    return (
        torch.cat(gap_h_list, dim=0).cuda(),
        torch.cat(sp_h_list, dim=0).cuda(),
        torch.cat(sp_enc_out_list, dim=0).cuda(),
        q_hats,
    )


def build_circuit2_edit(
    pt: WhisperTurboMechanistic,
    gap_H: torch.Tensor,
    sp_H: torch.Tensor,
    sp_enc_out: torch.Tensor,
    q_hats: Dict[Tuple[int, int], torch.Tensor],
    enc_layer: int = 31,
    null_rank: int = 32,
    beacon_gain: float = 60.0,
    key_repulse: float = 3.0,
    target_dec_layers: Tuple[int, ...] = (2, 3),
    n_neurons: int = 16,
) -> Dict[str, np.ndarray]:
    """Program dormant GELU neurons in `encoder/layer_{enc_layer}/ffn` to emit an orthogonal
    silent-gap beacon `v_beacon` (which attenuates bled speech via encoder LayerNorm AND triggers
    Cross-Attention Key repulsion `-key_repulse` in `target_dec_layers`).
    """
    u_gap = robust_subspace_dir(gap_H, sp_H, null_rank=null_rank)
    mu_sp = float((sp_H @ u_gap).mean())
    g_scores = (gap_H @ u_gap - mu_sp).cpu().numpy()
    s_scores = (sp_H @ u_gap - mu_sp).cpu().numpy()
    print(f"[Circuit 2 L{enc_layer} (rank={null_rank})] Gap=[p10={np.percentile(g_scores,10):+.2f}, p50={np.median(g_scores):+.2f}] | Speech=[p99={np.percentile(s_scores,99):+.2f}, max={s_scores.max():+.2f}]")

    # Threshold safely above 99.8th pct of speech so real speech frames aren't triggered
    tau_rel = float(max(np.percentile(s_scores, 99.8) + 0.6, 0.55 * np.percentile(g_scores, 25)))
    tau_abs = mu_sp + tau_rel
    print(f"  Chosen gap threshold tau_rel={tau_rel:+.2f} (tau_abs={tau_abs:+.2f})")

    # Construct `v_beacon` in the LOWEST-variance singular subspace of `sp_enc_out`!
    # That way `b_gap` after `encoder/layer_norm` has near-ZERO projection on ANY real speech frame!
    _, S_vals, Vh_eo = torch.linalg.svd(sp_enc_out - sp_enc_out.mean(0), full_matrices=False)
    # Pick a fixed combination of bottom singular vectors (orthogonal to top-1200 speech directions!)
    v_null = Vh_eo[-16:].mean(dim=0)
    v_null = v_null - v_null.mean()  # zero-mean for LayerNorm invariance
    v_beacon = F.normalize(v_null, dim=0)

    # Resulting direction in `enc_out` when `v_beacon` dominates LayerNorm:
    enc_gamma = pt.weights["encoder/layer_norm/gamma"].float()
    b_gap_dir = F.normalize(enc_gamma * v_beacon, dim=0)
    # Check orthogonality on real speech enc_out:
    sp_leak = (sp_enc_out @ b_gap_dir).abs().max().item()
    print(f"  Max |<sp_enc_out, b_gap_dir>| across all {len(sp_enc_out)} speech frames: {sp_leak:.5f}")

    lp = f"encoder/layer_{enc_layer}"
    dormant_idxs, _ = find_dormant_ffn_neurons(pt, lp, sp_H[:1000], top_k=n_neurons)

    w0 = pt.weights[f"{lp}/ffn/linear_0/weight"].float().clone()
    b0 = pt.weights[f"{lp}/ffn/linear_0/bias"].float().clone()
    w1 = pt.weights[f"{lp}/ffn/linear_1/weight"].float().clone()

    alpha = 2.5
    per_n = (beacon_gain / n_neurons) * v_beacon
    for idx in dormant_idxs:
        w0[idx] = alpha * u_gap
        b0[idx] = -alpha * tau_abs
        w1[:, idx] = per_n

    edits = {
        f"{lp}/ffn/linear_0/weight": w0.cpu().numpy(),
        f"{lp}/ffn/linear_0/bias": b0.cpu().numpy(),
        f"{lp}/ffn/linear_1/weight": w1.cpu().numpy(),
    }

    if key_repulse != 0.0:
        for dl in target_dec_layers:
            ca_w1 = pt.weights[f"decoder/layer_{dl}/attention/linear_1/weight"].float().clone()  # [2560, 1280]
            # Rows 0..1280 are W_K (20 heads x 64)
            for h in range(20):
                q_h = q_hats[(dl, h)]  # [64] unit vector
                r0, r1 = 64 * h, 64 * (h + 1)
                ca_w1[r0:r1, :] = ca_w1[r0:r1, :] - key_repulse * torch.outer(q_h, b_gap_dir)
            edits[f"decoder/layer_{dl}/attention/linear_1/weight"] = ca_w1.cpu().numpy()

    return edits


def main():
    pt = WhisperTurboMechanistic()
    harness = PracticeHarness()

    print("=== BASELINE ON PRACTICE HARNESS ===")
    base_res = harness.evaluate_edits({})
    print(json.dumps(base_res, indent=2))

    pos_c1, neg_c1 = extract_circuit1_statistics(pt, harness)
    c1_edits = build_circuit1_edit(pt, pos_c1, neg_c1, null_rank=24, gain=40.0, n_neurons=8)

    print("\n=== PASS 1: CIRCUIT 1 ONLY (NON-SPEECH GATE) ===")
    r1 = harness.evaluate_edits(c1_edits)
    print(json.dumps(r1, indent=2))

    gap_H, sp_H, sp_eo, q_hats = extract_circuit2_statistics(pt, harness, enc_layer=31)

    for beacon_g, k_rep, d_layers in [
        (60.0, 0.0, (2, 3)),
        (60.0, 1.5, (2, 3)),
        (60.0, 3.0, (2, 3)),
        (60.0, 5.0, (2, 3)),
        (60.0, 3.0, (1, 2, 3)),
    ]:
        print(f"\n=== PASS: C2(L31, beacon={beacon_g}, k_rep={k_rep}, d_layers={d_layers}) ONLY (BEFORE C1 RE-CALIBRATION) ===")
        c2_edits = build_circuit2_edit(
            pt, gap_H, sp_H, sp_eo, q_hats,
            enc_layer=31, null_rank=32, beacon_gain=beacon_g, key_repulse=k_rep, target_dec_layers=d_layers
        )
        # Note: if C2 modifies enc_out on silent frames, re-check combined C1 + C2!
        pt.reload_edited_tensors(c2_edits)
        pos_c1_after, neg_c1_after = extract_circuit1_statistics(pt, harness)
        c1_matched = build_circuit1_edit(pt, pos_c1_after, neg_c1_after, null_rank=24, gain=40.0, n_neurons=8)
        pt.reload_edited_tensors({})  # restore pt to baseline for next iteration

        merged = {**c2_edits, **c1_matched}
        res = harness.evaluate_edits(merged)
        print(json.dumps(res, indent=2))

    harness.ws.reset_to_baseline()


if __name__ == "__main__":
    main()

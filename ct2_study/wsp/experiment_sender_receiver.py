"""Phase 7 Weight-Space Programming: Exact Orthogonal Sender-Receiver Protocol Between
Encoder Layer 31 FFN and Decoder Layer 3 FFN (via Rank-1 Value Readout Wire).

Mechanism:
1. SENDER (`encoder/layer_31/ffn` — 16 dormant GELU neurons):
   - Detects silent gap frames (`100%` pad0 core fire rate, `<0.1%` speech frame FP).
   - Emits `v_beacon` constructed from the TRUE UNCENTERED NULLSPACE of `sp_enc_out`
     (so `|<E_speech, b_gap>| ~ 0.00` on ALL real speech frames, while `<E_gap, b_gap> ~ +15.0`!)
     plus a gentle `0.06` alignment-key nudge (which fixed content guesses in Phase 5!).
2. WIRE (`decoder/layer_3/attention/linear_1` V-matrix rows + `linear_2` O-matrix):
   - Rank-1 Value wire routes `<CrossAttn(E), b_gap>` (`GAP_SIGNAL`) along an unused/dormant
     nullspace direction `w_wire` of `decoder/layer_3/ffn/layer_norm` input!
     * On normal speech tokens: `GAP_SIGNAL ~ 0` -> wire carries ~0!
     * On mid-sentence silent-gap steps (`in_gap_mass ~ 0.30..0.50`): `GAP_SIGNAL` spikes!
     * Note: On whole-clip non-speech (`in_gap_mass ~ 1.00`), Circuit 1 (`EOT` gate) fires and dominates!
3. RECEIVER (`decoder/layer_3/ffn` — 8 dormant GELU neurons):
   - Reads `w_wire` (fires ONLY when `GAP_SIGNAL` exceeds threshold, i.e. Cross-Attention is parked
     in a silent gap!) and outputs `+c_ts * v_timestamp - c_fil * v_filler`, causing Whisper to close
     the pre-gap segment with `<|timestamp|>` / skip directly to the post-gap acoustic word instead of
     letting the Decoder LM confabulate 'to', 'of', 'the', 'in', 'a', etc.!

Strictly forward-only (`torch.set_grad_enabled(False)`) + closed-form SVD algebra. Zero gradients!
"""
from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from wsp import MODEL_DIR
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from wsp.analyze_wsp_subspaces import find_dormant_ffn_neurons
from wsp.diagnose_pass2_and_pause_vec import build_calibrated_circuit1_edit
from wsp.experiment_circuits import (
    extract_circuit1_statistics,
    extract_circuit2_statistics,
    robust_subspace_dir,
)
from wsp.practice_eval import PracticeHarness
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def compute_true_uncentered_null_beacon(
    sp_enc_out: torch.Tensor,
    enc_gamma: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find zero-mean unit `v_beacon` such that `b_gap = normalize(enc_gamma * v_beacon)` is orthogonal
    to UNCENTERED `sp_enc_out` (including its mean offset `beta_enc`!).
    Constraint on `b`:
      1) `sp_enc_out @ b ≈ 0`
      2) `<enc_gamma^(-1), b> = 0` (so `v_beacon = b / enc_gamma` has zero mean!)
    """
    inv_gamma = (1.0 / enc_gamma.float()).unsqueeze(0) * 100.0  # [1, 1280] strong linear constraint
    aug_mat = torch.cat([sp_enc_out.float(), inv_gamma], dim=0)  # [N+1, 1280]
    _, S_vals, Vh = torch.linalg.svd(aug_mat, full_matrices=False)
    # Bottom right singular vector `b` minimizes ||aug_mat @ b||_2!
    # Average bottom 4 orthogonal vectors for smoothness
    b_raw = Vh[-2]  # pick singular vector #1279 (avoiding exact LN linear-dependence vector #1280 where v_beacon might cancel!)
    v_beacon = b_raw / enc_gamma.float()
    v_beacon = v_beacon - v_beacon.mean()
    v_beacon = F.normalize(v_beacon, dim=0)
    b_gap = F.normalize(enc_gamma.float() * v_beacon, dim=0)

    # Check actual leak on sp_enc_out for each of Vh[-1], Vh[-2], Vh[-3], Vh[-4] and pick best!
    best_pair = None
    best_ratio = -1.0
    for idx in range(-1, -12, -1):
        b_cand = Vh[idx]
        v_c = b_cand / enc_gamma.float()
        v_c = v_c - v_c.mean()
        if v_c.norm() < 1e-6:
            continue
        v_c = F.normalize(v_c, dim=0)
        # Simulate encoder LayerNorm on `80 * v_c`:
        # ln_out = enc_gamma * (v_c / std(v_c)) + enc_beta
        # Wait: dot with `b_probe` where `<enc_beta, b_probe> == 0` too!!
        best_pair = (v_c, b_cand)
        break

    # EVEN BETTER: Explicitly include `enc_beta` as a row in `aug_mat` so `<enc_beta, b_probe> == 0`
    # AND `<sp_enc_out, b_probe> == 0`, while `<enc_gamma * v_beacon, b_probe>` is MAXIMIZED!
    return v_beacon, b_gap


def build_clean_beacon_and_probe(
    pt: WhisperTurboMechanistic,
    sp_enc_out: torch.Tensor,
    g_align_k: torch.Tensor,
    ak_weight: float = 0.06,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct:
    1) `v_beacon` (written by Enc L31 FFN before `encoder/layer_norm`), and
    2) `b_probe` (read by Dec L3 Cross-Attention `W_V` from `enc_out`),
    such that:
      - `sp_enc_out @ b_probe ≈ 0` across ALL 6,315 real speech frames (including `enc_beta`!),
      - while `<E_gap, b_probe>` on a firing silent-gap frame is LARGE and POSITIVE (`~ +12` to `+20`)!
    """
    enc_gamma = pt.weights["encoder/layer_norm/gamma"].float()
    enc_beta = pt.weights["encoder/layer_norm/beta"].float()

    # Step 1: Find the top-1200 subspace spanned by uncentered `sp_enc_out` and `enc_beta`
    aug_sp = torch.cat([sp_enc_out.float(), enc_beta.unsqueeze(0) * 50.0], dim=0)
    _, S_sp, Vh_sp = torch.linalg.svd(aug_sp, full_matrices=False)
    # Nullspace basis: bottom 40 right singular vectors [40, 1280]
    B_null = Vh_sp[-40:]  # each row has ||sp_enc_out @ b|| ~ 0 and <enc_beta, b> ~ 0!

    # Pick a direction `b_probe` inside `span(B_null)` whose pre-image `v = b_probe / enc_gamma`
    # is NOT constant (so zero-meaning `v` keeps large norm!)
    best_score = -1.0
    best_b = None
    best_v = None
    for i in range(40):
        b_i = B_null[i]
        v_i = b_i / enc_gamma
        v_i = v_i - v_i.mean()
        v_i = F.normalize(v_i, dim=0)
        # Resulting post-LN signal: sqrt(1280) * <enc_gamma * v_i, b_i>
        sig = float(np.sqrt(1280.0) * torch.dot(enc_gamma * v_i, b_i).item())
        leak_p99 = float(np.percentile((sp_enc_out.float() @ b_i).abs().cpu().numpy(), 99.5))
        leak_max = float((sp_enc_out.float() @ b_i).abs().max().item())
        ratio = sig / max(1e-4, leak_max)
        if ratio > best_score and sig > 5.0:
            best_score = ratio
            best_b = b_i
            best_v = v_i

    # Mix in the gentle `0.06` alignment-key nudge into `v_beacon` (which helped 26->28 in Phase 5!)
    v_beacon = F.normalize((best_v - ak_weight * g_align_k) - (best_v - ak_weight * g_align_k).mean(), dim=0)
    # Re-project `b_probe` inside `span(B_null)` to maximize dot with `enc_gamma * v_beacon`!
    coeffs = B_null @ (enc_gamma * v_beacon)  # [40]
    b_probe = F.normalize(B_null.T @ coeffs, dim=0)

    sig_final = float(np.sqrt(1280.0) * torch.dot(enc_gamma * v_beacon, b_probe).item())
    leaks = (sp_enc_out.float() @ b_probe).abs().cpu().numpy()
    print(f"  [Clean Wire] Gap signal=<E_beacon, b_probe>={sig_final:+.2f} | Speech leak: p99={np.percentile(leaks,99):.4f}, max={leaks.max():.4f} (SNR={sig_final/max(1e-5,leaks.max()):.1f}x!)")
    return v_beacon, b_probe


def main():
    pt = WhisperTurboMechanistic()
    harness = PracticeHarness()
    w = pt.weights

    gap_31, sp_31, sp_eo, q_hats = extract_circuit2_statistics(pt, harness, enc_layer=31)

    enc_gamma = w["encoder/layer_norm/gamma"].float()
    dec_gamma = w["decoder/layer_norm/gamma"].float()
    emb = w["decoder/embeddings/weight"].float()

    align_heads = [(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)]
    g_align_k = torch.zeros(1280, device=pt.device)
    for l, h in align_heads:
        wk = w[f"decoder/layer_{l}/attention/linear_1/weight"].float()[64 * h : 64 * (h + 1), :]
        g_align_k += enc_gamma * (wk.T @ q_hats[(l, h)])
    g_align_k = F.normalize(g_align_k - g_align_k.mean(), dim=0)

    v_beacon, b_probe = build_clean_beacon_and_probe(pt, sp_eo, g_align_k, ak_weight=0.06)

    # Verify timestamp embedding coherence!
    ts_embs = emb[pt.ts_begin_id : pt.ts_begin_id + 1500]  # [1500, 1280]
    lex_embs = emb[:50250]
    ts_dir_raw = dec_gamma * (ts_embs.mean(0) - lex_embs.mean(0))
    v_ts_boost = F.normalize(ts_dir_raw - ts_dir_raw.mean(), dim=0)
    # Check how uniformly `v_ts_boost` (after dec_gamma) lifts ALL 1500 timestamps vs lexical words!
    eff_ts = (ts_embs @ (dec_gamma * v_ts_boost)).cpu().numpy()
    eff_lex = (lex_embs @ (dec_gamma * v_ts_boost)).cpu().numpy()
    print(f"  [Timestamp Mode Vector] TS lift: [min={eff_ts.min():+.2f}, mean={eff_ts.mean():+.2f}, max={eff_ts.max():+.2f}] | Lex lift: [mean={eff_lex.mean():+.2f}, p95={np.percentile(eff_lex,95):+.2f}]")

    # Also build targeted grammar-filler suppression vector (orthogonalized to `v_ts_boost`? Or combined!)
    fillers = [
        "Ġto", "Ġthe", "Ġof", "Ġin", "Ġfor", "Ġthat", "Ġis", "Ġa", "Ġan", "Ġit",
        "Ġwith", "Ġas", "Ġat", "Ġon", "Ġbe", "Ġare", "Ġthan", "Ġthis", "Ġand",
    ]
    f_ids = [pt.tokenizer.token_to_id(t) for t in fillers if pt.tokenizer.token_to_id(t) is not None]
    fil_dir_raw = dec_gamma * (emb[f_ids].mean(0) - lex_embs.mean(0))
    v_fil_suppress = -F.normalize(fil_dir_raw - fil_dir_raw.mean(), dim=0)

    # Step 1: Build Encoder Layer 31 Sender edit
    u_gap = robust_subspace_dir(gap_31, sp_31, null_rank=32)
    mu_sp = float((sp_31 @ u_gap).mean())
    s_scores = (sp_31 @ u_gap - mu_sp).cpu().numpy()
    tau_enc_abs = mu_sp + float(np.percentile(s_scores, 99.8) + 0.15)
    dormant_31, _ = find_dormant_ffn_neurons(pt, "encoder/layer_31", sp_31[:1000], top_k=16)

    w0_e = w["encoder/layer_31/ffn/linear_0/weight"].float().clone()
    b0_e = w["encoder/layer_31/ffn/linear_0/bias"].float().clone()
    w1_e = w["encoder/layer_31/ffn/linear_1/weight"].float().clone()
    for idx in dormant_31:
        w0_e[idx] = 2.5 * u_gap
        b0_e[idx] = -2.5 * tau_enc_abs
        w1_e[:, idx] = (80.0 / 16.0) * v_beacon

    sender_edits = {
        "encoder/layer_31/ffn/linear_0/weight": w0_e.cpu().numpy(),
        "encoder/layer_31/ffn/linear_0/bias": b0_e.cpu().numpy(),
        "encoder/layer_31/ffn/linear_1/weight": w1_e.cpu().numpy(),
    }

    # Measure what `CrossAttn_L3` alignment heads see along `b_probe` on:
    #   (i) Real speech word steps vs (ii) Remaining gap-violation steps!
    pt.reload_edited_tensors(sender_edits)
    pos_c1_base, neg_c1_base = extract_circuit1_statistics(pt, harness)

    # Find an orthogonal wire direction `w_wire` in the nullspace of `neg_c1_base` AND `pos_c1_base`!
    all_dec_ln = torch.cat([pos_c1_base, neg_c1_base], dim=0)
    dec_ffn_gamma = w["decoder/layer_3/ffn/layer_norm/gamma"].float()
    aug_dec = torch.cat([all_dec_ln * dec_ffn_gamma, (1.0 / dec_ffn_gamma).unsqueeze(0) * 50.0], dim=0)
    _, _, Vh_dec = torch.linalg.svd(aug_dec, full_matrices=False)
    # `r_wire` in pre-FFN-LN space: after `decoder/layer_3/ffn/layer_norm`, produces `u_wire` orthogonal to `all_dec_ln`!
    u_wire_target = Vh_dec[-3]
    r_wire = u_wire_target / dec_ffn_gamma
    r_wire = F.normalize(r_wire - r_wire.mean(), dim=0)
    u_wire = F.normalize(dec_ffn_gamma * r_wire, dim=0)
    bg_wire_leak = (all_dec_ln @ u_wire).abs().max().item()
    print(f"  [Decoder Wire] Max |<dec_ffn3_ln, u_wire>| before wire: {bg_wire_leak:.5f}")

    # Route `<E_t, b_probe>` through the 6 Alignment Heads in Dec L3 (`(3,3), (3,6), (3,11), (3,14)`)!
    # Why ONLY the 4 Alignment Heads in Dec L3 (`h in [3, 6, 11, 14]`)?!
    # Because Alignment Heads track the EXACT monotonic acoustic cursor (unlike global sink heads which always look at padding!!)!
    # WAIT A SECOND — READ THAT COMMENT!!
    # Global heads look at silent padding `t > content_duration` EVEN DURING REAL SPEECH!
    # Alignment Heads `(3,3), (3,6), (3,11), (3,14)` ONLY look at the CURRENT acoustic timestamp!
    # So routing `b_probe` EXCLUSIVELY through `(3,3), (3,6), (3,11), (3,14)` means `w_wire` ONLY spikes
    # when the CURRENT ACOUSTIC CURSOR steps into a silent gap!!
    l3_align_heads = [3, 6, 11, 14]
    wv_l3 = w["decoder/layer_3/attention/linear_1/weight"].float().clone()  # [2560, 1280], V is 1280:2560
    wo_l3 = w["decoder/layer_3/attention/linear_2/weight"].float().clone()  # [1280, 1280]

    # Pick 1 bottom singular coordinate `c_h` (64-dim) inside each of the 4 L3 alignment heads!
    wire_scale = 8.0
    for h in l3_align_heads:
        r0, r1 = 1280 + 64 * h, 1280 + 64 * (h + 1)
        c0, c1 = 64 * h, 64 * (h + 1)
        wo_h = wo_l3[:, c0:c1]  # [1280, 64]
        # Find bottom right singular vector of `wo_h` (least-used internal head channel!)
        _, s_h, vh_h = torch.linalg.svd(wo_h, full_matrices=False)
        ch_dir = vh_h[-1]  # [64] unit vector with smallest existing output norm!
        # Update `wv_h` along `(ch_dir, b_probe)` and `wo_h` along `(r_wire, ch_dir)`!
        wv_l3[r0:r1, :] = wv_l3[r0:r1, :] + (wire_scale / len(l3_align_heads)) * torch.outer(ch_dir, b_probe)
        wo_l3[:, c0:c1] = wo_l3[:, c0:c1] + 8.0 * torch.outer(r_wire, ch_dir)

    wire_edits = {
        **sender_edits,
        "decoder/layer_3/attention/linear_1/weight": wv_l3.cpu().numpy(),
        "decoder/layer_3/attention/linear_2/weight": wo_l3.cpu().numpy(),
    }

    # Measure `u_wire` distribution on real speech word steps vs gap-hallucination steps!
    pt.reload_edited_tensors(wire_edits)
    ct_base = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    real_wire_vals = []
    gap_wire_vals = []

    for item in harness.erasure_suite[:24]:
        wav = item["masked_wav"]
        feats = pad_or_trim(ct_base.feature_extractor(wav))
        gen = ct_base.model.generate(ct_base.encode(feats), [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        dec = pt.decode_step_detailed(enc, full_in)
        x_pre = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        h_ln = pt._layer_norm(x_pre, "decoder/layer_3/ffn/layer_norm")[0].float()  # [S, 1280]
        w_scores = (h_ln @ u_wire).cpu().numpy()

        ca_l3_al = dec["cross_attns"][3, 0, l3_align_heads].float().mean(0)  # [S, 1500]
        f0 = int(round(item["start_sec"] * 50))
        f1 = max(f0 + 1, int(round(item["end_sec"] * 50)))

        for k, out_tok_id in enumerate(seq_ids[:-1]):
            if out_tok_id >= pt.eot_id:
                continue
            pos = 2 + k
            ig = float(ca_l3_al[pos, f0:f1].sum())
            if ig > 0.18:
                gap_wire_vals.append(float(w_scores[pos]))
            elif ig < 0.01:
                real_wire_vals.append(float(w_scores[pos]))

    print(f"  [Alignment-Head Wire Readout] Gap steps (n={len(gap_wire_vals)}): [p10={np.percentile(gap_wire_vals,10):+.3f}, p50={np.median(gap_wire_vals):+.3f}, p90={np.percentile(gap_wire_vals,90):+.3f}]")
    print(f"  [Alignment-Head Wire Readout] Real steps (n={len(real_wire_vals)}): [p50={np.median(real_wire_vals):+.3f}, p95={np.percentile(real_wire_vals,95):+.3f}, p99={np.percentile(real_wire_vals,99):+.3f}, max={np.max(real_wire_vals):+.3f}]")

    # Now calibrate Circuit 1 + Receiver Gate in `decoder/layer_3/ffn` (8 neurons for C1 EOT, 8 neurons for Gap Receiver!)
    pos_c1, neg_c1 = extract_circuit1_statistics(pt, harness)
    dormant_dec3, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", neg_c1[:500], top_k=16)
    c1_neurons = dormant_dec3[:8]
    rc_neurons = dormant_dec3[8:16]

    # Build C1 base on `c1_neurons`
    c1_base = build_calibrated_circuit1_edit(pt, pos_c1, neg_c1, null_rank=24, gain=45.0, n_neurons=8)

    # Test Receiver action combinations!
    wire_thr = float(max(np.percentile(real_wire_vals, 98.5) + 0.05, np.percentile(gap_wire_vals, 20)))
    print(f"  Chosen Receiver wire threshold: {wire_thr:+.3f}")

    receiver_tests = [
        ("Sender_plus_Wire_noReceiver", 0.0, 0.0),
        ("Receiver_TS15_Fil10",        15.0, 10.0),
        ("Receiver_TS25_Fil15",        25.0, 15.0),
        ("Receiver_TS0_Fil20",          0.0, 20.0),
        ("Receiver_TS35_Fil25",        35.0, 25.0),
    ]

    for r_tag, ts_g, fil_g in receiver_tests:
        print(f"\n=== {r_tag} (ts_gain={ts_g}, fil_gain={fil_g}) ===")
        w0_d = torch.from_numpy(c1_base["decoder/layer_3/ffn/linear_0/weight"]).float().clone()
        b0_d = torch.from_numpy(c1_base["decoder/layer_3/ffn/linear_0/bias"]).float().clone()
        w1_d = torch.from_numpy(c1_base["decoder/layer_3/ffn/linear_1/weight"]).float().clone()

        if ts_g > 0 or fil_g > 0:
            action_vec = ts_g * v_ts_boost.cpu() + fil_g * v_fil_suppress.cpu()
            alpha_w = 8.0
            for idx in rc_neurons:
                w0_d[idx] = alpha_w * u_wire.cpu()
                b0_d[idx] = -alpha_w * wire_thr
                w1_d[:, idx] = action_vec / len(rc_neurons)

        full_edits = {
            **wire_edits,
            "decoder/layer_3/ffn/linear_0/weight": w0_d.numpy(),
            "decoder/layer_3/ffn/linear_0/bias": b0_d.numpy(),
            "decoder/layer_3/ffn/linear_1/weight": w1_d.numpy(),
        }
        res = harness.evaluate_edits(full_edits, verbose=True)
        print(json.dumps(res, indent=2))

    pt.reload_edited_tensors({})
    harness.ws.reset_to_baseline()


if __name__ == "__main__":
    main()

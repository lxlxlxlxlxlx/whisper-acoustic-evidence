"""Phase 7b Weight-Space Programming: Bug-Fixed Zero-Cross-Term Alignment-Head Value Wire (`ΔW_O = 0`).

Fixes the `ΔW_O @ b_V` cross-term discovered in `task-156`:
- By keeping `decoder/layer_3/attention/linear_2` (`W_O`) 100% UNMODIFIED (`ΔW_O = 0`) and choosing
  `r_wire` strictly inside `span(W_O_align)` (the 256-dim column space of the 4 L3 alignment heads
  `[3, 6, 11, 14]`, orthogonalized against the principal subspace of normal speech/non-speech decoder states!),
  `Δ(CA_out) = W_O_align @ (ΔW_V_align @ E_t)` has ZERO `b_V` cross-term and ZERO `W_V E_speech` cross-term!
- Consequently:
  * On all normal speech steps (`<b_probe, AlignAttn(E)> ~ 0.01`): wire perturbation is < 0.05!
  * On mid-sentence silent-gap steps (`<b_probe, AlignAttn(E)> ~ +5.0`): wire spikes cleanly, triggering
    8 dormant GELU Receiver neurons in `decoder/layer_3/ffn`!

Strictly forward-only (`torch.set_grad_enabled(False)`) + closed-form SVD/least-squares. Zero gradients!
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
from wsp.diagnose_pass2_and_pause_vec import build_calibrated_circuit1_edit
from wsp.experiment_circuits import (
    extract_circuit1_statistics,
    extract_circuit2_statistics,
    robust_subspace_dir,
)
from wsp.experiment_sender_receiver import build_clean_beacon_and_probe
from wsp.practice_eval import PracticeHarness
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


COMMON_FUNCTION_AND_FILLER_TOKENS = [
    "Ġthe", "Ġto", "Ġof", "Ġin", "Ġfor", "Ġthat", "Ġis", "Ġa", "Ġan", "Ġit",
    "Ġwith", "Ġas", "Ġat", "Ġon", "Ġbe", "Ġare", "Ġwas", "Ġwere", "Ġby", "Ġfrom",
    "Ġor", "Ġand", "Ġthis", "Ġthan", "Ġhave", "Ġhas", "Ġhad", "Ġnot", "Ġbut",
    "Ġabout", "Ġinto", "Ġover", "Ġafter", "Ġwill", "Ġwould", "Ġcan", "Ġcould",
    "Ġthere", "Ġtheir", "Ġthey", "Ġwe", "Ġyou", "Ġhe", "Ġshe", "Ġwho", "Ġwhich",
]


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

    # 1. Build clean Sender (`Enc L31` 16 dormant neurons) with 0.08 gentle alignment-key nudge
    v_beacon, b_probe = build_clean_beacon_and_probe(pt, sp_eo, g_align_k, ak_weight=0.08)

    u_gap = robust_subspace_dir(gap_31, sp_31, null_rank=32)
    mu_sp = float((sp_31 @ u_gap).mean())
    s_scores = (sp_31 @ u_gap - mu_sp).cpu().numpy()
    tau_enc_abs = mu_sp + float(np.percentile(s_scores, 99.8) + 0.08)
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

    # 2. Collect decoder pre-FFN3 states WITH sender active, to design a zero-interference wire in `span(W_O_l3_align)`!
    pt.reload_edited_tensors(sender_edits)
    pos_c1_s, neg_c1_s = extract_circuit1_statistics(pt, harness)
    all_ffn3_ln = torch.cat([pos_c1_s, neg_c1_s], dim=0)  # [N, 1280]

    # Column space of the 4 L3 alignment heads in `decoder/layer_3/attention/linear_2/weight`: [1280, 256]
    l3_align_heads = [3, 6, 11, 14]
    wo_l3 = w["decoder/layer_3/attention/linear_2/weight"].float()  # [1280, 1280], UNMODIFIED!
    cols = []
    for h in l3_align_heads:
        cols.append(wo_l3[:, 64 * h : 64 * (h + 1)])
    W_O_al = torch.cat(cols, dim=1)  # [1280, 256]

    # Map each of the 256 input coordinates `c in R^256` to its post-FFN3-LN effect `M_al @ c`:
    # Let `r(c) = W_O_al @ c - mean(W_O_al @ c)`. After `ffn/layer_norm`, direction is `dec_ffn_gamma * r(c)`.
    dec_ffn_gamma = w["decoder/layer_3/ffn/layer_norm/gamma"].float()  # [1280]
    W_O_al_zm = W_O_al - W_O_al.mean(dim=0, keepdim=True)  # [1280, 256]
    M_eff = dec_ffn_gamma.unsqueeze(1) * W_O_al_zm         # [1280, 256]

    # Find `c_star in R^256` that hasLARGE norm `||M_eff @ c_star||` while minimizing variance/projection on `all_ffn3_ln`!
    # Generalized Rayleigh / nullspace projection: project `M_eff` orthogonal to top-64 singular vectors of UNCENTERED `all_ffn3_ln`!
    _, _, Vh_bg = torch.linalg.svd(all_ffn3_ln, full_matrices=False)
    V_bg = Vh_bg[:96].T  # [1280, 96] top background subspace of decoder states
    M_proj = M_eff - V_bg @ (V_bg.T @ M_eff)  # [1280, 256]
    # Top right singular vector of `M_proj` gives `c_star` maximizing clean orthogonal wire signal per unit ||ΔW_V||!
    U_mp, S_mp, Vh_mp = torch.linalg.svd(M_proj, full_matrices=False)
    c_star = Vh_mp[0]                      # [256], unit norm!
    u_wire = F.normalize(M_proj @ c_star, dim=0)  # [1280], unit detector in `dec_ffn3_ln` space!

    bg_scores_before = (all_ffn3_ln @ u_wire).cpu().numpy()
    print(f"  [Zero-Cross-Term Wire] Top singular gain ||M_proj c*||={S_mp[0].item():.3f} | Background before wire: [{bg_scores_before.min():+.3f}, {bg_scores_before.max():+.3f}] (p99={np.percentile(np.abs(bg_scores_before),99):.3f})")

    # Write ONLY `ΔW_V` (`decoder/layer_3/attention/linear_1/weight` rows `1280:2560` for `h in [3,6,11,14]`)!
    # `ΔW_O = 0`!
    wv_l3 = w["decoder/layer_3/attention/linear_1/weight"].float().clone()
    wire_strength = 6.0
    for idx_h, h in enumerate(l3_align_heads):
        c_h = c_star[64 * idx_h : 64 * (idx_h + 1)]  # [64]
        r0, r1 = 1280 + 64 * h, 1280 + 64 * (h + 1)
        wv_l3[r0:r1, :] = wv_l3[r0:r1, :] + wire_strength * torch.outer(c_h, b_probe)

    wire_edits = {
        **sender_edits,
        "decoder/layer_3/attention/linear_1/weight": wv_l3.cpu().numpy(),
    }

    # Measure `u_wire` on Real Speech Steps vs Mid-Sentence Gap Steps!
    pt.reload_edited_tensors(wire_edits)
    pos_c1, neg_c1 = extract_circuit1_statistics(pt, harness)

    ct_sender = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    real_w, gap_w = [], []
    gap_examples = []
    for item in harness.erasure_suite:
        wav = item["masked_wav"]
        feats = pad_or_trim(ct_sender.feature_extractor(wav))
        gen = ct_sender.model.generate(ct_sender.encode(feats), [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        dec = pt.decode_step_detailed(enc, full_in)
        x_pre = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        h_ln = pt._layer_norm(x_pre, "decoder/layer_3/ffn/layer_norm")[0].float()
        ws = (h_ln @ u_wire).cpu().numpy()

        ca_l3_al = dec["cross_attns"][3, 0, l3_align_heads].float().mean(0)  # [S, 1500]
        f0 = int(round(item["start_sec"] * 50))
        f1 = max(f0 + 1, int(round(item["end_sec"] * 50)))
        for k, out_tok_id in enumerate(seq_ids[:-1]):
            if out_tok_id >= pt.eot_id:
                continue
            pos = 2 + k
            ig = float(ca_l3_al[pos, f0:f1].sum())
            tok_s = pt.tokenizer.id_to_token(out_tok_id)
            if ig > 0.15:
                gap_w.append(float(ws[pos]))
                gap_examples.append((item["id"], tok_s, round(ig, 3), round(float(ws[pos]), 3)))
            elif ig < 0.01:
                real_w.append(float(ws[pos]))

    # Also check ALL clean + quiet speech steps to be 100% sure real speech never crosses threshold!
    clean_sp_w = (neg_c1 @ u_wire).cpu().numpy()
    print(f"  [Wire Signal] Gap steps (n={len(gap_w)}): [p10={np.percentile(gap_w,10):+.3f}, p25={np.percentile(gap_w,25):+.3f}, p50={np.median(gap_w):+.3f}, max={np.max(gap_w):+.3f}]")
    print(f"  [Wire Signal] Real word steps (n={len(real_w)}): [p50={np.median(real_w):+.3f}, p99={np.percentile(real_w,99):+.3f}, p99.8={np.percentile(real_w,99.8):+.3f}, max={np.max(real_w):+.3f}]")
    print("  Sample gap step wire readings:", gap_examples[:10])

    # Build Receiver action vectors (properly scaled for pre-`decoder/layer_norm`, where `||x_pre_ln|| ~ 110`, `std ~ 3.0`!)
    # WAIT A SECOND! Earlier `norm(final_h)` was ~105, and what is `std(x_pre_ln)` before `decoder/layer_norm`?
    # Let's measure `std(x_pre_ln)` directly so we know exact logit-per-unit-gain!
    sample_dec = pt.decode_step_detailed(pt.encode(pt.extract_mel(harness.speech["ep04_a"]))[0], [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id])
    x_std = float(sample_dec["resid_after_layer"][3][0, 3].float().std().item())
    print(f"  Decoder pre-LN std = {x_std:.3f}")

    # Effective readout matrix: `W_eff = emb * dec_gamma` [51866, 1280]
    W_eff = emb * dec_gamma.unsqueeze(0)
    ts_vec = W_eff[pt.ts_begin_id : pt.ts_begin_id + 1500].mean(dim=0)
    lex_vec = W_eff[:50250].mean(dim=0)
    f_ids = [pt.tokenizer.token_to_id(t) for t in COMMON_FUNCTION_AND_FILLER_TOKENS if pt.tokenizer.token_to_id(t) is not None]
    fil_vec = W_eff[f_ids].mean(dim=0)

    v_ts = F.normalize((ts_vec - lex_vec) - (ts_vec - lex_vec).mean(), dim=0)
    v_anti_fil = F.normalize((lex_vec - fil_vec) - (lex_vec - fil_vec).mean(), dim=0)
    # Check exact logit change per 1.0 * x_std added along `v_ts` and `v_anti_fil`!
    d_ts = ((W_eff[pt.ts_begin_id : pt.ts_begin_id + 750] @ v_ts).mean() - (W_eff[f_ids] @ v_ts).mean()).item()
    d_af = ((W_eff[:50250] @ v_anti_fil).mean() - (W_eff[f_ids] @ v_anti_fil).mean()).item()
    print(f"  Per x_std unit: v_ts gives {d_ts:+.2f} d(TS-Filler) logits; v_anti_fil gives {d_af:+.2f} d(Lex-Filler) logits")

    # Build C1 + Receiver in `decoder/layer_3/ffn`
    dormant_dec3, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", neg_c1[:500], top_k=16)
    rc_neurons = dormant_dec3[8:16]
    c1_base = build_calibrated_circuit1_edit(pt, pos_c1, neg_c1, null_rank=24, gain=45.0, n_neurons=8)

    wire_thr = float(np.percentile(real_w, 99.5) + 0.20 * (np.median(gap_w) - np.percentile(real_w, 99.5)))
    print(f"  Chosen Receiver wire threshold: {wire_thr:+.3f}")

    tests = [
        ("0_Wire_Only_Check",       0.0,  0.0),
        ("1_AntiFiller_Mod",        0.0, 25.0),
        ("2_AntiFiller_Strong",     0.0, 45.0),
        ("3_TSBoost_Mod",          25.0,  0.0),
        ("4_Combo_TS20_AF25",      20.0, 25.0),
        ("5_Combo_TS30_AF40",      30.0, 40.0),
    ]

    for tag, g_ts, g_af in tests:
        print(f"\n=== {tag} (g_ts={g_ts}, g_af={g_af}) ===")
        w0_d = torch.from_numpy(c1_base["decoder/layer_3/ffn/linear_0/weight"]).float().clone()
        b0_d = torch.from_numpy(c1_base["decoder/layer_3/ffn/linear_0/bias"]).float().clone()
        w1_d = torch.from_numpy(c1_base["decoder/layer_3/ffn/linear_1/weight"]).float().clone()

        if g_ts > 0 or g_af > 0:
            act_v = (g_ts * v_ts + g_af * v_anti_fil).cpu()
            alpha_w = 4.0
            for idx in rc_neurons:
                w0_d[idx] = alpha_w * u_wire.cpu()
                b0_d[idx] = -alpha_w * wire_thr
                w1_d[:, idx] = act_v / len(rc_neurons)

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

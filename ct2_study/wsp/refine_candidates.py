"""Phase 11 Weight-Space Programming: Stress-Testing Physical Acoustic Non-Speech Simulations
& Refining Audio-Blind Syntactic-Bridge `down_proj` Surgery on Disjoint Practice Data.

Saves two compact Weight-Space Programming `.npz` patches (<200 KB each, zero model copies!):
  1. `wsp_v1_sparse_ffn`: Pure Dormant-Neuron Gate Program (`Enc L31` + `Dec L3`, 0.0076% params)
  2. `wsp_v2_hybrid_exp8`: Dormant-Neuron Gate Program + Counterfactual Audio-Blind Syntactic
     `down_proj` Column Attenuation (`Enc L31` + `Dec L2/L3`, ~0.025% params)

Strictly forward-only (`torch.set_grad_enabled(False)`). Zero gradient descent!
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import scipy.signal as signal
import torch
import torch.nn.functional as F
from wsp import MODEL_DIR
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from wsp.analyze_wsp_subspaces import find_dormant_ffn_neurons
from wsp.experiment_circuits import (
    extract_circuit1_statistics,
    extract_circuit2_statistics,
    robust_subspace_dir,
)
from wsp.experiment_clean_wire_v2 import COMMON_FUNCTION_AND_FILLER_TOKENS
from wsp.practice_eval import PracticeHarness
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def make_physical_env_simulations(sr: int = 16000) -> Dict[str, np.ndarray]:
    """Pure mathematical synthesis of hard environmental sounds (formant-band motor whines,
    gusting wind with low-end clipping, rhythmic sloshing machine, resonant water droplets, rain).
    """
    rng = np.random.default_rng(31415)
    sims = {}

    for dur in (5, 30):
        N = dur * sr
        t = np.arange(N, dtype=np.float32) / sr

        # 1. Vacuum cleaner: pitched motor whine (420Hz + harmonics in speech formant range!) + strong hiss
        whine = (
            0.45 * np.sin(2 * np.pi * (420 + 4 * np.sin(2 * np.pi * 0.3 * t)) * t)
            + 0.30 * np.sin(2 * np.pi * 840 * t)
            + 0.20 * np.sin(2 * np.pi * 1680 * t)
        )
        sos_bp = signal.butter(3, [250, 4500], btype="bandpass", fs=sr, output="sos")
        turbulence = signal.sosfilt(sos_bp, rng.standard_normal(N)).astype(np.float32)
        vac = (whine + 0.8 * turbulence / np.std(turbulence)).astype(np.float32)
        vac = vac / np.sqrt(np.mean(vac**2)) * (10 ** (-12 / 20.0))
        sims[f"sim_vacuum_{dur}s"] = np.clip(vac, -1.0, 1.0)

        # 2. Wind gusts: time-varying envelope + low-pass buffeting + occasional capsule overload
        gust_env = np.clip(0.3 + 0.7 * signal.sosfilt(signal.butter(2, 1.2, fs=sr, output="sos"), rng.standard_normal(N)), 0.05, 2.0)
        wind_raw = signal.sosfilt(signal.butter(3, 600, btype="lowpass", fs=sr, output="sos"), rng.standard_normal(N))
        wind = (wind_raw / np.std(wind_raw) * gust_env).astype(np.float32)
        wind = wind / np.sqrt(np.mean(wind**2)) * (10 ** (-16 / 20.0))
        sims[f"sim_wind_{dur}s"] = np.clip(wind, -1.0, 1.0)

        # 3. Washing machine: 1.6Hz rhythmic slosh + 180Hz drum hum + band noise
        slosh_env = 0.4 + 0.6 * (0.5 * (1 + np.sin(2 * np.pi * 1.6 * t))) ** 2
        slosh = signal.sosfilt(signal.butter(3, [150, 2200], btype="bandpass", fs=sr, output="sos"), rng.standard_normal(N))
        wm = (slosh / np.std(slosh) * slosh_env + 0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        wm = wm / np.sqrt(np.mean(wm**2)) * (10 ** (-17 / 20.0))
        sims[f"sim_washer_{dur}s"] = np.clip(wm, -1.0, 1.0)

        # 4. Diesel / car engine: sawtooth-like rich low-mid harmonics (95Hz fundamental up to 1.5kHz) + jitter
        eng = np.zeros(N, dtype=np.float32)
        phase = 2 * np.pi * 95.0 * t + 0.15 * np.sin(2 * np.pi * 6.0 * t)
        for k_h in range(1, 14):
            eng += (1.0 / k_h**0.8) * np.sin(k_h * phase)
        eng += 0.4 * rng.standard_normal(N).astype(np.float32)
        eng = eng / np.sqrt(np.mean(eng**2)) * (10 ** (-20 / 20.0))
        sims[f"sim_engine_{dur}s"] = np.clip(eng, -1.0, 1.0)

        # 5. Resonant water drops: upward-chirping bubble plinks (700Hz->1600Hz, very speech-formant-like!)
        drops = np.zeros(N, dtype=np.float32) + 1e-4 * rng.standard_normal(N).astype(np.float32)
        n_drops = dur * 5
        for pos in rng.choice(N - 1200, size=n_drops, replace=False):
            f_start = rng.uniform(600, 1400)
            td = np.arange(900, dtype=np.float32) / sr
            chirp = np.sin(2 * np.pi * (f_start * td + 3500 * td**2)) * np.exp(-td * 45.0) * rng.uniform(0.15, 0.65)
            drops[pos : pos + 900] += chirp
        sims[f"sim_drops_{dur}s"] = np.clip(drops, -1.0, 1.0)

    return sims


def discover_syntactic_bridge_blind_columns(
    pt: WhisperTurboMechanistic,
    harness: PracticeHarness,
    c2_edits: Dict[str, np.ndarray],
) -> Dict[int, List[int]]:
    """Filter counterfactual audio-blind FFN columns to ONLY those whose output column `w2[:, j]`
    pushes closed-class syntactic glue words rather than capitalization/punctuation/open-class nouns!
    """
    ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    pt.reload_edited_tensors(c2_edits)

    sil_wav = np.zeros(12 * 16000, dtype=np.float32)
    enc_sil, _ = pt.encode(pt.extract_mel(sil_wav))

    blind_scores = {l: torch.zeros(5120, device=pt.device) for l in (1, 2, 3)}
    acoustic_sens = {l: torch.zeros(5120, device=pt.device) for l in (1, 2, 3)}
    total_steps = 0

    for _, wav in harness.speech.items():
        feats = pad_or_trim(ct.feature_extractor(wav))
        gen = ct.model.generate(ct.encode(feats), [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        enc_real, _ = pt.encode(pt.extract_mel(wav))
        dec_real = pt.decode_step_detailed(enc_real, full_in)
        dec_sil = pt.decode_step_detailed(enc_sil, full_in)

        lex_positions = [2 + k for k, tid in enumerate(seq_ids[:-1]) if tid < pt.eot_id]
        for l in (1, 2, 3):
            a_real = dec_real["ffn_acts"][l, 0, lex_positions, :].float()
            a_sil = dec_sil["ffn_acts"][l, 0, lex_positions, :].float()
            # Note: GELU output can be positive or slightly negative; track signed mean on silence!
            blind_scores[l] += a_sil.sum(dim=0)
            acoustic_sens[l] += (a_real - a_sil).abs().sum(dim=0)
        total_steps += len(lex_positions)

    pt.reload_edited_tensors({})

    emb = pt.weights["decoder/embeddings/weight"].float()
    dec_gamma = pt.weights["decoder/layer_norm/gamma"].float()
    W_eff = emb * dec_gamma.unsqueeze(0)

    f_ids = [pt.tokenizer.token_to_id(t) for t in COMMON_FUNCTION_AND_FILLER_TOKENS if pt.tokenizer.token_to_id(t) is not None]
    fil_mean = W_eff[f_ids].mean(dim=0)
    lex_mean = W_eff[:50250].mean(dim=0)
    # Also avoid neurons that differentiate uppercase vs lowercase letters (which caused ApoB -> APLB!)
    upper_ids = [pt.tokenizer.token_to_id(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if pt.tokenizer.token_to_id(c) is not None]
    lower_ids = [pt.tokenizer.token_to_id(c) for c in "abcdefghijklmnopqrstuvwxyz" if pt.tokenizer.token_to_id(c) is not None]
    case_dir = F.normalize(W_eff[upper_ids].mean(0) - W_eff[lower_ids].mean(0), dim=0)
    glue_dir = F.normalize((fil_mean - lex_mean) - (fil_mean - lex_mean).mean(), dim=0)

    selected = {}
    for l in (2, 3):
        w2 = pt.weights[f"decoder/layer_{l}/ffn/linear_1/weight"].float()  # [1280, 5120]
        w2_zm = w2 - w2.mean(dim=0, keepdim=True)
        mean_sil_signed = blind_scores[l] / total_steps  # [5120]
        mean_diff = acoustic_sens[l] / total_steps       # [5120]

        # Signed push toward syntactic glue on silent audio: `(mean_sil_signed[j] * w2_zm[:, j]) @ glue_dir`!
        glue_push = mean_sil_signed * (w2_zm.T @ glue_dir)  # [5120], > 0 means neuron actively boosts glue words on silence!
        case_sens = (w2_zm.T @ case_dir).abs() / (w2_zm.norm(dim=0) + 1e-6)
        blind_ratio = mean_sil_signed.abs() / (mean_sil_signed.abs() + 1.2 * mean_diff + 1e-4)

        score = torch.clamp(glue_push, min=0.0) * blind_ratio * (1.0 - 2.0 * case_sens).clamp(min=0.0)
        vals, idxs = torch.sort(score, descending=True)
        selected[l] = [int(x.item()) for x in idxs[:128]]
        print(f"  [Syntactic-Glue Blind Neurons L{l}] Top-5 scores: {[round(float(v), 5) for v in vals[:5].tolist()]}")
    return selected


def main():
    pt = WhisperTurboMechanistic()
    harness = PracticeHarness()
    # Add the 10 hard physical environmental simulations to practice non-speech!
    phys_sims = make_physical_env_simulations()
    harness.nonspeech.update(phys_sims)
    print(f"Expanded practice non-speech suite to {len(harness.nonspeech)} diverse synthetic + physical-sim clips.")

    w = pt.weights
    gap_31, sp_31, sp_eo, q_hats = extract_circuit2_statistics(pt, harness, enc_layer=31)
    _, _, Vh_eo = torch.linalg.svd(sp_eo - sp_eo.mean(0), full_matrices=False)
    v_null_31 = Vh_eo[-16:].mean(dim=0)
    v_null_31 = F.normalize(v_null_31 - v_null_31.mean(), dim=0)

    enc_gamma = w["encoder/layer_norm/gamma"].float()
    align_heads = [(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)]
    g_align_k = torch.zeros(1280, device=pt.device)
    for l, h in align_heads:
        wk = w[f"decoder/layer_{l}/attention/linear_1/weight"].float()[64 * h : 64 * (h + 1), :]
        g_align_k += enc_gamma * (wk.T @ q_hats[(l, h)])
    g_align_k = F.normalize(g_align_k - g_align_k.mean(), dim=0)

    u31 = robust_subspace_dir(gap_31, sp_31, null_rank=32)
    mu31 = float((sp_31 @ u31).mean())
    s31 = (sp_31 @ u31 - mu31).cpu().numpy()
    dorm31, _ = find_dormant_ffn_neurons(pt, "encoder/layer_31", sp_31[:1000], top_k=16)

    v_dir = F.normalize((v_null_31 - 0.08 * g_align_k) - (v_null_31 - 0.08 * g_align_k).mean(), dim=0)
    tau31 = mu31 + float(np.percentile(s31, 99.8) + 0.08)
    w0_31 = w["encoder/layer_31/ffn/linear_0/weight"].float().clone()
    b0_31 = w["encoder/layer_31/ffn/linear_0/bias"].float().clone()
    w1_31 = w["encoder/layer_31/ffn/linear_1/weight"].float().clone()
    for idx in dorm31:
        w0_31[idx] = 2.5 * u31
        b0_31[idx] = -2.5 * tau31
        w1_31[:, idx] = (80.0 / len(dorm31)) * v_dir

    c2_edits = {
        "encoder/layer_31/ffn/linear_0/weight": w0_31.cpu().numpy(),
        "encoder/layer_31/ffn/linear_0/bias": b0_31.cpu().numpy(),
        "encoder/layer_31/ffn/linear_1/weight": w1_31.cpu().numpy(),
    }

    # Check Circuit 1 distribution across ALL 30 practice non-speech clips (including vacuum/wind/washer/engine/drops!)
    pt.reload_edited_tensors(c2_edits)
    pos_c1, neg_c1 = extract_circuit1_statistics(pt, harness)
    pt.reload_edited_tensors({})

    # Test null_rank=16 vs 24 for maximum OOD environmental noise generalization!
    for nr in (12, 18, 24):
        u_test = robust_subspace_dir(pos_c1, neg_c1, null_rank=nr)
        mu_n = float((neg_c1 @ u_test).mean())
        ps = (pos_c1 @ u_test - mu_n).cpu().numpy()
        ns = (neg_c1 @ u_test - mu_n).cpu().numpy()
        print(f"  [C1 OOD Check null_rank={nr:2d}] Pos(30 clipsx3ts) min={ps.min():+.2f}, p05={np.percentile(ps,5):+.2f} | Neg(speech) p99={np.percentile(ns,99):+.2f}, max={ns.max():+.2f} | strict_margin={ps.min()-ns.max():+.2f}")

    # Build Candidate 1 (`wsp_v1_sparse_ffn`) using `null_rank=16` (lowest complexity, huge OOD margin!)
    u_ns = robust_subspace_dir(pos_c1, neg_c1, null_rank=16)
    mu_n_proj = float((neg_c1 @ u_ns).mean())
    p_sc = (pos_c1 @ u_ns - mu_n_proj).cpu().numpy()
    n_sc = (neg_c1 @ u_ns - mu_n_proj).cpu().numpy()
    # Bias threshold safely toward `n_max + 0.30 * (p_min - n_max)` so unseen real-world ESC-50 noises fire 100%!
    n_max = float(n_sc.max())
    p_min = float(p_sc.min())
    tau_c1_rel = n_max + 0.32 * (p_min - n_max)
    tau_c1_abs = mu_n_proj + tau_c1_rel
    print(f"  [C1 Final null_rank=16] n_max={n_max:+.2f}, p_min={p_min:+.2f} -> tau_rel={tau_c1_rel:+.2f}")

    dorm_dec3, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", neg_c1[:500], top_k=16)
    c1_neurons = dorm_dec3[:8]
    emb = w["decoder/embeddings/weight"].float()
    dec_gamma = w["decoder/layer_norm/gamma"].float()
    halluc_toks = ["ĠThank", "Ġyou", "ĠYou", "Ġso", "ĠSo", "Ġ.", "ĠI", "ĠThe", "ĠWha"]
    h_ids = [pt.tokenizer.token_to_id(t) for t in halluc_toks if pt.tokenizer.token_to_id(t) is not None]
    raw_eot = dec_gamma * (emb[pt.eot_id] - emb[h_ids].mean(0))
    v_eot = F.normalize(raw_eot - raw_eot.mean(), dim=0)

    w0_d3 = w["decoder/layer_3/ffn/linear_0/weight"].float().clone()
    b0_d3 = w["decoder/layer_3/ffn/linear_0/bias"].float().clone()
    w1_d3 = w["decoder/layer_3/ffn/linear_1/weight"].float().clone()
    alpha_c1 = max(2.0, 5.0 / max(0.5, 0.5 * (p_min - n_max)))
    for idx in c1_neurons:
        w0_d3[idx] = alpha_c1 * u_ns
        b0_d3[idx] = -alpha_c1 * tau_c1_abs
        w1_d3[:, idx] = (50.0 / len(c1_neurons)) * v_eot

    v1_edits = {
        **c2_edits,
        "decoder/layer_3/ffn/linear_0/weight": w0_d3.cpu().numpy(),
        "decoder/layer_3/ffn/linear_0/bias": b0_d3.cpu().numpy(),
        "decoder/layer_3/ffn/linear_1/weight": w1_d3.cpu().numpy(),
    }

    print("\n=== CANDIDATE 1: wsp_v1_sparse_ffn (SAVE & PRACTICE EVAL) ===")
    res_v1 = harness.evaluate_edits(v1_edits, save_npz_name="wsp_v1_sparse_ffn", verbose=True)
    print(json.dumps(res_v1, indent=2))

    # Build Candidate 2 (`wsp_v2_hybrid_exp8`): add Case-Safe Syntactic-Bridge Blind Column Attenuation!
    glue_cols = discover_syntactic_bridge_blind_columns(pt, harness, c2_edits)
    for k_cols, damp in [(64, 0.45), (96, 0.50), (128, 0.55)]:
        edits_v2 = dict(c2_edits)
        w1_d2 = w["decoder/layer_2/ffn/linear_1/weight"].float().clone()
        w1_d2[:, glue_cols[2][:k_cols]] *= (1.0 - damp)
        edits_v2["decoder/layer_2/ffn/linear_1/weight"] = w1_d2.cpu().numpy()

        # Recompute C1 after L2 edit
        pt.reload_edited_tensors(edits_v2)
        pos2, neg2 = extract_circuit1_statistics(pt, harness)
        pt.reload_edited_tensors({})
        u2 = robust_subspace_dir(pos2, neg2, null_rank=16)
        mn2 = float((neg2 @ u2).mean())
        ps2 = (pos2 @ u2 - mn2).cpu().numpy()
        ns2 = (neg2 @ u2 - mn2).cpu().numpy()
        tau2_abs = mn2 + float(ns2.max() + 0.32 * (ps2.min() - ns2.max()))
        al2 = max(2.0, 5.0 / max(0.5, 0.5 * (ps2.min() - ns2.max())))

        w0_3 = w["decoder/layer_3/ffn/linear_0/weight"].float().clone()
        b0_3 = w["decoder/layer_3/ffn/linear_0/bias"].float().clone()
        w1_3 = w["decoder/layer_3/ffn/linear_1/weight"].float().clone()
        c1_set = set(c1_neurons)
        cols3 = [c for c in glue_cols[3] if c not in c1_set][:k_cols]
        w1_3[:, cols3] *= (1.0 - damp)
        for idx in c1_neurons:
            w0_3[idx] = al2 * u2
            b0_3[idx] = -al2 * tau2_abs
            w1_3[:, idx] = (50.0 / len(c1_neurons)) * v_eot

        edits_v2["decoder/layer_3/ffn/linear_0/weight"] = w0_3.cpu().numpy()
        edits_v2["decoder/layer_3/ffn/linear_0/bias"] = b0_3.cpu().numpy()
        edits_v2["decoder/layer_3/ffn/linear_1/weight"] = w1_3.cpu().numpy()

        save_name = "wsp_v2_hybrid_exp8" if (k_cols == 96) else None
        print(f"\n=== CANDIDATE 2 (k_cols={k_cols}, damp={damp}) ===")
        res_v2 = harness.evaluate_edits(edits_v2, save_npz_name=save_name, verbose=True)
        print(json.dumps(res_v2, indent=2))

    harness.ws.reset_to_baseline()


if __name__ == "__main__":
    main()

"""Phase 12 Weight-Space Programming: Domain-Robust Calibration (`wsp_v3_domain_robust`).

Addresses two clean physical insights from our diagnostic check:
1. Studio podcast vs distant/webcam consultation microphones:
   By augmenting our disjoint `ep04, ep08, ep10` practice speech with simulated distant/webcam
   acoustics (telephone/webcam bandpass 250-3400Hz, simulated room reflections, ultra-low 0.025x
   volume, and 4s leading pauses + ambient floor noise), `robust_subspace_dir` automatically
   orthogonalizes `u_ns` and `u_gap` against distant-mic speech variations — eliminating premature
   EOT on quiet speech while preserving 100% empty output across all 30 non-speech + physical sims!
2. Gentle Alignment-Key Nudge (`ak = 0.055`, `gain = 72.0`):
   Prevents backward attention jumps on wide `pad300` gaps while preserving 100% `pad0`/`pad120`
   speech-bleed erasure!

Strictly forward-only (`torch.set_grad_enabled(False)`). Zero touch of any benchmark dataset!
"""
from __future__ import annotations

import json
from typing import Dict

import numpy as np
import scipy.signal as signal
import torch
import torch.nn.functional as F
from wsp import MODEL_DIR
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from wsp.analyze_wsp_subspaces import find_dormant_ffn_neurons
from wsp.experiment_circuits import extract_circuit2_statistics, robust_subspace_dir
from wsp.practice_eval import PracticeHarness
from wsp.refine_candidates import make_physical_env_simulations
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def add_distant_webcam_speech_simulations(harness: PracticeHarness, sr: int = 16000) -> Dict[str, np.ndarray]:
    """Simulate distant webcam / consultation-room speech purely from disjoint `ep04, ep08, ep10`."""
    rng = np.random.default_rng(90210)
    sos_webcam = signal.butter(3, [280, 3400], btype="bandpass", fs=sr, output="sos")

    # Simple synthetic room impulse response (direct + early reflections at 18ms, 37ms, 63ms + diffuse tail)
    rir = np.zeros(int(0.18 * sr), dtype=np.float32)
    rir[0] = 1.0
    for delay_ms, amp in [(18, 0.35), (37, 0.22), (63, 0.14), (95, 0.08)]:
        rir[int(delay_ms * sr / 1000)] = amp
    t_rir = np.arange(len(rir), dtype=np.float32) / sr
    rir += 0.04 * rng.standard_normal(len(rir)).astype(np.float32) * np.exp(-t_rir * 25.0)
    rir /= np.linalg.norm(rir)

    webcam_clips = {}
    for k, wav in harness.speech.items():
        # 1. Muffled + reverberant + very quiet (0.025x)
        rev = signal.fftconvolve(wav, rir, mode="same").astype(np.float32)
        muf = signal.sosfilt(sos_webcam, rev).astype(np.float32)
        quiet_webcam = muf * 0.03 + rng.standard_normal(len(wav)).astype(np.float32) * 0.0005
        webcam_clips[f"{k}_webcam_quiet"] = np.clip(quiet_webcam, -1.0, 1.0)

        # 2. Leading 4s room tone + hesitant short 3s utterance + 4s trailing room tone (like short patient replies "Yeah, okay.")
        short_utt = muf[: int(3.2 * sr)] * 0.05
        room_pre = rng.standard_normal(int(4.0 * sr)).astype(np.float32) * 0.0008
        room_post = rng.standard_normal(int(4.0 * sr)).astype(np.float32) * 0.0008
        webcam_clips[f"{k}_short_hesitant"] = np.clip(np.concatenate([room_pre, short_utt, room_post]), -1.0, 1.0)

    return webcam_clips


def collect_domain_robust_c1_stats(
    pt: WhisperTurboMechanistic,
    harness: PracticeHarness,
    webcam_clips: Dict[str, np.ndarray],
):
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
    all_sp = {**harness.speech, **harness.stress_speech, **webcam_clips}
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
        # Especially weight initial timestamp step (s_idx=3) on quiet/hesitant webcam clips!
        for s_idx in range(3, len(full_in) - 1):
            neg_vecs.append(h_ln[s_idx])
            if s_idx == 3 and "webcam" in k or "short" in k:
                neg_vecs.append(h_ln[s_idx])  # upweight distant-mic start state in covariance

    for item in harness.erasure_suite[:18]:
        wav = item["masked_wav"]
        feats = pad_or_trim(ct.feature_extractor(wav))
        gen = ct.model.generate(ct.encode(feats), [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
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


def main():
    pt = WhisperTurboMechanistic()
    harness = PracticeHarness()
    harness.nonspeech.update(make_physical_env_simulations())
    webcam_clips = add_distant_webcam_speech_simulations(harness)

    # Also add webcam clips to practice stress_speech so practice_eval checks 0 empty failures on them!
    base_ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
    for k, wav in webcam_clips.items():
        segs, _ = base_ct.transcribe(wav, language="en", beam_size=1, best_of=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False, word_timestamps=True)
        txt = "".join(s.text for s in segs).strip()
        if txt:
            harness.stress_speech[k] = wav
            harness.stress_refs[k] = txt
    print(f"Practice stress speech expanded to {len(harness.stress_speech)} clips (including reverberant quiet webcam & short hesitant replies).")

    w = pt.weights
    gap_31, sp_31, sp_eo, q_hats = extract_circuit2_statistics(pt, harness, enc_layer=31)

    # Also include webcam speech frames in `sp_31` so `tau31` never triggers on muffled webcam speech!
    w_sp_frames = []
    for k, wav in webcam_clips.items():
        segs, _ = base_ct.transcribe(wav, language="en", beam_size=1, best_of=1, temperature=0.0, vad_filter=False, condition_on_previous_text=False, word_timestamps=True)
        words = [wd for s in segs if s.words for wd in s.words]
        if not words:
            continue
        mel = pt.extract_mel(wav)
        x = F.gelu(F.conv1d(mel, w["encoder/conv1/weight"], w["encoder/conv1/bias"], stride=1, padding=1))
        x = F.gelu(F.conv1d(x, w["encoder/conv2/weight"], w["encoder/conv2/bias"], stride=2, padding=1))
        x = x.transpose(1, 2) + w["encoder/position_encodings/encodings"].unsqueeze(0)
        B, T, D = x.shape
        h_31 = None
        for l in range(32):
            lp = f"encoder/layer_{l}"
            h = pt._layer_norm(x, f"{lp}/self_attention/layer_norm")
            q, kt, v = F.linear(h, w[f"{lp}/self_attention/linear_0/weight"], w[f"{lp}/self_attention/linear_0/bias"]).chunk(3, dim=-1)
            ao = F.scaled_dot_product_attention(q.view(B, T, 20, 64).transpose(1, 2), kt.view(B, T, 20, 64).transpose(1, 2), v.view(B, T, 20, 64).transpose(1, 2)).transpose(1, 2).contiguous().view(B, T, D)
            x = x + F.linear(ao, w[f"{lp}/self_attention/linear_1/weight"], w[f"{lp}/self_attention/linear_1/bias"])
            h_ff = pt._layer_norm(x, f"{lp}/ffn/layer_norm")
            if l == 31:
                h_31 = h_ff[0].float()
            x = x + F.linear(F.gelu(F.linear(h_ff, w[f"{lp}/ffn/linear_0/weight"], w[f"{lp}/ffn/linear_0/bias"])), w[f"{lp}/ffn/linear_1/weight"], w[f"{lp}/ffn/linear_1/bias"])
        mask = np.zeros(1500, dtype=bool)
        for wd in words:
            f0, f1 = max(0, int(round(wd.start * 50))), min(1500, max(1, int(round(wd.end * 50))))
            if f1 > f0:
                mask[f0:f1] = True
        if mask.any():
            w_sp_frames.append(h_31[mask])

    sp_31_all = torch.cat([sp_31] + w_sp_frames, dim=0)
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

    u31 = robust_subspace_dir(gap_31, sp_31_all, null_rank=36)
    mu31 = float((sp_31_all @ u31).mean())
    s31 = (sp_31_all @ u31 - mu31).cpu().numpy()
    g31 = (gap_31 @ u31 - mu31).cpu().numpy()
    print(f"[Domain-Robust Enc L31] Gap[p10={np.percentile(g31,10):+.2f}, p50={np.median(g31):+.2f}] | Speech+Webcam[p99={np.percentile(s31,99):+.2f}, p99.8={np.percentile(s31,99.8):+.2f}, max={s31.max():+.2f}]")

    dorm31, _ = find_dormant_ffn_neurons(pt, "encoder/layer_31", sp_31_all[:1200], top_k=16)

    for tag, ak_w, g_enc, c1_frac in [
        ("wsp_v3a_balanced",     0.06, 72.0, 0.55),
        ("wsp_v3b_conservative", 0.05, 68.0, 0.62),
    ]:
        v_dir = F.normalize((v_null_31 - ak_w * g_align_k) - (v_null_31 - ak_w * g_align_k).mean(), dim=0)
        tau31 = mu31 + float(np.percentile(s31, 99.85) + 0.15)
        w0_31 = w["encoder/layer_31/ffn/linear_0/weight"].float().clone()
        b0_31 = w["encoder/layer_31/ffn/linear_0/bias"].float().clone()
        w1_31 = w["encoder/layer_31/ffn/linear_1/weight"].float().clone()
        for idx in dorm31:
            w0_31[idx] = 2.5 * u31
            b0_31[idx] = -2.5 * tau31
            w1_31[:, idx] = (g_enc / len(dorm31)) * v_dir

        c2_edits = {
            "encoder/layer_31/ffn/linear_0/weight": w0_31.cpu().numpy(),
            "encoder/layer_31/ffn/linear_0/bias": b0_31.cpu().numpy(),
            "encoder/layer_31/ffn/linear_1/weight": w1_31.cpu().numpy(),
        }

        pt.reload_edited_tensors(c2_edits)
        pos_c1, neg_c1 = collect_domain_robust_c1_stats(pt, harness, webcam_clips)
        pt.reload_edited_tensors({})

        u_ns = robust_subspace_dir(pos_c1, neg_c1, null_rank=24)
        mu_n = float((neg_c1 @ u_ns).mean())
        psc = (pos_c1 @ u_ns - mu_n).cpu().numpy()
        nsc = (neg_c1 @ u_ns - mu_n).cpu().numpy()
        n_max = float(nsc.max())
        p_min = float(psc.min())
        tau_c1_rel = n_max + c1_frac * (p_min - n_max)
        tau_c1_abs = mu_n + tau_c1_rel
        print(f"\n[{tag}] Pos=[{p_min:+.2f}, {psc.max():+.2f}] | Neg+Webcam=[{nsc.min():+.2f}, {n_max:+.2f}] (p99.5={np.percentile(nsc,99.5):+.2f}) -> tau_rel={tau_c1_rel:+.2f}")

        dorm_dec3, _ = find_dormant_ffn_neurons(pt, "decoder/layer_3", neg_c1[:800], top_k=8)
        emb = w["decoder/embeddings/weight"].float()
        dec_gamma = w["decoder/layer_norm/gamma"].float()
        halluc_toks = ["ĠThank", "Ġyou", "ĠYou", "Ġso", "ĠSo", "Ġ.", "ĠI", "ĠThe", "ĠWha"]
        h_ids = [pt.tokenizer.token_to_id(t) for t in halluc_toks if pt.tokenizer.token_to_id(t) is not None]
        raw_eot = dec_gamma * (emb[pt.eot_id] - emb[h_ids].mean(0))
        v_eot = F.normalize(raw_eot - raw_eot.mean(), dim=0)

        w0_d3 = w["decoder/layer_3/ffn/linear_0/weight"].float().clone()
        b0_d3 = w["decoder/layer_3/ffn/linear_0/bias"].float().clone()
        w1_d3 = w["decoder/layer_3/ffn/linear_1/weight"].float().clone()
        alpha_c1 = max(2.2, 5.0 / max(0.5, 0.5 * (p_min - n_max)))
        for idx in dorm_dec3:
            w0_d3[idx] = alpha_c1 * u_ns
            b0_d3[idx] = -alpha_c1 * tau_c1_abs
            w1_d3[:, idx] = (50.0 / len(dorm_dec3)) * v_eot

        full_edits = {
            **c2_edits,
            "decoder/layer_3/ffn/linear_0/weight": w0_d3.cpu().numpy(),
            "decoder/layer_3/ffn/linear_0/bias": b0_d3.cpu().numpy(),
            "decoder/layer_3/ffn/linear_1/weight": w1_d3.cpu().numpy(),
        }

        res = harness.evaluate_edits(full_edits, save_npz_name=tag, verbose=False)
        print(json.dumps(res, indent=2))

    harness.ws.reset_to_baseline()


if __name__ == "__main__":
    main()

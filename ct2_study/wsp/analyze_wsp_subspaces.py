"""Closed-form Weight-Space Subspace & Dormant-Neuron Analysis on Disjoint Practice Probes.

Strictly forward-only (`torch.set_grad_enabled(False)`) + closed-form linear algebra (SVD / covariance whitening).
NO gradient descent, NO autograd, NO iterative loss fitting.
"""
from __future__ import annotations

import numpy as np
import scipy.signal as signal
import torch
import torch.nn.functional as F
from wsp import MODEL_DIR
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

from wsp.probe_gap_circuit import build_practice_erasure_suite
from wsp.probe_mechanisms import load_disjoint_speech_clips, make_synthetic_nonspeech_probes
from wsp.whisper_pt import WhisperTurboMechanistic

torch.set_grad_enabled(False)


def closed_form_fisher_dir(pos_X: torch.Tensor, neg_X: torch.Tensor, reg: float = 1e-1) -> torch.Tensor:
    """Closed-form whitened difference of means: (Cov_neg + Cov_pos + reg*I)^(-1) (mu_pos - mu_neg)."""
    pos_f = pos_X.float()
    neg_f = neg_X.float()
    mu_p = pos_f.mean(dim=0)
    mu_n = neg_f.mean(dim=0)
    dp = pos_f - mu_p
    dn = neg_f - mu_n
    cov_p = (dp.T @ dp) / max(1, len(pos_f) - 1)
    cov_n = (dn.T @ dn) / max(1, len(neg_f) - 1)
    cov = 0.5 * cov_p + 2.0 * cov_n + reg * torch.eye(pos_f.shape[1], device=pos_f.device)
    u = torch.linalg.solve(cov, mu_p - mu_n)
    return F.normalize(u, dim=0)


def find_dormant_ffn_neurons(pt: WhisperTurboMechanistic, layer_prefix: str, sample_inputs: torch.Tensor, top_k: int = 32):
    """Find the `top_k` most dormant neurons in `{layer_prefix}/ffn` by max impact on `sample_inputs`."""
    w0 = pt.weights[f"{layer_prefix}/ffn/linear_0/weight"].float()  # [5120, 1280]
    b0 = pt.weights[f"{layer_prefix}/ffn/linear_0/bias"].float()    # [5120]
    w1 = pt.weights[f"{layer_prefix}/ffn/linear_1/weight"].float()  # [1280, 5120]

    # sample_inputs is already post-FFN-LayerNorm [N, 1280]
    acts = F.gelu(F.linear(sample_inputs.float(), w0, b0))  # [N, 5120]
    col_norms = w1.norm(dim=0)  # [5120]
    max_impact = acts.abs().max(dim=0).values * col_norms  # [5120]
    vals, idxs = torch.topk(max_impact, k=top_k, largest=False)
    return idxs.cpu().tolist(), vals.cpu().tolist()


def main():
    pt = WhisperTurboMechanistic()
    ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")

    nonspeech = make_synthetic_nonspeech_probes()
    # Add extra hard synthetic non-speech probes (loud -4dB noise, 1.5s short noise, filtered wind/rain-like noise)
    rng = np.random.default_rng(7777)
    sr = 16000
    for db in (-4, -10, -50):
        w = rng.standard_normal(6 * sr).astype(np.float32)
        w = w / np.sqrt(np.mean(w**2)) * (10 ** (db / 20.0))
        nonspeech[f"extra_white_{abs(db)}db"] = np.clip(w, -1.0, 1.0)
    # Brown / rumble noise (1/f^2, like engine/wind/vacuum)
    for db in (-12, -24):
        w = np.cumsum(rng.standard_normal(10 * sr)).astype(np.float32)
        sos_hp = signal.butter(2, 30, btype="highpass", fs=sr, output="sos")
        w = signal.sosfilt(sos_hp, w).astype(np.float32)
        w = w / np.sqrt(np.mean(w**2)) * (10 ** (db / 20.0))
        nonspeech[f"extra_rumble_{abs(db)}db"] = np.clip(w, -1.0, 1.0)
    # Water-drop / impulse bursts with reverb decay
    drops = np.zeros(8 * sr, dtype=np.float32)
    for pos in rng.choice(8 * sr - 1600, size=35, replace=False):
        freq = rng.uniform(600, 2400)
        t_d = np.arange(800, dtype=np.float32) / sr
        burst = np.sin(2 * np.pi * freq * t_d) * np.exp(-t_d * 40.0) * rng.uniform(0.1, 0.6)
        drops[pos : pos + 800] += burst
    nonspeech["extra_drops_8s"] = np.clip(drops, -1.0, 1.0)

    speech = load_disjoint_speech_clips()
    suite = build_practice_erasure_suite(ct)

    # Collect post-LN inputs to `decoder/layer_3/ffn`!
    pos_ffn3_ln = []
    pos_names = []
    for k, wav in nonspeech.items():
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        # Check at [sot, en, transcribe, <|0.00|>] (pos=3) AND at other initial timestamps (<|0.50|>, <|2.00|>)
        for ts_off in (0, 25, 100):
            dec = pt.decode_step_detailed(enc, [pt.sot_id, pt.en_id, pt.transcribe_id, pt.ts_begin_id + ts_off])
            # Recompute input to decoder/layer_3/ffn/layer_norm:
            # resid_after_layer[3] = x_before_ffn3 + ffn_contribs[3]
            x_pre_ffn3 = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
            h_ln3 = pt._layer_norm(x_pre_ffn3, "decoder/layer_3/ffn/layer_norm")[0, 3].float().cpu()
            pos_ffn3_ln.append(h_ln3)
            pos_names.append(f"{k}@ts{ts_off}")

    neg_ffn3_ln = []
    neg_names = []
    # 1. Clean speech, quiet speech (-32dB scale = 0.05x), noisy speech (+8dB SNR), leading-silence speech (3s zeros + speech)
    augmented_speech = {}
    for k, wav in speech.items():
        augmented_speech[k] = wav
        augmented_speech[f"{k}_quiet"] = wav * 0.05
        noise = rng.standard_normal(len(wav)).astype(np.float32) * 0.03
        augmented_speech[f"{k}_noisy"] = np.clip(wav + noise, -1.0, 1.0)
        augmented_speech[f"{k}_leadsil3s"] = np.concatenate([np.zeros(3 * sr, dtype=np.float32), wav[: 9 * sr]])

    for k, wav in augmented_speech.items():
        feats = pad_or_trim(ct.feature_extractor(wav))
        enc_ct = ct.encode(feats)
        gen = ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        if len(seq_ids) < 2:
            continue
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        # All token steps BEFORE the final segment-closing timestamp (where speech is still ongoing!)
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        dec = pt.decode_step_detailed(enc, full_in)
        x_pre_ffn3 = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        h_ln3_all = pt._layer_norm(x_pre_ffn3, "decoder/layer_3/ffn/layer_norm")[0].float().cpu()
        # Exclude the very last position (which ACTUALLY predicts EOT after the final timestamp!)
        for s_idx in range(3, len(full_in) - 1):
            neg_ffn3_ln.append(h_ln3_all[s_idx])
            neg_names.append(f"{k}@step{s_idx}")

    # Also include ALL active decoding steps of the 36 mid-sentence erasure clips!
    for item in suite[:18]:
        wav = item["masked_wav"]
        feats = pad_or_trim(ct.feature_extractor(wav))
        enc_ct = ct.encode(feats)
        gen = ct.model.generate(enc_ct, [[pt.sot_id, pt.en_id, pt.transcribe_id]], beam_size=1, max_initial_timestamp_index=50, suppress_blank=True)[0]
        seq_ids = gen.sequences_ids[0]
        mel = pt.extract_mel(wav)
        enc, _ = pt.encode(mel)
        full_in = [pt.sot_id, pt.en_id, pt.transcribe_id] + seq_ids[:-1]
        dec = pt.decode_step_detailed(enc, full_in)
        x_pre_ffn3 = dec["resid_after_layer"][3] - dec["ffn_contribs"][3]
        h_ln3_all = pt._layer_norm(x_pre_ffn3, "decoder/layer_3/ffn/layer_norm")[0].float().cpu()
        for s_idx in range(3, len(full_in) - 1):
            neg_ffn3_ln.append(h_ln3_all[s_idx])
            neg_names.append(f"{item['id']}@step{s_idx}")

    pos_X = torch.stack(pos_ffn3_ln).cuda()
    neg_X = torch.stack(neg_ffn3_ln).cuda()
    u_ns = closed_form_fisher_dir(pos_X, neg_X, reg=0.5)

    p_scores = (pos_X @ u_ns).cpu().numpy()
    n_scores = (neg_X @ u_ns).cpu().numpy()
    print("=== CIRCUIT 1: DECODER L3 FFN_LN NON-SPEECH DETECTOR (CLOSED-FORM FISHER) ===")
    print(f"  Pos (Non-Speech, n={len(p_scores)}): min={p_scores.min():+.3f}, p05={np.percentile(p_scores,5):+.3f}, median={np.median(p_scores):+.3f}, max={p_scores.max():+.3f}")
    print(f"  Neg (All Speech/Gap steps, n={len(n_scores)}): min={n_scores.min():+.3f}, median={np.median(n_scores):+.3f}, p99={np.percentile(n_scores,99):+.3f}, max={n_scores.max():+.3f}")
    worst_pos = np.argsort(p_scores)[:5]
    worst_neg = np.argsort(n_scores)[-5:]
    print("  Lowest 5 Non-Speech:", [(pos_names[i], round(float(p_scores[i]), 3)) for i in worst_pos])
    print("  Highest 5 Speech   :", [(neg_names[i], round(float(n_scores[i]), 3)) for i in worst_neg])

    dormant_idxs, dormant_vals = find_dormant_ffn_neurons(pt, "decoder/layer_3", neg_X[:500], top_k=16)
    print(f"  Top-16 dormant neurons in decoder/layer_3/ffn: idxs={dormant_idxs[:8]}, max_speech_impacts={[round(v, 5) for v in dormant_vals[:8]]}")


if __name__ == "__main__":
    main()

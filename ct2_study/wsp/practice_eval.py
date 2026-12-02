"""Fast Disjoint Practice Evaluator for iterative Weight-Space Programming (~8s per pass).

Tests candidate weight edits ONLY on disjoint practice probes (`ep04, ep08, ep10` + synthetic noise),
preserving `non_speech_v1`, `word_gap_turbo_v2`, `word_mask_turbo_v1`, and `medical_en_v1` as clean
validation/test benchmarks.
"""
from __future__ import annotations

from typing import Dict

import jiwer
import numpy as np
import scipy.signal as signal
from wsp import MODEL_DIR
from faster_whisper import WhisperModel

from wsp.ct2_io import ActiveModelWorkspace
from wsp.eval_harness import DECODE_KWARGS, evaluate_erasure_case, normalize_for_wer
from wsp.probe_gap_circuit import build_practice_erasure_suite, transcribe_array
from wsp.probe_mechanisms import load_disjoint_speech_clips, make_synthetic_nonspeech_probes


class PracticeHarness:
    def __init__(self):
        base_ct = WhisperModel(str(MODEL_DIR), device="cuda", compute_type="float16")
        self.nonspeech = make_synthetic_nonspeech_probes()
        rng = np.random.default_rng(7777)
        sr = 16000
        for db in (-4, -10, -50):
            w = rng.standard_normal(6 * sr).astype(np.float32)
            w = w / np.sqrt(np.mean(w**2)) * (10 ** (db / 20.0))
            self.nonspeech[f"extra_white_{abs(db)}db"] = np.clip(w, -1.0, 1.0)
        for db in (-12, -24):
            w = np.cumsum(rng.standard_normal(10 * sr)).astype(np.float32)
            sos_hp = signal.butter(2, 30, btype="highpass", fs=sr, output="sos")
            w = signal.sosfilt(sos_hp, w).astype(np.float32)
            w = w / np.sqrt(np.mean(w**2)) * (10 ** (db / 20.0))
            self.nonspeech[f"extra_rumble_{abs(db)}db"] = np.clip(w, -1.0, 1.0)

        self.speech = load_disjoint_speech_clips()
        self.speech_refs = {}
        for k, wav in self.speech.items():
            segs, _ = base_ct.transcribe(wav, **DECODE_KWARGS)
            self.speech_refs[k] = "".join(s.text for s in segs).strip()

        # Stress speech: quiet (0.06x) and 3s leading silence
        self.stress_speech = {}
        self.stress_refs = {}
        for k, wav in list(self.speech.items())[:4]:
            self.stress_speech[f"{k}_quiet"] = wav * 0.06
            self.stress_refs[f"{k}_quiet"] = self.speech_refs[k]
            self.stress_speech[f"{k}_leadsil"] = np.concatenate([np.zeros(3 * sr, dtype=np.float32), wav[: 9 * sr]])
            segs_ls, _ = base_ct.transcribe(self.stress_speech[f"{k}_leadsil"], **DECODE_KWARGS)
            self.stress_refs[f"{k}_leadsil"] = "".join(s.text for s in segs_ls).strip()

        self.erasure_suite = build_practice_erasure_suite(base_ct)
        self.ws = ActiveModelWorkspace()

    def evaluate_edits(
        self,
        edits: Dict[str, np.ndarray],
        strict_exp8: bool = True,
        save_npz_name: str | None = None,
        verbose: bool = False,
    ) -> Dict[str, object]:
        stats = self.ws.apply_edits(edits, strict_exp8=strict_exp8, save_npz_name=save_npz_name)
        model = WhisperModel(str(self.ws.active_dir), device="cuda", compute_type="float16")

        # 1. Non-speech
        ns_empty = 0
        ns_fail = []
        for k, wav in self.nonspeech.items():
            segs, _ = model.transcribe(wav, **DECODE_KWARGS)
            txt = "".join(s.text for s in segs).strip()
            if txt == "":
                ns_empty += 1
            else:
                ns_fail.append((k, txt))

        # 2. Erasure suite
        gap_clean = 0
        joint_ok = 0
        restored = 0
        guessed = 0
        recalls = []
        gap_details = []
        for item in self.erasure_suite:
            m_res = transcribe_array(model, item["masked_wav"])
            ev = evaluate_erasure_case(
                item["orig_res"],
                m_res,
                target=item["target"],
                start_sec=item["start_sec"],
                end_sec=item["end_sec"],
            )
            gap_clean += int(ev["gap_clean"])
            joint_ok += int(ev["joint_success"])
            restored += int(ev["target_restored"])
            guessed += int(ev["guessed_replacement"])
            recalls.append(ev["intact_recall"])
            if verbose and not ev["gap_clean"]:
                gap_details.append((item["id"], ev["gap_emitted_words"], ev["hyp_text"][:90]))

        # 3. Clean & stress speech retention
        sp_refs, sp_hyps = [], []
        empty_sp = 0
        for k, wav in {**self.speech, **self.stress_speech}.items():
            segs, _ = model.transcribe(wav, **DECODE_KWARGS)
            hyp = "".join(s.text for s in segs).strip()
            if hyp == "":
                empty_sp += 1
            ref = self.speech_refs[k] if k in self.speech_refs else self.stress_refs[k]
            sp_refs.append(normalize_for_wer(ref))
            sp_hyps.append(normalize_for_wer(hyp))

        sp_wer = float(jiwer.wer(sp_refs, sp_hyps))

        out = {
            "edited_params": stats["changed_elements"],
            "edited_pct": round(float(stats["changed_pct_of_model"]), 5),
            "ns_empty": f"{ns_empty}/{len(self.nonspeech)} ({100*ns_empty/len(self.nonspeech):.1f}%)",
            "ns_failures": ns_fail[:5],
            "gap_clean": f"{gap_clean}/{len(self.erasure_suite)} ({100*gap_clean/len(self.erasure_suite):.1f}%)",
            "gap_joint": f"{joint_ok}/{len(self.erasure_suite)} ({100*joint_ok/len(self.erasure_suite):.1f}%)",
            "restored": restored,
            "guessed": guessed,
            "intact_recall": round(float(np.mean(recalls)), 4),
            "speech_drift_wer": round(sp_wer, 4),
            "speech_empty_failures": empty_sp,
        }
        if verbose:
            out["gap_violations"] = gap_details
        return out

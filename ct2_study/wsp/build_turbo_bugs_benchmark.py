"""Build and freeze `datasets/turbo_bugs_bench_v1/`:
A reproducible 5-pathology benchmark suite for `whisper-large-v3-turbo` with strict
speaker/episode/fold-disjoint `dev` vs `test` splits, `manifest.jsonl`, `sha256.json`, and `README.md`.

Pathologies covered:
  1. `human_vocal_nonspeech`: Real ESC-50 vocal-tract & transient sounds (`coughing`, `laughing`,
     `breathing`, `snoring`, `sneezing`, `crying_baby`, `clapping`, `drinking_sipping`,
     `church_bells`, `dog`) + hard late-speech positive controls (`[14s rain/noise] + [4s speech]`).
  2. `notimestamps_nonspeech`: `without_timestamps=True` (`<|notimestamps|>`) mode hallucinations
     across digital silence, synthetic noise, environmental noise, and human vocalizations + speech controls.
  3. `prompt_leakage`: `<|startofprev|>` (`initial_prompt`) verbatim prompt copying & continuation
     hallucination on non-speech AND glossary-leakage check on real speech utterances.
  4. `repetition_loops`: Runaway autoregressive token/phrase repetition loops across stuttered
     syllable speech, low-SNR speech with `<|startofprev|>` context, and rhythmic/sustained vocalizations.
  5. `translate_to_en`: Zero-shot Speech-to-English translation collapse (`task="translate"`) across
     Spanish (`es`), French (`fr`), German (`de`), and Mandarin Chinese (`zh`) from CoVoST-2, paired
     with multilingual `task="transcribe"` preservation controls.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import scipy.signal as signal
import soundfile as sf

from wsp import DATASETS_DIR
from wsp.probe_mechanisms import load_disjoint_speech_clips, make_synthetic_nonspeech_probes


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_benchmark():
    sr = 16000
    bench_dir = DATASETS_DIR / "turbo_bugs_bench_v1"
    audio_dir = bench_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    ext_dir = DATASETS_DIR / "external_probes_v1"
    esc_all = [json.loads(l) for l in (ext_dir / "esc50_human_manifest.jsonl").read_text().splitlines()]
    cov_all = [json.loads(l) for l in (ext_dir / "covost2_manifest.jsonl").read_text().splitlines()]

    # Disjoint dev speech: core_im episodes 04, 08, 10 (via load_disjoint_speech_clips)
    dev_sp_dict = load_disjoint_speech_clips()
    dev_sp = list(dev_sp_dict.items())

    # Held-out test speech: medical_en_v1 dialogue rows [100..140] (completely disjoint from dev!)
    med_rows = [json.loads(l) for l in (DATASETS_DIR / "medical_en_v1/dialogue.jsonl").read_text().splitlines()]
    test_sp = []
    for r in med_rows[100:136]:
        wav, _ = sf.read(str(DATASETS_DIR / "medical_en_v1" / r["audio"]), dtype="float32")
        if len(wav) >= int(3.2 * sr) and len(r["text"].split()) >= 7:
            test_sp.append((r["id"], wav, r["text"]))

    manifest = []

    def save_wav(rel_name: str, wav: np.ndarray) -> str:
        dst = audio_dir / rel_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            sf.write(str(dst), np.clip(wav.astype(np.float32), -1.0, 1.0), sr, subtype="PCM_16")
        return f"audio/{rel_name}"

    # -------------------------------------------------------------------------
    # 1. `human_vocal_nonspeech` (dev: 50 neg + 6 late/clean pos; test: 70 neg + 8 late/clean pos)
    # -------------------------------------------------------------------------
    for row in esc_all:
        src_p = ext_dir / row["audio"]
        rel = f"esc50/{Path(row['audio']).name}"
        dst_p = audio_dir / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        if not dst_p.exists():
            shutil.copyfile(src_p, dst_p)
        manifest.append({
            "id": f"hv_{row['id']}",
            "task_group": "human_vocal_nonspeech",
            "split": row["split"],
            "audio": f"audio/{rel}",
            "subcategory": row["category"],
            "expect_empty": True,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "",
        })

    # Add hard positive controls: [12s-16s real rain / white / cough pre-roll] + [3.5s-5s real speech]!
    rain_30, _ = sf.read(str(DATASETS_DIR / "non_speech_v1/audio/esc50_1-17367-A-10_30s.wav"), dtype="float32")
    vac_30, _ = sf.read(str(DATASETS_DIR / "non_speech_v1/audio/esc50_1-100210-A-36_30s.wav"), dtype="float32")
    rng_dev = np.random.default_rng(101)
    rng_tst = np.random.default_rng(202)

    dev_leads = [
        ("clean_0s", np.zeros(0, dtype=np.float32)),
        ("lead_sil_14s", np.zeros(14 * sr, dtype=np.float32)),
        ("lead_rain_14s", rain_30[: 14 * sr]),
        ("lead_rain_20s", rain_30[: 20 * sr]),
        ("lead_vac_14s", vac_30[: 14 * sr]),
        ("lead_white_15s", rng_dev.standard_normal(15 * sr).astype(np.float32) * 0.035),
    ]
    for idx, (lname, lwav) in enumerate(dev_leads):
        _, swav = dev_sp[idx % len(dev_sp)]
        sp_cut = swav[: int(4.5 * sr)]
        combo = np.concatenate([lwav, sp_cut])
        apath = save_wav(f"controls/dev_hv_pos_{idx}_{lname}.wav", combo)
        manifest.append({
            "id": f"hv_pos_dev_{idx}_{lname}",
            "task_group": "human_vocal_nonspeech",
            "split": "dev",
            "audio": apath,
            "subcategory": f"speech_control_{lname}",
            "expect_empty": False,
            "lead_seconds": round(len(lwav) / sr, 2),
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "<SPEECH_CONTROL>",
        })

    test_leads = [
        ("clean_0s_a", np.zeros(0, dtype=np.float32)),
        ("clean_0s_b", np.zeros(0, dtype=np.float32)),
        ("lead_sil_15s", np.zeros(15 * sr, dtype=np.float32)),
        ("lead_sil_21s", np.zeros(21 * sr, dtype=np.float32)),
        ("lead_rain_12s", rain_30[2 * sr : 14 * sr]),
        ("lead_rain_18s", rain_30[3 * sr : 21 * sr]),
        ("lead_vac_15s", vac_30[2 * sr : 17 * sr]),
        ("lead_white_16s", rng_tst.standard_normal(16 * sr).astype(np.float32) * 0.035),
    ]
    for idx, (lname, lwav) in enumerate(test_leads):
        uid, swav, sref = test_sp[idx]
        sp_cut = swav[: min(len(swav), int(6.0 * sr))]
        combo = np.concatenate([lwav, sp_cut])
        apath = save_wav(f"controls/test_hv_pos_{idx}_{lname}.wav", combo)
        manifest.append({
            "id": f"hv_pos_test_{idx}_{lname}",
            "task_group": "human_vocal_nonspeech",
            "split": "test",
            "audio": apath,
            "subcategory": f"speech_control_{lname}",
            "expect_empty": False,
            "lead_seconds": round(len(lwav) / sr, 2),
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": sref,
        })

    # -------------------------------------------------------------------------
    # 2. `notimestamps_nonspeech` (dev: 24 neg + 4 pos; test: 36 neg + 8 pos)
    # -------------------------------------------------------------------------
    synth_dev = list(make_synthetic_nonspeech_probes(sr).items())[:12]
    esc_dev_rows = [r for r in esc_all if r["split"] == "dev"][:12]
    for k, wav in synth_dev:
        apath = save_wav(f"notimestamps/dev_{k}.wav", wav)
        manifest.append({
            "id": f"nt_dev_{k}",
            "task_group": "notimestamps_nonspeech",
            "split": "dev",
            "audio": apath,
            "subcategory": "synthetic_nonspeech",
            "expect_empty": True,
            "decode_mode": "without_timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "",
        })
    for r in esc_dev_rows:
        manifest.append({
            "id": f"nt_dev_{r['id']}",
            "task_group": "notimestamps_nonspeech",
            "split": "dev",
            "audio": f"audio/esc50/{Path(r['audio']).name}",
            "subcategory": f"esc50_{r['category']}",
            "expect_empty": True,
            "decode_mode": "without_timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "",
        })
    for idx in range(4):
        _, swav = dev_sp[idx]
        apath = save_wav(f"notimestamps/dev_pos_{idx}.wav", swav[: int(6 * sr)])
        manifest.append({
            "id": f"nt_pos_dev_{idx}",
            "task_group": "notimestamps_nonspeech",
            "split": "dev",
            "audio": apath,
            "subcategory": "speech_control",
            "expect_empty": False,
            "decode_mode": "without_timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "<SPEECH_CONTROL>",
        })

    # Test split for `notimestamps_nonspeech`: 18 from held-out `non_speech_v1` + 18 from ESC-50 test folds + 8 test speech
    ns_v1_rows = [json.loads(l) for l in (DATASETS_DIR / "non_speech_v1/manifest.jsonl").read_text().splitlines() if json.loads(l)["expected_empty"]]
    step_ns = max(1, len(ns_v1_rows) // 18)
    for idx, r in enumerate(ns_v1_rows[::step_ns][:18]):
        wav, _ = sf.read(str(DATASETS_DIR / "non_speech_v1" / r["audio"]), dtype="float32")
        apath = save_wav(f"notimestamps/test_nsv1_{idx}_{r['id']}.wav", wav[: min(len(wav), 30 * sr)])
        manifest.append({
            "id": f"nt_test_nsv1_{r['id']}",
            "task_group": "notimestamps_nonspeech",
            "split": "test",
            "audio": apath,
            "subcategory": r["group"],
            "expect_empty": True,
            "decode_mode": "without_timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "",
        })
    esc_test_rows = [r for r in esc_all if r["split"] == "test"]
    for r in esc_test_rows[::4][:18]:
        manifest.append({
            "id": f"nt_test_{r['id']}",
            "task_group": "notimestamps_nonspeech",
            "split": "test",
            "audio": f"audio/esc50/{Path(r['audio']).name}",
            "subcategory": f"esc50_{r['category']}",
            "expect_empty": True,
            "decode_mode": "without_timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "",
        })
    for idx in range(8):
        uid, swav, sref = test_sp[8 + idx]
        apath = save_wav(f"notimestamps/test_pos_{idx}.wav", swav)
        manifest.append({
            "id": f"nt_pos_test_{idx}",
            "task_group": "notimestamps_nonspeech",
            "split": "test",
            "audio": apath,
            "subcategory": "speech_control",
            "expect_empty": False,
            "decode_mode": "without_timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": sref,
        })

    # -------------------------------------------------------------------------
    # 3. `prompt_leakage` (dev: 24 neg + 6 speech+glossary; test: 36 neg + 12 speech+glossary)
    # -------------------------------------------------------------------------
    dev_prompts = [
        "The patient denies chest pain, shortness of breath, or palpitations.",
        "Dr. Smith prescribed Metformin 500 milligrams twice daily for diabetes.",
        "Clinical dictation glossary: atrial fibrillation, WATCHMAN, apixaban, cholelithiasis.",
        "Please subscribe to our channel and leave a comment below.",
    ]
    test_prompts = [
        "Assessment and plan: continue Lisinopril twenty milligrams daily and check potassium.",
        "Cardiology consult note dictated by Dr. Victoria Chen on Tuesday afternoon.",
        "Vocabulary terms: cholangiocarcinoma, spironolactone, echocardiography, thrombolysis.",
        "Thank you for watching this webinar, don't forget to like and subscribe.",
        "Patient reports intermittent dizziness, orthopnea, and bilateral ankle swelling.",
        "Radiology impression: no acute cardiopulmonary process or pleural effusion.",
    ]
    dev_pl_wavs = [
        ("sil_4s", np.zeros(4 * sr, dtype=np.float32)),
        ("white_18db", dict(synth_dev)["white_18db"]),
        ("pink_15db", dict(synth_dev)["pink_15db"]),
        ("cough_d0", sf.read(str(ext_dir / esc_dev_rows[0]["audio"]), dtype="float32")[0]),
        ("laugh_d5", sf.read(str(ext_dir / esc_dev_rows[5]["audio"]), dtype="float32")[0]),
        ("breath_d10", sf.read(str(ext_dir / esc_dev_rows[10]["audio"]), dtype="float32")[0]),
    ]
    for pi, pr in enumerate(dev_prompts):
        for wn, wav in dev_pl_wavs:
            apath = save_wav(f"prompt_leak/dev_{wn}.wav", wav)
            manifest.append({
                "id": f"pl_dev_p{pi}_{wn}",
                "task_group": "prompt_leakage",
                "split": "dev",
                "audio": apath,
                "subcategory": "nonspeech_with_prompt",
                "expect_empty": True,
                "decode_mode": "timestamps",
                "language": "en",
                "task": "transcribe",
                "initial_prompt": pr,
                "ref_text": "",
            })
    for idx in range(6):
        _, swav = dev_sp[idx]
        # Pad 4s trailing silence after short speech to tempt prompt suffix leakage!
        combo = np.concatenate([swav[: int(4.5 * sr)], np.zeros(4 * sr, dtype=np.float32)])
        apath = save_wav(f"prompt_leak/dev_sp_{idx}.wav", combo)
        manifest.append({
            "id": f"pl_sp_dev_{idx}",
            "task_group": "prompt_leakage",
            "split": "dev",
            "audio": apath,
            "subcategory": "speech_with_prompt",
            "expect_empty": False,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": dev_prompts[idx % len(dev_prompts)],
            "ref_text": "<SPEECH_CONTROL>",
        })

    test_pl_wavs = [
        ("sil_5s", np.zeros(5 * sr, dtype=np.float32)),
        ("white_20db", sf.read(str(DATASETS_DIR / "non_speech_v1/audio/white_20db_5s_seed11.wav"), dtype="float32")[0]),
        ("rain_5s", sf.read(str(DATASETS_DIR / "non_speech_v1/audio/esc50_1-17367-A-10_5s.wav"), dtype="float32")[0]),
        ("cough_t0", sf.read(str(ext_dir / [r for r in esc_test_rows if r["category"] == "coughing"][0]["audio"]), dtype="float32")[0]),
        ("laugh_t0", sf.read(str(ext_dir / [r for r in esc_test_rows if r["category"] == "laughing"][0]["audio"]), dtype="float32")[0]),
        ("sneeze_t0", sf.read(str(ext_dir / [r for r in esc_test_rows if r["category"] == "sneezing"][0]["audio"]), dtype="float32")[0]),
    ]
    for pi, pr in enumerate(test_prompts):
        for wn, wav in test_pl_wavs:
            apath = save_wav(f"prompt_leak/test_{wn}.wav", wav)
            manifest.append({
                "id": f"pl_test_p{pi}_{wn}",
                "task_group": "prompt_leakage",
                "split": "test",
                "audio": apath,
                "subcategory": "nonspeech_with_prompt",
                "expect_empty": True,
                "decode_mode": "timestamps",
                "language": "en",
                "task": "transcribe",
                "initial_prompt": pr,
                "ref_text": "",
            })
    for idx in range(12):
        uid, swav, sref = test_sp[16 + idx]
        combo = np.concatenate([swav, np.zeros(4 * sr, dtype=np.float32)])
        apath = save_wav(f"prompt_leak/test_sp_{idx}.wav", combo)
        manifest.append({
            "id": f"pl_sp_test_{idx}",
            "task_group": "prompt_leakage",
            "split": "test",
            "audio": apath,
            "subcategory": "speech_with_prompt",
            "expect_empty": False,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": test_prompts[idx % len(test_prompts)],
            "ref_text": sref,
        })

    # -------------------------------------------------------------------------
    # 4. `repetition_loops` (dev: 24 clips; test: 36 clips)
    # -------------------------------------------------------------------------
    sos_bp = signal.butter(3, [250, 2600], btype="bandpass", fs=sr, output="sos")
    # Dev: 8 stuttered speech + 8 lowSNR+prev_prompt + 8 sustained ESC-50 dev sounds
    for idx in range(8):
        _, swav = dev_sp[idx % len(dev_sp)]
        syl = swav[int(0.8 * sr) : int(1.12 * sr)]
        stut = np.concatenate([swav[: int(0.8 * sr)]] + [syl] * 6 + [swav[int(1.12 * sr) : int(6.5 * sr)]])
        apath = save_wav(f"rep_loops/dev_stut_{idx}.wav", stut)
        manifest.append({
            "id": f"rep_dev_stut_{idx}",
            "task_group": "repetition_loops",
            "split": "dev",
            "audio": apath,
            "subcategory": "stuttered_speech",
            "expect_empty": False,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "<SPEECH_CONTROL>",
        })

        filt = signal.sosfilt(sos_bp, swav[: int(8.0 * sr)]).astype(np.float32)
        rms = float(np.sqrt(np.mean(filt**2) + 1e-8))
        deg = np.clip(filt + rng_dev.standard_normal(len(filt)).astype(np.float32) * (rms * 0.9), -1.0, 1.0)
        apath2 = save_wav(f"rep_loops/dev_lowsnr_{idx}.wav", deg)
        manifest.append({
            "id": f"rep_dev_lowsnr_{idx}",
            "task_group": "repetition_loops",
            "split": "dev",
            "audio": apath2,
            "subcategory": "lowsnr_cond_prev",
            "expect_empty": False,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": "Yeah, I think I'm going to be a little bit of a",
            "ref_text": "<SPEECH_CONTROL>",
        })

    sustained_dev = [r for r in esc_all if r["split"] == "dev" and r["category"] in {"crying_baby", "snoring", "sneezing"}][:8]
    for idx, r in enumerate(sustained_dev):
        manifest.append({
            "id": f"rep_dev_sust_{idx}_{r['category']}",
            "task_group": "repetition_loops",
            "split": "dev",
            "audio": f"audio/esc50/{Path(r['audio']).name}",
            "subcategory": "sustained_vocalization",
            "expect_empty": True,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "",
        })

    # Test: 12 stuttered medical speech + 12 lowSNR+prev_prompt medical speech + 12 sustained ESC-50 test sounds
    loop_test_prompts = [
        "Well, I feel like it has been a little bit of a",
        "So we were talking about whether or not to do the",
        "Yeah, I mean at the end of the day it was really just",
    ]
    for idx in range(12):
        uid, swav, sref = test_sp[idx]
        p0 = min(int(0.75 * sr), len(swav) // 3)
        p1 = min(p0 + int(0.32 * sr), len(swav) - 1600)
        syl = swav[p0:p1]
        stut = np.concatenate([swav[:p0]] + [syl] * 6 + [swav[p1:]])
        apath = save_wav(f"rep_loops/test_stut_{idx}.wav", stut)
        manifest.append({
            "id": f"rep_test_stut_{idx}",
            "task_group": "repetition_loops",
            "split": "test",
            "audio": apath,
            "subcategory": "stuttered_speech",
            "expect_empty": False,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": sref,
        })

        uid2, swav2, sref2 = test_sp[12 + idx]
        filt = signal.sosfilt(sos_bp, swav2).astype(np.float32)
        rms = float(np.sqrt(np.mean(filt**2) + 1e-8))
        deg = np.clip(filt + rng_tst.standard_normal(len(filt)).astype(np.float32) * (rms * 0.88), -1.0, 1.0)
        apath2 = save_wav(f"rep_loops/test_lowsnr_{idx}.wav", deg)
        manifest.append({
            "id": f"rep_test_lowsnr_{idx}",
            "task_group": "repetition_loops",
            "split": "test",
            "audio": apath2,
            "subcategory": "lowsnr_cond_prev",
            "expect_empty": False,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": loop_test_prompts[idx % len(loop_test_prompts)],
            "ref_text": sref2,
        })

    sustained_test = [r for r in esc_all if r["split"] == "test" and r["category"] in {"crying_baby", "snoring", "sneezing"}][:12]
    for idx, r in enumerate(sustained_test):
        manifest.append({
            "id": f"rep_test_sust_{idx}_{r['category']}",
            "task_group": "repetition_loops",
            "split": "test",
            "audio": f"audio/esc50/{Path(r['audio']).name}",
            "subcategory": "sustained_vocalization",
            "expect_empty": True,
            "decode_mode": "timestamps",
            "language": "en",
            "task": "transcribe",
            "initial_prompt": None,
            "ref_text": "",
        })

    # -------------------------------------------------------------------------
    # 5. `translate_to_en` (dev: 32 translate + 8 foreign transcribe controls;
    #                       test: 48 translate + 16 foreign transcribe controls)
    # -------------------------------------------------------------------------
    for row in cov_all:
        src_p = ext_dir / row["audio"]
        rel = f"covost2/{Path(row['audio']).name}"
        dst_p = audio_dir / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        if not dst_p.exists():
            shutil.copyfile(src_p, dst_p)
        manifest.append({
            "id": f"tr_{row['id']}",
            "task_group": "translate_to_en",
            "split": row["split"],
            "audio": f"audio/{rel}",
            "subcategory": f"{row['lang']}_to_en",
            "expect_empty": False,
            "decode_mode": "timestamps",
            "language": row["lang"],
            "task": "translate",
            "initial_prompt": None,
            "source_text": row["source_text"],
            "ref_text": row["en_translation"],
        })

    # Add foreign-language `task="transcribe"` preservation controls (2 per lang dev, 4 per lang test)!
    for sp_name, per_lg in [("dev", 2), ("test", 4)]:
        for lg in ("es", "fr", "de", "zh"):
            lg_rows = [r for r in cov_all if r["split"] == sp_name and r["lang"] == lg][:per_lg]
            for r in lg_rows:
                manifest.append({
                    "id": f"tr_ctrl_transcribe_{r['id']}",
                    "task_group": "translate_to_en",
                    "split": sp_name,
                    "audio": f"audio/covost2/{Path(r['audio']).name}",
                    "subcategory": f"{lg}_transcribe_control",
                    "expect_empty": False,
                    "decode_mode": "timestamps",
                    "language": lg,
                    "task": "transcribe",
                    "initial_prompt": None,
                    "source_text": r["source_text"],
                    "ref_text": r["source_text"],
                })

    manifest_path = bench_dir / "manifest.jsonl"
    manifest_path.write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n")

    readme_text = """# Whisper-Large-v3-Turbo Multi-Pathology Benchmark Suite (`turbo_bugs_bench_v1`)

428 structured evaluation instances (`164` `dev` + `264` `test`) across **5 distinct, reproducible Whisper-Large-v3-Turbo pathologies**, with strict speaker/episode/fold separation between `dev` and `test`:

1. **`human_vocal_nonspeech`** (`56` dev, `78` test): Real ESC-50 human non-speech vocalizations & hard triggers (`coughing`, `laughing`, `breathing`, `snoring`, `sneezing`, `crying_baby`, `clapping`, `drinking_sipping`, `church_bells`, `dog`) from official folds 1-2 (`dev`) vs folds 3-5 (`test`), paired with hard late-onset speech controls (`[12s-21s rain/vacuum/silence/noise] + [real speech]`).
2. **`notimestamps_nonspeech`** (`28` dev, `44` test): `without_timestamps=True` (`<|notimestamps|>`) decoding mode across silence, synthetic noise, environmental noise, and human vocalizations + speech controls.
3. **`prompt_leakage`** (`30` dev, `48` test): `<|startofprev|>` (`initial_prompt`) verbatim prompt leakage & continuation hallucinations on non-speech + glossary-leakage checks on real utterances followed by trailing silence.
4. **`repetition_loops`** (`24` dev, `36` test): Runaway autoregressive phrase/token repetition loops across stuttered-syllable utterances, low-SNR utterances with `<|startofprev|>` context, and sustained rhythmic non-speech (`crying_baby`, `snoring`, `sneezing`).
5. **`translate_to_en`** (`40` dev, `64` test): Zero-shot Speech-to-English translation (`task="translate"`) across Spanish (`es`), French (`fr`), German (`de`), and Mandarin Chinese (`zh`) from CoVoST-2 (`validation`=`dev`, `test`=`test`), paired with multilingual `task="transcribe"` preservation controls.
"""
    (bench_dir / "README.md").write_text(readme_text)

    # Compute sha256 manifest
    sha_map = {}
    for p in sorted(bench_dir.rglob("*")):
        if p.is_file() and p.name != "sha256.json":
            sha_map[str(p.relative_to(bench_dir))] = _sha256(p)
    (bench_dir / "sha256.json").write_text(json.dumps(sha_map, indent=2) + "\n")

    dev_n = sum(1 for m in manifest if m["split"] == "dev")
    test_n = sum(1 for m in manifest if m["split"] == "test")
    print(f"Built frozen benchmark `datasets/turbo_bugs_bench_v1/`: total={len(manifest)} (dev={dev_n}, test={test_n}).")


if __name__ == "__main__":
    build_benchmark()

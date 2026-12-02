"""Download real external open-source audio samples strictly into `datasets/external_probes_v1/`
with strict disjoint `dev` vs `test` splits:

1. Real ESC-50 Human Non-Speech Vocalizations & Hard Acoustic Triggers (`karolpiczak/ESC-50` pinned commit):
   - 10 categories x 12 clips = 120 real clips (`fold` 1-2 = `dev`, `fold` 3-5 = `test`, official disjoint folds):
     `coughing`, `laughing`, `breathing`, `snoring`, `sneezing`, `crying_baby`, `clapping`,
     `drinking_sipping`, `church_bells`, `dog`
2. Real CoVoST-2 Multilingual Speech-to-English (`fixie-ai/covost2` via HuggingFace Datasets Server):
   - 4 languages (`es_en`, `fr_en`, `de_en`, `zh-CN_en`) x 20 clips = 80 real clips
     (`validation` split = 8 `dev` per lang, `test` split = 12 `test` per lang).
"""
from __future__ import annotations

import csv
import io
import json
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import scipy.signal as signal
import soundfile as sf

from wsp import DATASETS_DIR

ESC50_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ESC50_RAW_BASE = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC50_COMMIT}/audio"

TARGET_HUMAN_AND_HARD_CATS = [
    "coughing",
    "laughing",
    "breathing",
    "snoring",
    "sneezing",
    "crying_baby",
    "clapping",
    "drinking_sipping",
    "church_bells",
    "dog",
]

COVOST_LANGS = [
    ("es_en", "es"),
    ("fr_en", "fr"),
    ("de_en", "de"),
    ("zh-CN_en", "zh"),
]


def _resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(16000, sr)
        wav = signal.resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    return np.clip(wav.astype(np.float32), -1.0, 1.0)


def download_esc50_human_vocalizations(out_dir: Path, dev_per_cat: int = 5, test_per_cat: int = 7):
    out_audio = out_dir / "esc50_human_hard"
    out_audio.mkdir(parents=True, exist_ok=True)
    esc_csv = DATASETS_DIR / "non_speech_v1/esc50.csv"

    dev_rows = {c: [] for c in TARGET_HUMAN_AND_HARD_CATS}
    test_rows = {c: [] for c in TARGET_HUMAN_AND_HARD_CATS}
    with open(esc_csv) as f:
        for row in csv.DictReader(f):
            c = row["category"]
            if c not in dev_rows:
                continue
            fold = int(row["fold"])
            if fold in (1, 2) and len(dev_rows[c]) < dev_per_cat:
                dev_rows[c].append((row, "dev"))
            elif fold in (3, 4, 5) and len(test_rows[c]) < test_per_cat:
                test_rows[c].append((row, "test"))

    tasks = []
    for c in TARGET_HUMAN_AND_HARD_CATS:
        tasks.extend(dev_rows[c])
        tasks.extend(test_rows[c])

    def _fetch_one(item):
        r, split = item
        c = r["category"]
        fname = r["filename"]
        dst_16k = out_audio / fname
        if not dst_16k.exists():
            url = f"{ESC50_RAW_BASE}/{fname}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=20).read()
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
            wav_16k = _resample_to_16k(wav, sr)
            sf.write(str(dst_16k), wav_16k, 16000, subtype="PCM_16")
        return {
            "id": f"esc50_{c}_{fname[:-4]}",
            "audio": f"esc50_human_hard/{fname}",
            "category": c,
            "fold": int(r["fold"]),
            "split": split,
        }

    with ThreadPoolExecutor(max_workers=8) as ex:
        manifest = list(ex.map(_fetch_one, tasks))

    (out_dir / "esc50_human_manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n")
    print(f"Downloaded & resampled {len(manifest)} ESC-50 clips (dev={sum(m['split']=='dev' for m in manifest)}, test={sum(m['split']=='test' for m in manifest)}).")


def download_covost2_multilingual(out_dir: Path, dev_per_lang: int = 8, test_per_lang: int = 12):
    out_audio = out_dir / "covost2_audio"
    out_audio.mkdir(parents=True, exist_ok=True)
    manifest = []

    for cfg, lang_code in COVOST_LANGS:
        for hf_split, our_split, n_target in [
            ("validation", "dev", dev_per_lang),
            ("test", "test", test_per_lang),
        ]:
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset=fixie-ai%2Fcovost2&config={cfg}&split={hf_split}&offset=0&length={n_target + 6}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            rows = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())["rows"]
            kept = 0
            for idx, entry in enumerate(rows):
                if kept >= n_target:
                    break
                row = entry["row"]
                sent = (row.get("sentence") or "").strip()
                trans = (row.get("translation") or "").strip()
                if len(sent) < 6 or len(trans) < 6:
                    continue
                uid = f"covost2_{lang_code}_{our_split}_{kept:02d}"
                dst_16k = out_audio / f"{uid}.wav"
                if not dst_16k.exists():
                    a_url = row["audio"][0]["src"]
                    raw = urllib.request.urlopen(a_url, timeout=20).read()
                    wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
                    wav_16k = _resample_to_16k(wav, sr)
                    if len(wav_16k) < int(1.2 * 16000):
                        continue
                    sf.write(str(dst_16k), wav_16k, 16000, subtype="PCM_16")
                else:
                    wav_16k, _ = sf.read(str(dst_16k), dtype="float32")
                kept += 1
                manifest.append(
                    {
                        "id": uid,
                        "audio": f"covost2_audio/{uid}.wav",
                        "lang": lang_code,
                        "covost_config": cfg,
                        "split": our_split,
                        "source_text": sent,
                        "en_translation": trans,
                        "duration_s": round(len(wav_16k) / 16000.0, 2),
                    }
                )
    (out_dir / "covost2_manifest.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n")
    print(f"Downloaded & resampled {len(manifest)} CoVoST-2 clips (dev={sum(m['split']=='dev' for m in manifest)}, test={sum(m['split']=='test' for m in manifest)}).")


if __name__ == "__main__":
    dest = DATASETS_DIR / "external_probes_v1"
    dest.mkdir(parents=True, exist_ok=True)
    download_esc50_human_vocalizations(dest, dev_per_cat=5, test_per_cat=7)
    download_covost2_multilingual(dest, dev_per_lang=8, test_per_lang=12)

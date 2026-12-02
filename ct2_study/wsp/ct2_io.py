"""Zero-copy CTranslate2 model.bin reader, validator, and surgical in-place patcher.

Adheres strictly to RikiyaT's Weight-Space Programming paradigm:
1. No gradients, no backprop, no optimizers.
2. Stores edits only as compact diffs/factors in `edits/*.npz` (no model duplication).
3. Maintains at most ONE reusable `work/active_model/model.bin` patched in-place via mmap (<50ms),
   keeping original `whisper-turbo/model.bin` 100% read-only and bit-exact.
"""
from __future__ import annotations

import json
import mmap
import os
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from wsp import EDITS_DIR, MODEL_DIR, WORK_DIR

DTYPE_MAP = {
    0: np.dtype("<f4"),  # float32
    1: np.dtype("<i1"),  # int8
    2: np.dtype("<i2"),  # int16
    3: np.dtype("<i4"),  # int32
    4: np.dtype("<f2"),  # float16
    5: np.dtype("V2"),   # bfloat16 (not used in float16 Whisper)
}


@dataclass(frozen=True)
class TensorEntry:
    index: int
    name: str
    shape: Tuple[int, ...]
    dtype_id: int
    num_bytes: int
    data_offset: int

    @property
    def dtype(self) -> np.dtype:
        return DTYPE_MAP[self.dtype_id]

    @property
    def numel(self) -> int:
        p = 1
        for d in self.shape:
            p *= d
        return p


class CT2WhisperReader:
    """Memory-mapped read-only interface to `whisper-turbo/model.bin`."""

    def __init__(self, model_bin_path: Path = MODEL_DIR / "model.bin"):
        self.path = Path(model_bin_path)
        self._file = open(self.path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.entries: Dict[str, TensorEntry] = {}
        self.ordered_entries: List[TensorEntry] = []
        self.aliases: List[Tuple[str, str]] = []
        self._parse_header()

    def _parse_header(self) -> None:
        mm = self._mm
        pos = 0
        self.binary_version = struct.unpack_from("<I", mm, pos)[0]
        pos += 4
        spec_len = struct.unpack_from("<H", mm, pos)[0]
        pos += 2
        self.spec_name = mm[pos : pos + spec_len - 1].decode("utf-8")
        pos += spec_len
        self.spec_revision = struct.unpack_from("<I", mm, pos)[0]
        pos += 4
        num_vars = struct.unpack_from("<I", mm, pos)[0]
        pos += 4

        for i in range(num_vars):
            name_len = struct.unpack_from("<H", mm, pos)[0]
            pos += 2
            name = mm[pos : pos + name_len - 1].decode("utf-8")
            pos += name_len
            rank = struct.unpack_from("<B", mm, pos)[0]
            pos += 1
            dims = tuple(struct.unpack_from("<I", mm, pos + 4 * d)[0] for d in range(rank))
            pos += 4 * rank
            dtype_id = struct.unpack_from("<B", mm, pos)[0]
            pos += 1
            num_bytes = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            entry = TensorEntry(
                index=i,
                name=name,
                shape=dims,
                dtype_id=dtype_id,
                num_bytes=num_bytes,
                data_offset=pos,
            )
            self.entries[name] = entry
            self.ordered_entries.append(entry)
            pos += num_bytes

        if pos < len(mm):
            num_aliases = struct.unpack_from("<I", mm, pos)[0]
            pos += 4
            for _ in range(num_aliases):
                l1 = struct.unpack_from("<H", mm, pos)[0]
                pos += 2
                s1 = mm[pos : pos + l1 - 1].decode("utf-8")
                pos += l1
                l2 = struct.unpack_from("<H", mm, pos)[0]
                pos += 2
                s2 = mm[pos : pos + l2 - 1].decode("utf-8")
                pos += l2
                self.aliases.append((s1, s2))
        assert pos == len(mm), f"Incomplete parse: {pos} != {len(mm)}"

    def get_numpy(self, name: str, copy: bool = False) -> np.ndarray:
        entry = self.entries[name]
        arr = np.frombuffer(
            self._mm,
            dtype=entry.dtype,
            count=entry.numel,
            offset=entry.data_offset,
        ).reshape(entry.shape)
        return arr.copy() if copy else arr

    def total_float_params(self) -> int:
        return sum(e.numel for e in self.ordered_entries if e.dtype_id in (0, 4))

    def close(self) -> None:
        self._mm.close()
        self._file.close()


FORBIDDEN_STRICT_PREFIXES = (
    "decoder/embeddings/",
    "decoder/layer_norm/",
    "encoder/layer_norm/",
)


def validate_wsp_edits(
    reader: CT2WhisperReader,
    new_tensors: Dict[str, np.ndarray],
    strict_exp8: bool = True,
) -> Dict[str, object]:
    """Validate weight edits against RikiyaT's Weight-Space Programming (`exp8_math`) rules."""
    total_params = reader.total_float_params()
    changed_elements = 0
    tensor_stats = {}

    for name, new_w in new_tensors.items():
        if name not in reader.entries:
            raise KeyError(f"Unknown tensor in WhisperSpec: {name}")
        entry = reader.entries[name]
        if tuple(new_w.shape) != entry.shape:
            raise ValueError(f"Shape mismatch for {name}: got {new_w.shape}, expected {entry.shape}")
        if entry.dtype_id not in (0, 4):
            raise ValueError(f"Cannot edit non-float config variable: {name}")

        if strict_exp8:
            for pref in FORBIDDEN_STRICT_PREFIXES:
                if name.startswith(pref):
                    raise ValueError(
                        f"Strict exp8_math rule forbids editing embedding or final layer_norm: {name}"
                    )

        orig_f32 = reader.get_numpy(name, copy=False).astype(np.float32)
        new_f16 = new_w.astype(entry.dtype)
        new_f32 = new_f16.astype(np.float32)
        diff = new_f32 - orig_f32

        if not np.all(np.isfinite(new_f32)):
            raise ValueError(f"Non-finite values in edited tensor {name}")

        nonzero_mask = np.abs(diff) > 0
        n_changed = int(np.sum(nonzero_mask))

        # Check whole-tensor scalar multiplication rule from exp8_math: W' = c * W
        if strict_exp8 and n_changed > 0 and orig_f32.ndim >= 1 and orig_f32.size > 1:
            denom = float(np.sum(orig_f32 * orig_f32))
            if denom > 1e-12:
                c_est = float(np.sum(orig_f32 * new_f32) / denom)
                rel_res = float(np.linalg.norm(new_f32 - c_est * orig_f32) / np.linalg.norm(orig_f32))
                if rel_res < 1e-3 and abs(c_est - 1.0) > 1e-4:
                    raise ValueError(
                        f"Strict exp8_math rule forbids whole-tensor scalar scaling on {name} (c={c_est:.4f})"
                    )

        changed_elements += n_changed
        orig_norm = float(np.linalg.norm(orig_f32))
        diff_norm = float(np.linalg.norm(diff))
        tensor_stats[name] = {
            "shape": list(entry.shape),
            "changed_elements": n_changed,
            "total_elements": entry.numel,
            "changed_pct": 100.0 * n_changed / max(1, entry.numel),
            "rel_fro_norm": diff_norm / max(1e-12, orig_norm),
            "max_abs_diff": float(np.max(np.abs(diff))) if n_changed > 0 else 0.0,
        }

    return {
        "num_edited_tensors": len(new_tensors),
        "changed_elements": changed_elements,
        "total_model_params": total_params,
        "changed_pct_of_model": 100.0 * changed_elements / total_params,
        "strict_exp8": strict_exp8,
        "tensors": tensor_stats,
    }


class ActiveModelWorkspace:
    """Manages a SINGLE reusable CTranslate2 directory in `work/active_model` with <50ms mmap patching."""

    STATIC_FILES = [
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
    ]

    def __init__(
        self,
        base_model_dir: Path = MODEL_DIR,
        active_dir: Path = WORK_DIR / "active_model",
    ):
        self.base_dir = Path(base_model_dir)
        self.active_dir = Path(active_dir)
        self.active_bin = self.active_dir / "model.bin"
        self.dirty_log = self.active_dir / "_dirty_tensors.json"
        self.reader = CT2WhisperReader(self.base_dir / "model.bin")
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        source = self.base_dir / "model.bin"
        if self.active_dir.resolve() == self.base_dir.resolve() or (
            self.active_bin.exists() and self.active_bin.samefile(source)
        ):
            raise ValueError("The research work directory must be separate from the original model.")
        self.active_dir.mkdir(parents=True, exist_ok=True)
        for fname in self.STATIC_FILES:
            src = self.base_dir / fname
            dst = self.active_dir / fname
            if not dst.exists():
                os.symlink(src, dst)
        if not self.active_bin.exists() or self.active_bin.stat().st_size != (self.base_dir / "model.bin").stat().st_size:
            shutil.copyfile(self.base_dir / "model.bin", self.active_bin)
            if self.dirty_log.exists():
                self.dirty_log.unlink()

    def reset_to_baseline(self) -> None:
        """Restore only previously modified byte slices from read-only baseline model.bin."""
        if not self.dirty_log.exists():
            return
        dirty_names = json.loads(self.dirty_log.read_text())
        if not dirty_names:
            self.dirty_log.unlink()
            return
        with open(self.active_bin, "r+b") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE)
            for name in dirty_names:
                entry = self.reader.entries[name]
                orig_bytes = self.reader._mm[entry.data_offset : entry.data_offset + entry.num_bytes]
                mm[entry.data_offset : entry.data_offset + entry.num_bytes] = orig_bytes
            mm.flush()
            mm.close()
        self.dirty_log.unlink()

    def apply_edits(
        self,
        new_tensors: Dict[str, np.ndarray],
        strict_exp8: bool = True,
        save_npz_name: Optional[str] = None,
    ) -> Dict[str, object]:
        """Validate, revert prior edits, and patch `work/active_model/model.bin` in-place."""
        stats = validate_wsp_edits(self.reader, new_tensors, strict_exp8=strict_exp8)
        self.reset_to_baseline()

        if new_tensors:
            pending = self.dirty_log.with_suffix(".tmp")
            pending.write_text(json.dumps(sorted(new_tensors), indent=2))
            pending.replace(self.dirty_log)
            with open(self.active_bin, "r+b") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE)
                for name, arr in new_tensors.items():
                    entry = self.reader.entries[name]
                    cast_arr = np.ascontiguousarray(arr.astype(entry.dtype))
                    raw = cast_arr.tobytes()
                    assert len(raw) == entry.num_bytes
                    mm[entry.data_offset : entry.data_offset + entry.num_bytes] = raw
                mm.flush()
                mm.close()

        if save_npz_name is not None:
            EDITS_DIR.mkdir(parents=True, exist_ok=True)
            npz_path = EDITS_DIR / f"{save_npz_name}.npz"
            # Save sparse/delta representation in float16 to keep disk footprint tiny
            deltas = {}
            for name, arr in new_tensors.items():
                entry = self.reader.entries[name]
                orig = self.reader.get_numpy(name, copy=False)
                delta = arr.astype(np.float32) - orig.astype(np.float32)
                deltas[name] = delta.astype(np.float16)
            np.savez_compressed(npz_path, **deltas)
            meta_path = EDITS_DIR / f"{save_npz_name}.json"
            meta_path.write_text(json.dumps(stats, indent=2))
            stats["saved_npz"] = str(npz_path)
            stats["saved_bytes"] = npz_path.stat().st_size

        return stats

"""Reconstruct a CTranslate2 research checkpoint from its verified base and delta."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from wsp.ct2_io import CT2WhisperReader, validate_wsp_edits

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reconstruct(source, output, name, manifest):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    patch = HERE / "edits" / f"{name}.npz"
    expected = manifest["patches"][name]
    if digest(patch) != expected["delta_sha256"]:
        raise ValueError("The saved delta differs from its manifest.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        for filename, entry in manifest["files"].items():
            path = stage / filename
            shutil.copyfile(source / filename, path)
            if digest(path) != entry["sha256"]:
                raise ValueError(f"Incorrect source file: {filename}")
        binary = stage / "model.bin"
        with closing(CT2WhisperReader(binary)) as reader, np.load(patch, allow_pickle=False) as delta:
            edits = {}
            for key in delta.files:
                tensor = reader.entries[key]
                change = delta[key]
                if change.shape != tensor.shape or change.dtype != np.float16:
                    raise ValueError(f"Unexpected delta layout for {key}")
                base = reader.get_numpy(key).astype(np.float32)
                edits[key] = (base + change.astype(np.float32)).astype(tensor.dtype)
            stats = validate_wsp_edits(reader, edits, strict_exp8=True)
            offsets = {key: reader.entries[key].data_offset for key in edits}
        with binary.open("r+b") as stream:
            for key, tensor in edits.items():
                stream.seek(offsets[key])
                stream.write(tensor.tobytes(order="C"))
        if digest(binary) != expected["model_sha256"]:
            raise ValueError("Reconstructed model differs from the published SHA-256.")
        stage.rename(output)
    return stats["changed_elements"]


if __name__ == "__main__":
    manifest = json.loads((HERE / "manifest.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original FP16 CTranslate2 model directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the reconstructed model")
    parser.add_argument("--patch", choices=manifest["patches"], default="wsp_unified_all")
    args = parser.parse_args()
    count = reconstruct(args.source, args.output, args.patch, manifest)
    print(f"Verified {count:,} changed values in {args.output}.")

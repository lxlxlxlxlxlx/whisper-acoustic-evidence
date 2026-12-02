"""Verify the V2 matrix edit and optionally rebuild its Hugging Face checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import load_file

PATCH = Path(__file__).resolve().parent / "patch"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_matrix(source, manifest):
    source_file = source / "model.safetensors"
    mask_file = PATCH / "v2-xor.safetensors"
    if file_hash(source_file) != manifest["source_sha256"]:
        raise ValueError("Source checksum differs from the recorded Turbo revision.")
    if file_hash(mask_file) != manifest["mask_sha256"]:
        raise ValueError("V2 patch checksum differs from the manifest.")
    with safe_open(str(source_file), framework="pt", device="cpu") as weights:
        edited = weights.get_tensor(manifest["tensor"]).clone()
    mask = load_file(str(mask_file))
    bits = edited.view(torch.int16)
    bits[mask["rows"]] ^= mask["row_xor"]
    bits.flatten()[mask["extra_indices"]] ^= mask["extra_xor"]
    if (
        hashlib.sha256(edited.contiguous().numpy().tobytes()).hexdigest()
        != manifest["edited_matrix_sha256"]
    ):
        raise ValueError(
            "Reconstructed matrix checksum differs from the frozen candidate."
        )
    return edited


def export_checkpoint(source, output, manifest, edited):
    from transformers import WhisperForConditionalGeneration

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "model"
        model = WhisperForConditionalGeneration.from_pretrained(
            str(source), local_files_only=True, dtype=torch.float16
        ).eval()
        with torch.no_grad():
            dict(model.named_parameters())[manifest["tensor"]].copy_(edited)
        model.save_pretrained(staging, safe_serialization=True)
        for config in source.iterdir():
            if (
                config.suffix in {".json", ".txt"}
                and not (staging / config.name).exists()
            ):
                shutil.copyfile(config, staging / config.name)
        if file_hash(staging / "model.safetensors") != manifest["hf_sha256"]:
            raise ValueError(
                "Full checkpoint checksum mismatch. Check the recorded package versions."
            )
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Local directory of the original HF snapshot",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional new directory for the reconstructed HF checkpoint",
    )
    args = parser.parse_args()
    manifest = json.loads((PATCH / "manifest.json").read_text())
    edited = verified_matrix(args.source, manifest)
    print(
        f"Verified {manifest['actual_changed']:,} changed values in {manifest['tensor']}."
    )
    if args.output is not None:
        export_checkpoint(args.source, args.output, manifest, edited)
        print(f"Verified complete checkpoint at {args.output}.")


if __name__ == "__main__":
    main()

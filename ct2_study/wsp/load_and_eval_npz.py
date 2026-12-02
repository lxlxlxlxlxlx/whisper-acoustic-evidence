"""Apply a saved `.npz` Weight-Space Programming delta to `work/active_model` and run `eval_harness`."""
from __future__ import annotations

import argparse
import json
import numpy as np

from wsp import EDITS_DIR
from wsp.ct2_io import ActiveModelWorkspace
from wsp.eval_harness import run_full_suite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("edit_name", help="Name of edit in `edits/<name>.npz`")
    parser.add_argument("--max-dialogue", type=int, default=60)
    parser.add_argument("--max-dictation", type=int, default=5)
    parser.add_argument("--keep-applied", action="store_true")
    args = parser.parse_args()

    ws = ActiveModelWorkspace()
    npz_path = EDITS_DIR / f"{args.edit_name}.npz"
    data = np.load(npz_path)
    new_tensors = {}
    for k in data.files:
        orig = ws.reader.get_numpy(k, copy=False).astype(np.float32)
        new_tensors[k] = (orig + data[k].astype(np.float32)).astype(orig.dtype)

    stats = ws.apply_edits(new_tensors, strict_exp8=True)
    print(f"Applied {args.edit_name}: {stats['changed_elements']} params ({stats['changed_pct_of_model']:.5f}%)")
    summary = run_full_suite(
        model_path=str(ws.active_dir),
        tag=args.edit_name,
        max_dialogue=args.max_dialogue,
        max_dictation=args.max_dictation,
    )
    print(json.dumps(summary, indent=2))
    if not args.keep_applied:
        ws.reset_to_baseline()


if __name__ == "__main__":
    main()

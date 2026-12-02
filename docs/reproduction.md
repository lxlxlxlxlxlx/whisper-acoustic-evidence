# Reproducing the two interventions

Both entry points expect the original, single-file Hugging Face snapshot of `openai/whisper-large-v3-turbo`, revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`. Use a snapshot containing the configuration and tokenizer alongside `model.safetensors`. The programs read local files. Setup and commands are in the [quick start](../README.md#quick-start).

## Weight edit

V2 changes the value projection for head 5 in decoder layer 3 (zero-based). The two editing directions encourage termination on non-speech and protect against shifting timestamp boundaries. The 64 selected rows span indices 320–383. A total of 81,618 numerical values change among 808,878,080 model parameters. One additional bit difference changes the sign of a stored floating-point zero.

The release stores an XOR mask over the selected FP16 rows plus the extra bit difference. Combining the mask with the verified source reproduces the frozen weights exactly. The manifest includes the edited-matrix and full reconstructed Hugging Face hashes. The CT2 hash records the historical conversion used in the weight-edit evaluation. The export command produces Hugging Face format. [Manifest](../patch/manifest.json) · [Reconstruction code](../verify_patch.py)

## Local decoding

Use the original model for this experiment. The safetensors readout bundle contains the trained character projection and the final-layer speech probe's normalization statistics, weight and bias. The entry point checks hashes for the original model and the readout bundle. The public files contain only the tensors required at inference. [Readout configuration](../acoustic_evidence/readouts.json)

The comparison mode runs a matched decoder on the same encoder states. It shares the English token restrictions and permits initial EOT. The candidate adds acoustic scoring and the dual-signal rejection rule. The output includes per-window token IDs for exact comparisons. Historical elapsed times exclude the shared encoder and vary by hardware.

## Scope of reproduction

The probability tests generate their own inputs. With the original checkpoint, readers can reconstruct V2 and run both local decoding conditions on their own audio. The aggregate files preserve reported numerators and denominators. Repeating the original training and confirmation cohorts would also require the archived source recordings, split manifests, transformations and scoring annotations. Those materials are outside this public release.

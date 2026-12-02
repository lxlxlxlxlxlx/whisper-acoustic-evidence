"""Pure forward-only PyTorch Whisper-Large-v3-Turbo mechanistic inspector.

Loads weights directly from `whisper-turbo/model.bin` (zero extra disk copies, zero downloads).
Strictly enforces `torch.set_grad_enabled(False)` globally: NO autograd, NO backward passes,
NO gradient-based optimization — 100% pure Weight-Space Programming.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from faster_whisper.audio import pad_or_trim
from faster_whisper.feature_extractor import FeatureExtractor
from tokenizers import Tokenizer

from wsp import MODEL_DIR
from wsp.ct2_io import CT2WhisperReader

# Strictly forbid autograd globally
torch.set_grad_enabled(False)


class WhisperTurboMechanistic:
    """Mechanistic forward-pass & weight-space inspector for Whisper-Large-v3-Turbo."""

    def __init__(
        self,
        model_dir: Path = MODEL_DIR,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        torch.set_grad_enabled(False)
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        self.reader = CT2WhisperReader(self.model_dir / "model.bin")
        self.fe = FeatureExtractor(feature_size=128)
        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        self.weights: Dict[str, torch.Tensor] = {}
        self._load_all_weights()

        self.n_enc_layers = 32
        self.n_dec_layers = 4
        self.n_heads = 20
        self.head_dim = 64
        self.d_model = 1280

        # Useful special token IDs
        self.sot_id = self.tokenizer.token_to_id("<|startoftranscript|>")
        self.en_id = self.tokenizer.token_to_id("<|en|>")
        self.transcribe_id = self.tokenizer.token_to_id("<|transcribe|>")
        self.notimestamps_id = self.tokenizer.token_to_id("<|notimestamps|>")
        self.nospeech_id = self.tokenizer.token_to_id("<|nospeech|>")
        self.eot_id = self.tokenizer.token_to_id("<|endoftext|>")
        self.ts_begin_id = self.tokenizer.token_to_id("<|0.00|>")

    def _load_all_weights(self) -> None:
        for entry in self.reader.ordered_entries:
            if entry.dtype_id in (0, 4):
                arr = self.reader.get_numpy(entry.name, copy=True)
                t = torch.from_numpy(arr).to(device=self.device, dtype=self.dtype)
                self.weights[entry.name] = t

    def reload_edited_tensors(self, edits: Dict[str, np.ndarray]) -> None:
        """Reload baseline for all previously modified tensors and apply `edits` in GPU memory."""
        self._load_all_weights()
        for name, arr in edits.items():
            self.weights[name] = torch.from_numpy(arr.copy()).to(device=self.device, dtype=self.dtype)

    def extract_mel(self, audio_16k: np.ndarray) -> torch.Tensor:
        """Compute exact 30s (128, 3000) log-mel spectrogram matching faster-whisper."""
        feats = pad_or_trim(self.fe(audio_16k))
        return torch.from_numpy(feats).unsqueeze(0).to(device=self.device, dtype=self.dtype)

    def _layer_norm(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        gamma = self.weights[f"{prefix}/gamma"]
        beta = self.weights[f"{prefix}/beta"]
        return F.layer_norm(x.float(), (self.d_model,), gamma.float(), beta.float(), eps=1e-5).to(self.dtype)

    def encode(
        self,
        mel: torch.Tensor,
        return_layer_states: bool = False,
        return_attn_layers: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        """Run 32-layer Whisper encoder with optional intermediate residual & attention capture."""
        w = self.weights
        x = F.gelu(F.conv1d(mel, w["encoder/conv1/weight"], w["encoder/conv1/bias"], stride=1, padding=1))
        x = F.gelu(F.conv1d(x, w["encoder/conv2/weight"], w["encoder/conv2/bias"], stride=2, padding=1))
        x = x.transpose(1, 2)  # [B, 1500, 1280]
        pos = w["encoder/position_encodings/encodings"][: x.shape[1]]
        x = x + pos.unsqueeze(0)

        info: Dict[str, object] = {}
        layer_states = [x] if return_layer_states else []
        attn_maps = {}
        attn_set = set(return_attn_layers or [])
        B, T, D = x.shape
        scale = self.head_dim ** -0.5

        for l in range(self.n_enc_layers):
            lp = f"encoder/layer_{l}"
            h = self._layer_norm(x, f"{lp}/self_attention/layer_norm")
            qkv = F.linear(h, w[f"{lp}/self_attention/linear_0/weight"], w[f"{lp}/self_attention/linear_0/bias"])
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

            if l in attn_set:
                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
                probs = F.softmax(scores, dim=-1)
                attn_maps[l] = probs.to(torch.float16).detach()
                attn_out = torch.matmul(probs.to(self.dtype), v)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)

            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
            x = x + F.linear(attn_out, w[f"{lp}/self_attention/linear_1/weight"], w[f"{lp}/self_attention/linear_1/bias"])

            h = self._layer_norm(x, f"{lp}/ffn/layer_norm")
            ff = F.gelu(F.linear(h, w[f"{lp}/ffn/linear_0/weight"], w[f"{lp}/ffn/linear_0/bias"]))
            x = x + F.linear(ff, w[f"{lp}/ffn/linear_1/weight"], w[f"{lp}/ffn/linear_1/bias"])

            if return_layer_states:
                layer_states.append(x)

        enc_out = self._layer_norm(x, "encoder/layer_norm")
        if return_layer_states:
            info["layer_states"] = layer_states
        if attn_maps:
            info["attn_maps"] = attn_maps
        return enc_out, info

    def decode_step_detailed(
        self,
        enc_out: torch.Tensor,
        token_ids: List[int],
    ) -> Dict[str, object]:
        """Run full sequence through 4-layer decoder, decomposing every cross-attn head, self-attn, and FFN."""
        w = self.weights
        B, T_enc, D = enc_out.shape
        S = len(token_ids)
        tok_t = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        x = w["decoder/embeddings/weight"][tok_t] + w["decoder/position_encodings/encodings"][:S].unsqueeze(0)

        scale = self.head_dim ** -0.5
        causal_mask = torch.triu(torch.full((S, S), float("-inf"), device=self.device), diagonal=1)

        cross_attns = []          # [4, B, 20, S, 1500]
        cross_head_contribs = []  # [4, B, 20, S, 1280] (before bias)
        sa_contribs = []          # [4, B, S, 1280]
        ffn_contribs = []         # [4, B, S, 1280]
        ffn_acts = []             # [4, B, S, 5120]
        resid_after_layer = []

        for l in range(self.n_dec_layers):
            lp = f"decoder/layer_{l}"

            # 1. Causal Self-Attention
            h_sa = self._layer_norm(x, f"{lp}/self_attention/layer_norm")
            qkv = F.linear(h_sa, w[f"{lp}/self_attention/linear_0/weight"], w[f"{lp}/self_attention/linear_0/bias"])
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            sa_scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale + causal_mask
            sa_probs = F.softmax(sa_scores, dim=-1).to(self.dtype)
            sa_out = torch.matmul(sa_probs, v).transpose(1, 2).contiguous().view(B, S, D)
            sa_delta = F.linear(sa_out, w[f"{lp}/self_attention/linear_1/weight"], w[f"{lp}/self_attention/linear_1/bias"])
            x = x + sa_delta
            sa_contribs.append(sa_delta)

            # 2. Encoder-Decoder Cross-Attention
            h_ca = self._layer_norm(x, f"{lp}/attention/layer_norm")
            q_ca = F.linear(h_ca, w[f"{lp}/attention/linear_0/weight"], w[f"{lp}/attention/linear_0/bias"])
            kv_ca = F.linear(enc_out, w[f"{lp}/attention/linear_1/weight"], w[f"{lp}/attention/linear_1/bias"])
            k_ca, v_ca = kv_ca.chunk(2, dim=-1)

            q_ca = q_ca.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            k_ca = k_ca.view(B, T_enc, self.n_heads, self.head_dim).transpose(1, 2)
            v_ca = v_ca.view(B, T_enc, self.n_heads, self.head_dim).transpose(1, 2)

            ca_scores = torch.matmul(q_ca.float(), k_ca.float().transpose(-2, -1)) * scale
            ca_probs = F.softmax(ca_scores, dim=-1)
            head_vals = torch.matmul(ca_probs.to(self.dtype), v_ca)  # [B, 20, S, 64]

            # Per-head projection into 1280-dim residual stream
            wo = w[f"{lp}/attention/linear_2/weight"].view(D, self.n_heads, self.head_dim)  # [1280, 20, 64]
            # head_contrib[b, h, s, d] = sum_k head_vals[b, h, s, k] * wo[d, h, k]
            per_head = torch.einsum("bhsf,dhf->bhsd", head_vals.float(), wo.float()).to(self.dtype)
            ca_delta = per_head.sum(dim=1) + w[f"{lp}/attention/linear_2/bias"]
            x = x + ca_delta

            cross_attns.append(ca_probs.to(torch.float16))
            cross_head_contribs.append(per_head)

            # 3. FFN
            h_ff = self._layer_norm(x, f"{lp}/ffn/layer_norm")
            act = F.gelu(F.linear(h_ff, w[f"{lp}/ffn/linear_0/weight"], w[f"{lp}/ffn/linear_0/bias"]))
            ff_delta = F.linear(act, w[f"{lp}/ffn/linear_1/weight"], w[f"{lp}/ffn/linear_1/bias"])
            x = x + ff_delta
            ffn_acts.append(act)
            ffn_contribs.append(ff_delta)
            resid_after_layer.append(x)

        final_h = self._layer_norm(x, "decoder/layer_norm")
        logits = F.linear(final_h, w["decoder/embeddings/weight"])  # [B, S, 51866]

        return {
            "logits": logits,
            "final_h": final_h,
            "cross_attns": torch.stack(cross_attns, dim=0),               # [4, B, 20, S, 1500]
            "cross_head_contribs": torch.stack(cross_head_contribs, dim=0), # [4, B, 20, S, 1280]
            "sa_contribs": torch.stack(sa_contribs, dim=0),               # [4, B, S, 1280]
            "ffn_contribs": torch.stack(ffn_contribs, dim=0),             # [4, B, S, 1280]
            "ffn_acts": torch.stack(ffn_acts, dim=0),                     # [4, B, S, 5120]
            "resid_after_layer": resid_after_layer,
        }

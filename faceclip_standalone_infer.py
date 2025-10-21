# faceclip_standalone_infer.py (clean)
# Straight FaceCLIP-style inference: face + text -> fused tokens/embeddings
# Works fully offline with local tokenizer + T5 state_dict.

import os
import argparse
from typing import Optional

import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from transformers import (
    PreTrainedTokenizerFast, T5TokenizerFast,
    T5Config, T5EncoderModel,
)

from faceclip_wrapper import (
    FaceCLIPConfig, FaceCLIPEncoder,
    load_face_backbone_any, TextBackboneShim
)

# ---------- image preprocessing ----------
def preprocess_face(img_path: str, size: int = 224) -> torch.Tensor:
    img = Image.open(img_path).convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    # TODO: add encoder-specific mean/std if needed
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return torch.from_numpy(arr)[None, ...]  # 1x3xHxW

# ---------- tokenizer (search models_dir/tokenizer_dir) ----------
def load_tokenizer(models_dir: str, tokenizer_dir: Optional[str] = None):
    candidates = []
    if tokenizer_dir:
        candidates.append(tokenizer_dir)
    candidates.append(os.path.join(models_dir, "tokenizer"))
    candidates.append(models_dir)

    tried = []
    for base in candidates:
        tj = os.path.join(base, "tokenizer.json")
        sp = os.path.join(base, "spiece.model")
        if os.path.exists(tj):
            print(f"[tokenizer] Using tokenizer.json at: {tj}")
            return PreTrainedTokenizerFast(tokenizer_file=tj)
        if os.path.exists(sp):
            print(f"[tokenizer] Using spiece.model at: {sp}")
            return T5TokenizerFast(vocab_file=sp)
        tried.append(base)

    raise RuntimeError("No local tokenizer found.\nLooked in:\n  - " + "\n  - ".join(tried))

# ---------- robust T5 config inference (offline) ----------
def _first(sd, keys):
    for k in keys:
        if k in sd:
            return sd[k]
    return None

def _infer_d_model(sd: dict) -> Optional[int]:
    t = _first(sd, ["encoder.final_layer_norm.weight", "final_layer_norm.weight"])
    if t is not None and t.ndim == 1:
        return int(t.shape[0])

    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            if k.endswith(("SelfAttention.q.weight","SelfAttention.k.weight","SelfAttention.v.weight","SelfAttention.o.weight")):
                return int(v.shape[0])
            if "SelfAttention" in k and k.endswith(".weight"):
                return int(v.shape[0])

    for k, v in sd.items():
        if k.endswith("DenseReluDense.wi_0.weight") and isinstance(v, torch.Tensor) and v.ndim == 2:
            return int(v.shape[1])

    for k, v in sd.items():
        if k.endswith(("layer.0.layer_norm.weight","layer.1.layer_norm.weight")) and isinstance(v, torch.Tensor) and v.ndim == 1:
            return int(v.shape[0])

    # fallback: most common 2D dim in 512..8192 divisible by 64
    from collections import Counter
    c = Counter()
    for v in sd.values():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            for d in v.shape:
                if 512 <= d <= 8192 and d % 64 == 0:
                    c[d] += 1
    if c:
        return int(c.most_common(1)[0][0])
    return None

def _infer_num_layers(sd: dict) -> Optional[int]:
    idxs = []
    for k in sd.keys():
        if "encoder.block." in k:
            try:
                idxs.append(int(k.split("encoder.block.")[1].split(".")[0]))
            except Exception:
                pass
    return (max(idxs) + 1) if idxs else None

def _infer_num_heads(sd: dict, d_model: Optional[int]) -> Optional[int]:
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2 and "relative_attention_bias" in k:
            return int(v.shape[1])
    return (d_model // 64) if d_model else None

def _infer_d_ff(sd: dict, d_model: Optional[int]) -> Optional[int]:
    for k, v in sd.items():
        if k.endswith("DenseReluDense.wi_0.weight") and isinstance(v, torch.Tensor) and v.ndim == 2:
            return int(v.shape[0])
    return int(2.5 * d_model) if d_model else None

def build_t5_config_from_sd_and_tokenizer(
    sd: dict,
    tokenizer,
    force_d_model: Optional[int] = None,
    force_layers: Optional[int] = None,
    force_heads: Optional[int] = None,
    force_d_ff: Optional[int] = None,
) -> T5Config:
    d_model   = force_d_model or _infer_d_model(sd)
    if d_model is None:
        raise RuntimeError("Could not infer d_model from state_dict; pass --force_d_model")

    num_layers = force_layers or _infer_num_layers(sd) or 24
    num_heads  = force_heads  or _infer_num_heads(sd, d_model) or max(1, d_model // 64)
    d_ff       = force_d_ff  or _infer_d_ff(sd, d_model) or int(2.5 * d_model)
    vocab_size = int(getattr(tokenizer, "vocab_size", None) or tokenizer.get_vocab_size())

    print(f"[T5 infer] d_model={d_model} layers={num_layers} heads={num_heads} d_ff={d_ff} vocab={vocab_size}")
    return T5Config(
        vocab_size=vocab_size,
        d_model=d_model,
        d_kv=64,
        d_ff=d_ff,
        num_layers=num_layers,
        num_heads=num_heads,
        is_encoder_decoder=False,
        feed_forward_proj="gated-gelu",
        use_cache=False,
    )

def load_t5_encoder(
    t5_path: str,
    device: str,
    tokenizer,
    force_d_model: Optional[int] = None,
    force_layers: Optional[int] = None,
    force_heads: Optional[int] = None,
    force_d_ff: Optional[int] = None,
) -> T5EncoderModel:
    sd = torch.load(t5_path, map_location="cpu")
    if not isinstance(sd, dict):
        raise RuntimeError("face_t5_encoder.pt must be a state_dict (dict of tensors)")
    cfg = build_t5_config_from_sd_and_tokenizer(
        sd, tokenizer,
        force_d_model=force_d_model,
        force_layers=force_layers,
        force_heads=force_heads,
        force_d_ff=force_d_ff,
    )
    model = T5EncoderModel(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[T5 load] missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()

# ---------- main ----------
def main():
    import os, argparse, torch
    from faceclip_wrapper import (
        FaceCLIPConfig, FaceCLIPEncoder,
        load_face_backbone_any, TextBackboneShim
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", required=True)
    ap.add_argument("--ref_face", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--tokenizer_dir", default=None)
    ap.add_argument("--d_model", type=int, default=1024)
    ap.add_argument("--proj_dim", type=int, default=1024)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dtype", choices=["fp16","bf16","fp32"], default="bf16")
    # optional overrides for weird T5 checkpoints
    ap.add_argument("--force_d_model", type=int, default=None)
    ap.add_argument("--force_layers", type=int, default=None)
    ap.add_argument("--force_heads", type=int, default=None)
    ap.add_argument("--force_d_ff", type=int, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    face_path = os.path.join(args.models_dir, "face_clip_encoder.pt")
    t5_path   = os.path.join(args.models_dir, "face_t5_encoder.pt")

    print("[paths]")
    print("  models_dir   :", args.models_dir)
    print("  tokenizer_dir:", args.tokenizer_dir or "<auto>")
    print("  face_path    :", face_path)
    print("  t5_path      :", t5_path)

    # 1) TOKENIZER FIRST
    tok = load_tokenizer(models_dir=args.models_dir, tokenizer_dir=args.tokenizer_dir)

    # 2) T5 encoder (offline) -> wrap
    t5_encoder = load_t5_encoder(
        t5_path, device=device, tokenizer=tok,
        force_d_model=args.force_d_model,
        force_layers=args.force_layers,
        force_heads=args.force_heads,
        force_d_ff=args.force_d_ff,
    )
    text_backbone = TextBackboneShim(t5_encoder).to(device)

    # 3) FACE BACKBONE (create BEFORE you probe)
    face_backbone = load_face_backbone_any(face_path)
    # move to device if possible
    try:
        face_backbone = face_backbone.to(device)
    except AttributeError:
        pass  # ScriptModules usually support .to, but just in case

    # 4) PROBE DIMS (now that both backbones exist)
    with torch.no_grad():
        f = face_backbone(torch.randn(1, 3, 224, 224, device=device))
        if isinstance(f, (tuple, list)):
            f = f[0]
        if f.ndim not in (2, 3):
            raise RuntimeError(f"Unexpected face output shape: {tuple(f.shape)}")
        d_face_in = int(f.shape[-1])

        sample = tok(["probe"], return_tensors="pt")
        sample_ids  = sample["input_ids"].to(device)
        sample_mask = sample.get("attention_mask")
        if sample_mask is not None:
            sample_mask = sample_mask.to(device)
        h = text_backbone(sample_ids, sample_mask)
        d_txt_in = int(h.shape[-1])

    print(f"[probe] d_face_in={d_face_in}  d_txt_in={d_txt_in}")

    # 5) BUILD WRAPPER
    cfg = FaceCLIPConfig(
        d_model=args.d_model, nhead=args.nhead, depth=args.depth,
        project_dim=args.proj_dim, txt_pool="cls", face_pool="cls",
    )
    encoder = FaceCLIPEncoder(cfg, face_backbone, text_backbone, d_face_in, d_txt_in).to(device).eval()

    # 6) REAL INPUTS
    face = preprocess_face(args.ref_face, size=224).to(device).to(dtype)
    batch = tok([args.prompt], return_tensors="pt")
    input_ids = batch["input_ids"].to(device)
    attn = batch.get("attention_mask")
    if attn is not None:
        attn = attn.to(device)

    # 7) RUN
    with torch.no_grad():
        fused_face, fused_txt, face_emb, text_emb = encoder(
            face_input=face,
            text_args=(input_ids, attn),
        )

    print("fused_face:", tuple(fused_face.shape),
          "fused_txt:", tuple(fused_txt.shape),
          "face_emb:", tuple(face_emb.shape),
          "text_emb:", tuple(text_emb.shape))


if __name__ == "__main__":
    main()

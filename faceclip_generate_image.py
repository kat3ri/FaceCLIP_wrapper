
# faceclip_generate_image.py
#
# Make an image from FaceCLIP embeddings by calling your own DiT/UNet sampler.
# You provide the sampler module + function names via CLI flags — so you don't have to edit this file.
#
# Usage (FLUX/DiT example):
#   python faceclip_generate_image.py \
#     --models_dir /workspace/FaceCLIP \
#     --tokenizer_dir /workspace/FaceCLIP/tokenizer \
#     --ref_face /path/to/face.jpg \
#     --prompt "cinematic portrait, soft window light" \
#     --backend dit \
#     --cond_dim 1024 --id_tokens 16 --steps 30 --cfg 4.5 \
#     --sampler_module your_pkg.flux_samplers \
#     --sampler_load_fn load_dit \
#     --sampler_sample_fn sample_dit \
#     --out /workspace/FaceCLIP/out.png
#
# Usage (SDXL/UNet example):
#   python faceclip_generate_image.py \
#     ...same args... --backend unet \
#     --sampler_module your_pkg.sdxl_samplers \
#     --sampler_load_fn load_unet \
#     --sampler_sample_fn sample_unet \
#     --out out.png
#
# The sampler functions should have signatures like:
#   model = load_dit(weight_path: str, device: str, dtype: torch.dtype) -> nn.Module
#   img   = sample_dit(model, cond_tokens, steps:int, height:int, width:int, cfg_scale:float, seed:int) -> PIL.Image.Image
#
#   model = load_unet(weight_path: str, device: str, dtype: torch.dtype) -> nn.Module
#   img   = sample_unet(model, encoder_hidden_states, steps:int, height:int, width:int, cfg_scale:float, seed:int) -> PIL.Image.Image
#
# This script is fully offline; it uses your local tokenizer + T5 state_dict.
from __future__ import annotations

import os, importlib, argparse
from typing import Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn

from transformers import (
    PreTrainedTokenizerFast, T5TokenizerFast,
    T5Config, T5EncoderModel,
)

from faceclip_wrapper import (
    FaceCLIPConfig, FaceCLIPEncoder,
    load_face_backbone_any, TextBackboneShim
)

# ---------- basic utils ----------
def preprocess_face(img_path: str, size: int = 224) -> torch.Tensor:
    img = Image.open(img_path).convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    # TODO: add encoder-specific mean/std if needed
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    return torch.from_numpy(arr)[None, ...]  # 1x3xHxW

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

# ---------- robust offline T5 loader ----------
def _first(sd, keys):
    for k in keys:
        if k in sd:
            return sd[k]
    return None

def _infer_d_model(sd: dict):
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
    from collections import Counter
    c = Counter()
    for v in sd.values():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            for d in v.shape:
                if 512 <= d <= 8192 and d % 64 == 0:
                    c[d] += 1
    return int(c.most_common(1)[0][0]) if c else None

def _infer_num_layers(sd: dict):
    idxs = []
    for k in sd.keys():
        if "encoder.block." in k:
            try:
                idxs.append(int(k.split("encoder.block.")[1].split(".")[0]))
            except Exception:
                pass
    return (max(idxs) + 1) if idxs else None

def _infer_num_heads(sd: dict, d_model: Optional[int]):
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2 and "relative_attention_bias" in k:
            return int(v.shape[1])
    return (d_model // 64) if d_model else None

def _infer_d_ff(sd: dict, d_model: Optional[int]):
    for k, v in sd.items():
        if k.endswith("DenseReluDense.wi_0.weight") and isinstance(v, torch.Tensor) and v.ndim == 2:
            return int(v.shape[0])
    return int(2.5 * d_model) if d_model else None

def build_t5_config_from_sd_and_tokenizer(
    sd: dict, tokenizer, force_d_model=None, force_layers=None, force_heads=None, force_d_ff=None
) -> T5Config:
    d_model = force_d_model or _infer_d_model(sd)
    if d_model is None:
        raise RuntimeError("Could not infer d_model from T5 state_dict; pass --force_d_model")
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

def load_t5_encoder(t5_path: str, device: str, tokenizer, force_d_model=None, force_layers=None, force_heads=None, force_d_ff=None):
    sd = torch.load(t5_path, map_location="cpu")
    if not isinstance(sd, dict):
        raise RuntimeError("face_t5_encoder.pt must be a state_dict (dict of tensors)")
    cfg = build_t5_config_from_sd_and_tokenizer(sd, tokenizer, force_d_model, force_layers, force_heads, force_d_ff)
    model = T5EncoderModel(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[T5 load] missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()

# ---------- id token projector ----------
class FaceIdProjector(nn.Module):
    def __init__(self, d_in: int, d_out: int, n_tokens: int, alpha: float = 1.0):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out * n_tokens)
        self.n_tokens = n_tokens
        self.d_out = d_out
        self.register_buffer("alpha", torch.tensor(alpha))

    @torch.no_grad()
    def forward(self, face_emb: torch.Tensor):
        z = self.lin(face_emb)                          # (B, d_out * n_tokens)
        z = z.view(face_emb.shape[0], self.n_tokens, self.d_out)
        return z * self.alpha

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", required=True)
    ap.add_argument("--ref_face", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--tokenizer_dir", default=None)
    ap.add_argument("--backend", choices=["dit","unet"], default="dit")
    ap.add_argument("--cond_dim", type=int, default=1024)
    ap.add_argument("--id_tokens", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=4.5)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["fp32","bf16","fp16"], default="fp32")
    ap.add_argument("--out", required=True)

    # Where/how to call your sampler:
    ap.add_argument("--sampler_module", required=True, help="Python module path that exposes load_* and sample_* fns")
    ap.add_argument("--sampler_load_fn", required=True,  help="Function name to load model (e.g., load_dit)")
    ap.add_argument("--sampler_sample_fn", required=True,help="Function name to sample (e.g., sample_dit)")

    # Optional manual T5 shape overrides
    ap.add_argument("--force_d_model", type=int, default=None)
    ap.add_argument("--force_layers", type=int, default=None)
    ap.add_argument("--force_heads", type=int, default=None)
    ap.add_argument("--force_d_ff", type=int, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    dtype = dtype_map[args.dtype]

    # Resolve paths
    face_path = os.path.join(args.models_dir, "face_clip_encoder.pt")
    t5_path   = os.path.join(args.models_dir, "face_t5_encoder.pt")
    base_path = os.path.join(args.models_dir, "dit.pt" if args.backend=="dit" else "unet.pt")

    print("[paths]")
    print("  models_dir   :", args.models_dir)
    print("  tokenizer_dir:", args.tokenizer_dir or "<auto>")
    print("  face_path    :", face_path)
    print("  t5_path      :", t5_path)
    print("  base_path    :", base_path)

    # Tokenizer first
    tok = load_tokenizer(models_dir=args.models_dir, tokenizer_dir=args.tokenizer_dir)

    # T5 encoder (offline)
    t5_encoder = load_t5_encoder(
        t5_path, device=device, tokenizer=tok,
        force_d_model=args.force_d_model, force_layers=args.force_layers,
        force_heads=args.force_heads, force_d_ff=args.force_d_ff,
    )
    text_backbone = TextBackboneShim(t5_encoder).to(device)

    # Face backbone
    face_backbone = load_face_backbone_any(face_path)
    try:
        face_backbone = face_backbone.to(device)
    except Exception:
        pass

    # Probe dims
    with torch.no_grad():
        f = face_backbone(torch.randn(1,3,224,224, device=device))
        if isinstance(f, (tuple, list)): f = f[0]
        if f.ndim not in (2,3):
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

    # Build FaceCLIP wrapper
    cfg = FaceCLIPConfig(
        d_model=args.cond_dim, nhead=8, depth=2,  # internal d_model matches your cond_dim
        project_dim=args.cond_dim, txt_pool="cls", face_pool="cls",
    )
    encoder = FaceCLIPEncoder(cfg, face_backbone, text_backbone, d_face_in, d_txt_in).to(device).eval()

    # Real inputs
    face = preprocess_face(args.ref_face, size=224).to(device)
    batch = tok([args.prompt], return_tensors="pt")
    input_ids = batch["input_ids"].to(device)
    attn = batch.get("attention_mask")
    if attn is not None: attn = attn.to(device)

    # Fused tokens + embeddings
    with torch.no_grad():
        fused_face, fused_txt, face_emb, text_emb = encoder(
            face_input=face,
            text_args=(input_ids, attn),
        )

    print("fused_face:", tuple(fused_face.shape),
          "fused_txt:", tuple(fused_txt.shape),
          "face_emb:", tuple(face_emb.shape),
          "text_emb:", tuple(text_emb.shape))

    # Turn face_emb into ID tokens and concat with text tokens
    projector = FaceIdProjector(d_in=args.cond_dim, d_out=args.cond_dim, n_tokens=args.id_tokens, alpha=args.alpha).to(device).eval()
    with torch.no_grad():
        id_tokens = projector(face_emb)                               # (B, T_id, D)
        cond_tokens = torch.cat([fused_txt.to(device), id_tokens], 1) # (B, T_txt+T_id, D)

    # Import your sampler dynamically
    mod = importlib.import_module(args.sampler_module)
    load_fn = getattr(mod, args.sampler_load_fn)
    sample_fn = getattr(mod, args.sampler_sample_fn)

    # Load base model and sample
    if args.backend == "dit":
        model = load_fn(base_path, device=device, dtype=dtype)  # user-provided
        img   = sample_fn(model, cond_tokens=cond_tokens, steps=args.steps,
                          height=args.height, width=args.width, cfg_scale=args.cfg, seed=args.seed)
    else:
        model = load_fn(base_path, device=device, dtype=dtype)  # user-provided
        img   = sample_fn(model, encoder_hidden_states=cond_tokens, steps=args.steps,
                          height=args.height, width=args.width, cfg_scale=args.cfg, seed=args.seed)

    if isinstance(img, Image.Image):
        img.save(args.out)
    else:
        # accept torch tensor (B,3,H,W) in [0,1]
        if isinstance(img, torch.Tensor):
            arr = (img[0].clamp(0,1).detach().cpu().numpy().transpose(1,2,0) * 255).astype("uint8")
            Image.fromarray(arr).save(args.out)
        else:
            raise RuntimeError("Sampler returned an unsupported type; expected PIL.Image or (B,3,H,W) tensor.")

    print("Saved image to:", args.out)


if __name__ == "__main__":
    main()

# faceclip_flux_bridge.py
#
# Generate an image using Hugging Face Diffusers' FluxPipeline
# while injecting FaceCLIP-conditioned text embeddings (face + text fusion).
#
# Usage:
#   pip install -U diffusers transformers accelerate safetensors
#   python faceclip_flux_bridge.py \
#       --models_dir /workspace/FaceCLIP \
#       --tokenizer_dir /workspace/FaceCLIP/tokenizer \
#       --ref_face /path/to/face.jpg \
#       --prompt "cinematic portrait, soft window light" \
#       --flux_model black-forest-labs/FLUX.1-dev \
#       --steps 30 --cfg 3.5 --height 768 --width 512 \
#       --out /workspace/FaceCLIP/flux_faceclip.png

import os, argparse, numpy as np
from PIL import Image
import torch
from transformers import PreTrainedTokenizerFast, T5TokenizerFast, T5Config, T5EncoderModel
from diffusers import FluxPipeline

from faceclip_wrapper import FaceCLIPConfig, FaceCLIPEncoder, load_face_backbone_any, TextBackboneShim

# --- CLIP text encoder loader (offline, from state_dict) ---
# --- CLIP text encoder loader (offline from state_dict) ---
import re
import torch
from transformers import CLIPTextConfig, CLIPTextModel

def load_clip_text_encoder(sd_path: str, device: str = "cuda") -> CLIPTextModel:
    sd = torch.load(sd_path, map_location="cpu")
    if not isinstance(sd, dict):
        raise RuntimeError("Expected a state_dict (dict) at sd_path")

    # Strip the wrapper prefix you showed: "model.encoder_1."
    if any(k.startswith("model.encoder_1.") for k in sd.keys()):
        sd = { k[len("model.encoder_1."):] if k.startswith("model.encoder_1.") else k: v
               for k, v in sd.items() }

    # Now keys begin with "text_model.*" — perfect for CLIPTextModel

    # Shapes we saw in your printout:
    tok_w = sd["text_model.embeddings.token_embedding.weight"]
    pos_w = sd["text_model.embeddings.position_embedding.weight"]
    vocab_size  = tok_w.shape[0]        # 49408
    hidden_size = tok_w.shape[1]        # 768
    max_pos     = pos_w.shape[0]        # 77

    # Infer num layers via regex: text_model.encoder.layers.<i>.
    layer_idxs = set()
    pat = re.compile(r"^text_model\.encoder\.layers\.(\d+)\.")
    for k in sd.keys():
        m = pat.match(k)
        if m:
            layer_idxs.add(int(m.group(1)))
    num_hidden_layers = (max(layer_idxs) + 1) if layer_idxs else 12

    # Infer MLP intermediate size from fc1
    inter_size = None
    for k, v in sd.items():
        if k.endswith("mlp.fc1.weight") and v.ndim == 2:
            inter_size = v.shape[0]     # 3072 typical
            break
    if inter_size is None:
        inter_size = 4 * hidden_size

    cfg = CLIPTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=hidden_size // 64,   # 768/64 = 12 heads
        max_position_embeddings=max_pos,
        layer_norm_eps=1e-5,
        hidden_act="gelu",
        initializer_range=0.02,
        bos_token_id=0, eos_token_id=2, pad_token_id=1,
    )

    model = CLIPTextModel(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[CLIP load] missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()


from transformers import CLIPTokenizerFast

def load_clip_tokenizer_or_fallback(tokenizer_dir: str | None = None):
    """
    Try a local CLIP tokenizer first (vocab.json + merges.txt in tokenizer_dir).
    If not found, fall back to HF Hub's openai/clip-vit-large-patch14.
    """
    import os
    if tokenizer_dir:
        vocab_json = os.path.join(tokenizer_dir, "vocab.json")
        merges_txt = os.path.join(tokenizer_dir, "merges.txt")
        if os.path.exists(vocab_json) and os.path.exists(merges_txt):
            print(f"[tokenizer] Using local CLIP tokenizer in: {tokenizer_dir}")
            return CLIPTokenizerFast(vocab_file=vocab_json, merges_file=merges_txt)

    # Fallback: pull from Hub (simple and reliable)
    print("[tokenizer] Falling back to HF: openai/clip-vit-large-patch14")
    return CLIPTokenizerFast.from_pretrained("openai/clip-vit-large-patch14")



def preprocess_face(img_path, size=224):
    img = Image.open(img_path).convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)[None, ...]


def load_tokenizer(models_dir, tokenizer_dir=None):
    candidates = []
    if tokenizer_dir:
        candidates.append(tokenizer_dir)
    candidates.append(os.path.join(models_dir, "tokenizer"))
    candidates.append(models_dir)
    for base in candidates:
        tj = os.path.join(base, "tokenizer.json")
        sp = os.path.join(base, "spiece.model")
        if os.path.exists(tj):
            return PreTrainedTokenizerFast(tokenizer_file=tj)
        if os.path.exists(sp):
            return T5TokenizerFast(vocab_file=sp)
    raise RuntimeError("No local tokenizer found (need tokenizer.json or spiece.model).")


def _first(sd, keys):
    for k in keys:
        if k in sd:
            return sd[k]
    return None


def _infer_d_model(sd):
    t = _first(sd, ["encoder.final_layer_norm.weight", "final_layer_norm.weight"])
    if t is not None and t.ndim == 1:
        return int(t.shape[0])
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.ndim == 2:
            if "SelfAttention" in k and k.endswith(".weight"):
                return int(v.shape[0])
    return 4096


def _infer_num_layers(sd):
    idxs = []
    for k in sd.keys():
        if "encoder.block." in k:
            try:
                idxs.append(int(k.split("encoder.block.")[1].split(".")[0]))
            except Exception:
                pass
    return (max(idxs) + 1) if idxs else 24


def build_t5_config_from_sd_and_tokenizer(sd, tokenizer):
    d_model = _infer_d_model(sd)
    num_layers = _infer_num_layers(sd)
    vocab_size = int(getattr(tokenizer, "vocab_size", None) or tokenizer.get_vocab_size())
    print(f"[T5 infer] d_model={d_model} layers={num_layers} vocab={vocab_size}")
    return T5Config(
        vocab_size=vocab_size,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=d_model // 64,
        d_ff=int(2.5 * d_model),
        is_encoder_decoder=False,
        feed_forward_proj="gated-gelu",
        use_cache=False,
    )


def load_t5_encoder(t5_path, device, tokenizer):
    sd = torch.load(t5_path, map_location="cpu")
    cfg = build_t5_config_from_sd_and_tokenizer(sd, tokenizer)
    model = T5EncoderModel(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[T5 load] missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", required=True)
    ap.add_argument("--tokenizer_dir", default=None)
    ap.add_argument("--ref_face", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--flux_model", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=3.5)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    face_path = os.path.join(args.models_dir, "face_clip_encoder.pt")
    t5_path = os.path.join(args.models_dir, "face_t5_encoder.pt")

    # Tokenizer + encoders
    # NEW: CLIP tokenizer + CLIP text encoder (matches your checkpoint)
    tok = load_clip_tokenizer_or_fallback(args.tokenizer_dir)
    clip_text = load_clip_text_encoder(t5_path, device=device)
    
    class CLIPBackboneShim(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        @torch.no_grad()
        def forward(self, input_ids, attention_mask=None):
            out = self.m(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            return out.last_hidden_state  # (B, T, 768)
    
    text_backbone = CLIPBackboneShim(clip_text).to(device)

    
    
    face_backbone = load_face_backbone_any(face_path)
    try:
        face_backbone = face_backbone.to(device)
    except Exception:
        pass

    # Probe face/text dims (optional) or just set them:
    d_face_in = 1024   # from your earlier probe
    d_txt_in  = 768    # CLIP hidden size
    
    # If you’ll feed FLUX, set d_model/project_dim to 4096 to match Flux text width.
    cfg = FaceCLIPConfig(
        d_model=1024, nhead=8, depth=2, project_dim=1024,
        txt_pool="cls", face_pool="cls"
    )
    # CLIP text is 768-d, your face probe was 1024-d
    encoder = FaceCLIPEncoder(cfg, face_backbone, text_backbone, d_face_in=1024, d_txt_in=768).to(device).eval()




    # Inputs
    face = preprocess_face(args.ref_face, size=224).to(device)
    batch = tok([args.prompt], return_tensors="pt", padding="max_length", max_length=77, truncation=True)
    input_ids = batch["input_ids"].to(device)
    attn = batch.get("attention_mask")
    if attn is not None: attn = attn.to(device)


    with torch.no_grad():
        fused_face, fused_txt, face_emb, text_emb = encoder(
            face_input=face, text_args=(input_ids, attn)
        )
    print("[shapes] fused_txt", fused_txt.shape, "text_emb", text_emb.shape)  # expect (1, T, 1024), (1, 1024)


    prompt_embeds = fused_txt.to(dtype)
    pooled_prompt_embeds = text_emb.to(dtype)

    # Diffusers FLUX pipeline
    pipe = FluxPipeline.from_pretrained(args.flux_model, torch_dtype=dtype)
    pipe.enable_model_cpu_offload()
    gen = torch.Generator(device=device).manual_seed(args.seed)

    kwargs = dict(
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        num_inference_steps=args.steps,
        height=args.height,
        width=args.width,
        generator=gen,
    )
    if "schnell" in args.flux_model.lower():
        kwargs["guidance_scale"] = 0.0
    else:
        kwargs["guidance_scale"] = args.cfg

    img = pipe(**kwargs).images[0]
    img.save(args.out)
    print("Saved image to:", args.out)


if __name__ == "__main__":
    main()

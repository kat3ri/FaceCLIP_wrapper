# faceclip_wrapper.py
# FaceCLIP-style inference wrapper:
#  - Face encoder + Text encoder
#  - Fusion (self-attn per stream + dual cross-attn both directions)
#  - Projection heads to a joint embedding space
#
# Notes:
#  * load_face_backbone_any() will accept either a TorchScript archive OR a plain state_dict.
#    For state_dicts it tries to instantiate a compatible timm ViT (or ResNet) and load with strict=False.
#  * TextBackboneShim wraps a Hugging Face encoder (e.g., T5EncoderModel) to return hidden states.
#
# You’ll typically:
#   face_backbone = load_face_backbone_any("face_clip_encoder.pt")
#   text_backbone = TextBackboneShim(t5_encoder)  # returns last_hidden_state
#   enc = FaceCLIPEncoder(cfg, face_backbone, text_backbone, d_face_in, d_txt_in)
#   fused_face, fused_txt, face_emb, text_emb = enc(face_input, (input_ids, attention_mask))

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional but recommended for state_dict loading
try:
    import timm  # pip install timm
except Exception:
    timm = None


# ----------------------- utils -----------------------

def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x / (x.norm(dim=dim, keepdim=True) + eps)


# ----------------------- attention blocks -----------------------

class MultiHeadAttention(nn.Module):
    """Wrapper around nn.MultiheadAttention with batch_first=True."""
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask=None):
        out, attn_w = self.attn(q, k, v, attn_mask=attn_mask, need_weights=True, average_attn_weights=False)
        return out, attn_w  # (B,Tq,D), (B, nhead, Tq, Tk)


class DualCrossAttention(nn.Module):
    """
    Cross-attention in both directions with small linear pre-projections + FFN + residuals:
      txt <- face   and   face <- txt
    """
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        # text attends to face
        self.q_proj_txt = nn.Linear(d_model, d_model)
        self.k_proj_face = nn.Linear(d_model, d_model)
        self.v_proj_face = nn.Linear(d_model, d_model)
        self.attn_txt = MultiHeadAttention(d_model, nhead, dropout)
        self.norm_txt1 = nn.LayerNorm(d_model)
        self.ff_txt = nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.norm_txt2 = nn.LayerNorm(d_model)

        # face attends to text
        self.q_proj_face = nn.Linear(d_model, d_model)
        self.k_proj_txt = nn.Linear(d_model, d_model)
        self.v_proj_txt = nn.Linear(d_model, d_model)
        self.attn_face = MultiHeadAttention(d_model, nhead, dropout)
        self.norm_face1 = nn.LayerNorm(d_model)
        self.ff_face = nn.Sequential(nn.Linear(d_model, 4*d_model), nn.GELU(), nn.Linear(4*d_model, d_model))
        self.norm_face2 = nn.LayerNorm(d_model)

    def forward(self, txt: torch.Tensor, face: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # text <- face
        q_txt = self.q_proj_txt(txt)
        k_face = self.k_proj_face(face)
        v_face = self.v_proj_face(face)
        upd_txt, _ = self.attn_txt(q_txt, k_face, v_face)
        txt = self.norm_txt1(txt + upd_txt)
        txt = self.norm_txt2(txt + self.ff_txt(txt))

        # face <- text
        q_face = self.q_proj_face(face)
        k_txt = self.k_proj_txt(txt)
        v_txt = self.v_proj_txt(txt)
        upd_face, _ = self.attn_face(q_face, k_txt, v_txt)
        face = self.norm_face1(face + upd_face)
        face = self.norm_face2(face + self.ff_face(face))

        return txt, face


class FusionBlock(nn.Module):
    """Self-attn per stream, then dual cross-attn."""
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        self.self_txt = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dropout=dropout)
        self.self_face = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dropout=dropout)
        self.dual = DualCrossAttention(d_model, nhead, dropout)

    def forward(self, txt: torch.Tensor, face: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        txt = self.self_txt(txt)
        face = self.self_face(face)
        txt, face = self.dual(txt, face)
        return txt, face


class FusionModule(nn.Module):
    """Stack of FusionBlocks."""
    def __init__(self, d_model: int, nhead: int, depth: int = 2, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList([FusionBlock(d_model, nhead, dropout) for _ in range(depth)])

    def forward(self, txt: torch.Tensor, face: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for blk in self.blocks:
            txt, face = blk(txt, face)
        return txt, face


# ----------------------- FaceCLIP wrapper -----------------------

@dataclass
class FaceCLIPConfig:
    d_model: int               # token width after pre-projection
    nhead: int = 8
    depth: int = 2
    txt_pool: str = "cls"      # or "mean"
    face_pool: str = "cls"     # or "mean"
    project_dim: int = 1024    # final embedding width exposed to generator


class FaceCLIPEncoder(nn.Module):
    """
    Follows the architecture diagram:
      - face_backbone: (B,3,H,W) -> (B, Tf, Df) or (B, Df)
      - text_backbone: (input_ids, attention_mask) -> (B, Tt, Dt)
      - linear maps to d_model
      - Fusion (self-attn + dual cross-attn)
      - projectors -> (face_emb, text_emb) in project_dim, L2-normalized
    """
    def __init__(
        self,
        cfg: FaceCLIPConfig,
        face_backbone: nn.Module,
        text_backbone: nn.Module,
        d_face_in: int,
        d_txt_in: int,
    ):
        super().__init__()
        self.cfg = cfg
        self.face_backbone = face_backbone
        self.text_backbone = text_backbone

        self.face_in = nn.Linear(d_face_in, cfg.d_model) if d_face_in != cfg.d_model else nn.Identity()
        self.txt_in  = nn.Linear(d_txt_in,  cfg.d_model) if d_txt_in  != cfg.d_model else nn.Identity()

        self.face_norm = nn.LayerNorm(cfg.d_model)
        self.txt_norm  = nn.LayerNorm(cfg.d_model)

        self.fusion = FusionModule(cfg.d_model, cfg.nhead, cfg.depth)

        self.face_proj = nn.Linear(cfg.d_model, cfg.project_dim)
        self.text_proj = nn.Linear(cfg.d_model, cfg.project_dim)

    # ---- helpers ----

    def _ensure_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            return x.unsqueeze(1)
        return x

    def _pool(self, tokens: torch.Tensor, how: str) -> torch.Tensor:
        if how == "cls":
            return tokens[:, 0]
        if how == "mean":
            return tokens.mean(dim=1)
        raise ValueError(f"Unknown pool: {how}")

    # ---- encoders ----

    @torch.no_grad()
    def encode_face_tokens(self, face_input: torch.Tensor) -> torch.Tensor:
        f = self.face_backbone(face_input)                 # (B,Df) or (B,Tf,Df)
        if isinstance(f, (tuple, list)):
            f = f[0]
        f = self._ensure_tokens(f)                         # -> (B,Tf,Df)
        f = self.face_in(f)                                # -> (B,Tf,d_model)
        return f

    @torch.no_grad()
    def encode_text_tokens(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        t = self.text_backbone(input_ids=input_ids, attention_mask=attention_mask)  # (B,Tt,Dt)
        if isinstance(t, (tuple, list)):
            t = t[0]
        t = self._ensure_tokens(t)
        t = self.txt_in(t)                                 # -> (B,Tt,d_model)
        return t

    @torch.no_grad()
    def forward(
        self,
        face_input: torch.Tensor,
        text_args: Tuple[torch.Tensor, Optional[torch.Tensor]] = (),
        text_kwargs: Optional[dict] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if text_kwargs is None:
            text_kwargs = {}

        face_tokens = self.encode_face_tokens(face_input)
        text_tokens = self.encode_text_tokens(*text_args, **text_kwargs)

        face_tokens = self.face_norm(face_tokens)
        text_tokens = self.txt_norm(text_tokens)

        fused_txt, fused_face = self.fusion(text_tokens, face_tokens)

        face_vec = self._pool(fused_face, self.cfg.face_pool)
        txt_vec  = self._pool(fused_txt,  self.cfg.txt_pool)

        face_emb = l2_normalize(self.face_proj(face_vec), dim=-1)
        text_emb = l2_normalize(self.text_proj(txt_vec), dim=-1)

        return fused_face, fused_txt, face_emb, text_emb


# ----------------------- loaders & shims -----------------------

def load_face_backbone_any(path: str) -> nn.Module:
    """
    Load a face backbone from either:
      1) TorchScript archive (preferred)
      2) state_dict for a ViT-like backbone (timm), fallback to ResNet
    Returns a module that maps (B,3,H,W) -> (B,T,D) or (B,D)
    """
    # 1) TorchScript
    try:
        mod = torch.jit.load(path, map_location="cpu")
        mod.eval()
        return mod
    except Exception:
        pass

    # 2) Plain state_dict
    sd = torch.load(path, map_location="cpu")
    if not isinstance(sd, dict) or not sd:
        raise RuntimeError("Checkpoint is neither TorchScript nor a valid state_dict.")

    keys = list(sd.keys())
    looks_vit = any(("patch_embed" in k or "blocks" in k or "pos_embed" in k) for k in keys)
    looks_resnet = any(("layer1." in k or "layer2." in k or "fc.weight" in k) for k in keys)

    if looks_vit:
        if timm is None:
            raise RuntimeError("timm is required to map ViT state_dicts. pip install timm")
        try_names = [
            "vit_large_patch14_224",
            "vit_large_patch14_336",
            "vit_base_patch16_224",
            "vit_large_patch16_224",
        ]
        last_err = None
        for name in try_names:
            try:
                vit = timm.create_model(name, pretrained=False)
                vit.load_state_dict(sd, strict=False)
                vit.eval()
                # Expose tokens if possible; else return pooled vector via forward_features
                class ViTFeat(nn.Module):
                    def __init__(self, backbone):
                        super().__init__()
                        self.backbone = backbone
                    def forward(self, x):
                        if hasattr(self.backbone, "forward_features"):
                            feat = self.backbone.forward_features(x)  # (B, D) or (B, T, D)
                            return feat
                        return self.backbone(x)
                return ViTFeat(vit).eval()
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Could not map state_dict to a ViT: {last_err}")

    if looks_resnet:
        if timm is None:
            raise RuntimeError("timm is required to map ResNet state_dicts. pip install timm")
        try:
            res = timm.create_model("resnet50", pretrained=False, features_only=True)  # exposes feature maps
            res.load_state_dict(sd, strict=False)
            res.eval()
            class ResnetFeat(nn.Module):
                def __init__(self, backbone):
                    super().__init__()
                    self.backbone = backbone
                    self.pool = nn.AdaptiveAvgPool2d(1)
                def forward(self, x):
                    feats = self.backbone(x)[-1]  # last stage (B,C,H,W)
                    return self.pool(feats).flatten(1)  # (B,C)
            return ResnetFeat(res).eval()
        except Exception as e:
            raise RuntimeError(f"Could not map state_dict to ResNet: {e}")

    # Unknown layout
    sample = keys[:40]
    raise RuntimeError(
        "Unrecognized state_dict layout for face encoder.\n"
        f"Sample keys: {sample}\n"
        "Please inspect and tell me the backbone (ViT/ResNet/custom) so I can add a mapper."
    )


class TextBackboneShim(nn.Module):
    """
    Thin shim for Hugging Face encoders (e.g., T5EncoderModel).
    Ensures forward(...) returns hidden states tensor (B,T,D).
    """
    def __init__(self, encoder: nn.Module, returns_tuple: bool = False):
        super().__init__()
        self.encoder = encoder
        self.returns_tuple = returns_tuple

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if self.returns_tuple and isinstance(out, (tuple, list)):
            out = out[0]
        if hasattr(out, "last_hidden_state"):
            out = out.last_hidden_state
        return out

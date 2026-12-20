import math
from typing import Self, override
import torch
import torch.nn as nn
import torch.nn.functional as F
from configgle import Fig
from priml.model.transformer.transformer import Transformer
from priml.model.transformer.block import TransformerBlock
from priml.model.attention.attention import Attention
from priml.model.attention.rope import RoPE
from priml.model.swiglu import SwiGLU
from priml.model.norm import RMSNorm
from priml.model.embedding import Embedding


class LMHeadConfig(Fig):
    vocab_size: int = 4096
    d_model: int = 128
    mode: str = "TIED"
    rank: int = 16
    gamma_max: float = 16.0
    beta_max: float = 4.0
    init_scale: float = 0.02


class CustomLMHead(nn.Module):
    def __init__(self, cfg: LMHeadConfig):
        super().__init__()
        self.cfg = cfg
        mode = cfg.mode

        # Match baseline logit std ~ init_scale * sqrt(d_model) = 0.02 * sqrt(128) = 0.2263
        init_gamma = cfg.init_scale * math.sqrt(cfg.d_model)
        init_g = math.log(init_gamma / max(cfg.gamma_max - init_gamma, 1e-4))

        self.untied_weight = None
        self.g_vec = None
        self.g_scalar = None
        self.gamma_unbounded = None
        self.U = None
        self.V = None

        if mode in ("TIED", "TIED_MU"):
            pass
        elif mode in ("UNTIED", "UNTIED_MU", "UNTIED_SGDM_HEAD", "UNTIED_FP32_HEAD"):
            w = torch.empty(cfg.vocab_size, cfg.d_model)
            nn.init.trunc_normal_(w, std=cfg.init_scale, a=-2 * cfg.init_scale, b=2 * cfg.init_scale)
            self.untied_weight = nn.Parameter(w)
        elif mode == "COS_TIED":
            self.g_scalar = nn.Parameter(torch.full((1, 1), init_g))
        elif mode == "RO_UNBOUNDED":
            self.gamma_unbounded = nn.Parameter(torch.full((cfg.vocab_size, 1), init_gamma))
            self.U = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.rank))
            self.V = nn.Parameter(torch.randn(cfg.d_model, cfg.rank) / math.sqrt(cfg.d_model))
        elif mode in ("RO_BOUNDED", "RO_BOUNDED_MU"):
            self.g_vec = nn.Parameter(torch.full((cfg.vocab_size, 1), init_g))
            self.U = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.rank))
            self.V = nn.Parameter(torch.randn(cfg.d_model, cfg.rank) / math.sqrt(cfg.d_model))
        elif mode == "RO_BOUNDED_SCALAR_GAMMA":
            self.g_scalar = nn.Parameter(torch.full((1, 1), init_g))
            self.U = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.rank))
            self.V = nn.Parameter(torch.randn(cfg.d_model, cfg.rank) / math.sqrt(cfg.d_model))
        else:
            raise ValueError(f"Unknown head mode: {mode}")

    def compute_weight(self, emb_weight: torch.Tensor):
        mode = self.cfg.mode
        if mode == "TIED":
            return emb_weight, None, None
        elif mode == "TIED_MU":
            return emb_weight - emb_weight.mean(dim=0, keepdim=True), None, None
        elif mode in ("UNTIED", "UNTIED_SGDM_HEAD", "UNTIED_FP32_HEAD"):
            return self.untied_weight, None, None
        elif mode == "UNTIED_MU":
            return self.untied_weight - self.untied_weight.mean(dim=0, keepdim=True), None, None

        e_norm = emb_weight.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        e_hat = emb_weight / e_norm

        if mode == "COS_TIED":
            s = self.cfg.gamma_max * torch.sigmoid(self.g_scalar)
            return s * e_hat, e_hat, None

        if self.cfg.rank == 0:
            r_perp = torch.zeros_like(emb_weight)
        else:
            R = self.U @ self.V.t()
            proj = (R * e_hat).sum(dim=-1, keepdim=True) * e_hat
            r_perp = R - proj

        if mode == "RO_UNBOUNDED":
            W_out = self.gamma_unbounded * e_hat + r_perp
            return W_out, e_hat, r_perp

        if self.cfg.beta_max > 0 and self.cfg.rank > 0:
            r_norm = r_perp.norm(dim=-1, keepdim=True)
            cap = (self.cfg.beta_max / r_norm.clamp_min(1e-8)).clamp_max(1.0)
            r_perp = r_perp * cap

        if mode == "RO_BOUNDED_SCALAR_GAMMA":
            gamma = self.cfg.gamma_max * torch.sigmoid(self.g_scalar)
        else:
            gamma = self.cfg.gamma_max * torch.sigmoid(self.g_vec)

        W_out = gamma * e_hat + r_perp
        if mode == "RO_BOUNDED_MU":
            W_out = W_out - W_out.mean(dim=0, keepdim=True)
        return W_out, e_hat, r_perp


class PrimlCausalLMConfig(Fig):
    vocab_size: int = 4096
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    head_mode: str = "TIED"
    rank: int = 16
    gamma_max: float = 16.0
    beta_max: float = 4.0

    @override
    def finalize(self) -> Self:
        self = super().finalize()
        return self


class PrimlCausalLM(nn.Module):
    def __init__(self, cfg: PrimlCausalLMConfig):
        super().__init__()
        self.cfg = cfg
        t_cfg = Transformer.Config(
            channels_in=cfg.d_model,
            channels_out=cfg.d_model,
            num_layers=cfg.n_layers,
            proj_in=Embedding.Config(channels_in=cfg.vocab_size, channels_out=cfg.d_model, depth_index=()),
            block=TransformerBlock.Config(
                attn=Attention.Config(
                    num_heads=cfg.n_heads,
                    causal=True,
                    bias=False,
                    rope=RoPE.Config(channels_head=cfg.d_model // cfg.n_heads),
                ),
                ffn=SwiGLU.Config(
                    gate=False,
                    expansion=4,
                    act=F.gelu,
                    bias=False,
                    round_to=1,
                ),
                norm1=RMSNorm.Config(elementwise_affine=True),
                norm2=RMSNorm.Config(elementwise_affine=True),
                prenorm=True,
            ),
            proj_out=RMSNorm.Config(channels_in=cfg.d_model, elementwise_affine=True),
        )
        self.backbone = t_cfg.make()
        head_cfg = LMHeadConfig(
            vocab_size=cfg.vocab_size,
            d_model=cfg.d_model,
            mode=cfg.head_mode,
            rank=cfg.rank,
            gamma_max=cfg.gamma_max,
            beta_max=cfg.beta_max,
        )
        self.lm_head = CustomLMHead(head_cfg)

    def get_embedding_weight(self) -> torch.Tensor:
        return self.backbone.proj_in.weight

    def forward(self, idx: torch.Tensor):
        h = self.backbone(idx)
        W_out, e_hat, r_perp = self.lm_head.compute_weight(self.get_embedding_weight())
        if self.cfg.head_mode == "UNTIED_FP32_HEAD":
            logits = F.linear(h.float(), W_out.float())
        else:
            logits = F.linear(h, W_out)
        return logits, W_out, e_hat, r_perp

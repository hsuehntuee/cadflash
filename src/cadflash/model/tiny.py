"""TinyRSP: an untrained residual set predictor (M0 stub, about 1.5M parameters).

Input: (B, 4, 64, 64, 64) float grids [target, current, missing, extra].
Encoder: 4 stride-2 3D conv stages (64^3 -> 4^3) giving 64 tokens of width ``d``.
Decoder: 2-layer transformer decoder with Q = 16 learned queries cross-attending to the tokens.
Heads per query: op logits (ops + none), categorical slots (plane, profile type, mode),
12 x 256 numeric-bin logits, predicted gain, confidence. Global heads: value and stop.
"""
from __future__ import annotations

from ..model.codec import MODES, N_BINS, N_NUM, OPS, PLANES, PROFILES

__all__ = ["TinyRSP", "build_tiny", "count_params"]


def _torch():
    import torch
    from torch import nn

    return torch, nn


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def build_tiny(d: int = 128, n_queries: int = 16, n_layers: int = 2, seed: int | None = 0):
    torch, nn = _torch()
    if seed is not None:
        torch.manual_seed(seed)
    return TinyRSP(d=d, n_queries=n_queries, n_layers=n_layers)


def _define():
    torch, nn = _torch()

    class _TinyRSP(nn.Module):
        def __init__(self, d: int = 128, n_queries: int = 16, n_layers: int = 2, in_ch: int = 4):
            super().__init__()
            chans = [in_ch, 16, 32, 64, 96]
            layers = []
            for a, b in zip(chans[:-1], chans[1:]):
                layers += [nn.Conv3d(a, b, 3, stride=2, padding=1), nn.GroupNorm(4 if b >= 16 else 1, b), nn.GELU()]
            layers += [nn.Conv3d(chans[-1], d, 1)]
            self.encoder = nn.Sequential(*layers)
            self.pos = nn.Parameter(torch.zeros(1, 64, d))
            self.queries = nn.Parameter(torch.randn(1, n_queries, d) * 0.02)
            dec_layer = nn.TransformerDecoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.0,
                                                   batch_first=True, norm_first=True)
            self.decoder = nn.TransformerDecoder(dec_layer, n_layers)
            self.n_ops = len(OPS) + 1  # + none
            self.cat_sizes = (len(PLANES), len(PROFILES), len(MODES))
            self.head_op = nn.Linear(d, self.n_ops)
            self.head_cat = nn.ModuleList([nn.Linear(d, n) for n in self.cat_sizes])
            self.head_num = nn.Linear(d, N_NUM * N_BINS)
            self.head_gain = nn.Linear(d, 1)
            self.head_conf = nn.Linear(d, 1)
            self.head_value = nn.Linear(d, 1)
            self.head_stop = nn.Linear(d, 1)

        def forward(self, x):
            b = x.shape[0]
            f = self.encoder(x)  # (B, d, 4, 4, 4) for a 64^3 input
            tok = f.flatten(2).transpose(1, 2)  # (B, T, d)
            if tok.shape[1] == self.pos.shape[1]:
                tok = tok + self.pos
            q = self.decoder(self.queries.expand(b, -1, -1), tok)
            g = tok.mean(1)
            return {
                "op": self.head_op(q),  # (B, Q, ops + 1)
                "cat": [h(q) for h in self.head_cat],  # each (B, Q, n)
                "num": self.head_num(q).view(b, q.shape[1], N_NUM, N_BINS),
                "gain": self.head_gain(q).squeeze(-1),
                "conf": torch.sigmoid(self.head_conf(q).squeeze(-1)),
                "value": self.head_value(g).squeeze(-1),
                "stop": self.head_stop(g).squeeze(-1),
            }

        def count_params(self) -> int:
            return count_params(self)

    return _TinyRSP


_CLS = None


def TinyRSP(*args, **kwargs):  # noqa: N802 - behaves like the class constructor, defined lazily
    """Construct the torch module (torch is imported on first use)."""
    global _CLS
    if _CLS is None:
        _CLS = _define()
    return _CLS(*args, **kwargs)

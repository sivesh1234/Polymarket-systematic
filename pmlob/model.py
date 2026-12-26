"""DeepLOB (Zhang, Zohren & Roberts, 2018) with a small context input, and a linear baseline."""
import torch
from torch import nn

from .config import Config
from .data import CONTEXT


class DeepLOB(nn.Module):
    def __init__(self, cfg: Config, use_context: bool):
        super().__init__()
        f, g, slope = cfg.conv_filters, cfg.inception_filters, cfg.leaky_slope
        self.n_ctx = len(CONTEXT) if use_context else 1  # book-only still sees the price level

        def conv(i, o, k, stride=(1, 1)):
            return [nn.Conv2d(i, o, k, stride, padding="same" if stride == (1, 1) and k[1] == 1 else 0, bias=False),
                    nn.BatchNorm2d(o), nn.LeakyReLU(slope)]

        def block(i, k, stride):
            return conv(i, f, k, stride) + conv(f, f, (4, 1)) + conv(f, f, (4, 1))

        self.levels = nn.Sequential(*block(1, (1, 2), (1, 2)), *block(f, (1, 2), (1, 2)), *block(f, (1, 10), (1, 1)))
        self.inc3 = nn.Sequential(*conv(f, g, (1, 1)), *conv(g, g, (3, 1)))
        self.inc5 = nn.Sequential(*conv(f, g, (1, 1)), *conv(g, g, (5, 1)))
        self.pool = nn.Sequential(nn.MaxPool2d((3, 1), 1, (1, 0)), *conv(f, g, (1, 1)))
        self.lstm = nn.LSTM(3 * g, cfg.lstm_units, batch_first=True)
        self.head = nn.Sequential(nn.Linear(cfg.lstm_units + self.n_ctx, cfg.head_units), nn.LeakyReLU(slope),
                                  nn.Dropout(cfg.dropout), nn.Linear(cfg.head_units, 3 * len(cfg.horizons)))

    def forward(self, x, ctx):
        z = self.levels(x[:, None])
        z = torch.cat([self.inc3(z), self.inc5(z), self.pool(z)], 1)[..., 0].transpose(1, 2)
        z = self.lstm(z)[0][:, -1]
        return self.head(torch.cat([z, ctx[:, :self.n_ctx]], 1)).unflatten(-1, (-1, 3))


class Linear(nn.Module):
    """Multinomial logistic regression on 15 hand-made numbers."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = nn.BatchNorm1d(15)
        self.out = nn.Linear(15, 3 * len(cfg.horizons))

    def forward(self, x, ctx):
        ask, bid = x[:, :, 0::4], x[:, :, 2::4]
        asz, bsz = x[:, -1, 1::4], x[:, -1, 3::4]
        mid = (ask[:, :, 0] + bid[:, :, 0]) / 2
        f = [asz[:, 0] - bsz[:, 0], asz[:, :5].mean(1) - bsz[:, :5].mean(1), asz.mean(1) - bsz.mean(1),
             ask[:, -1, 0] - bid[:, -1, 0]] + [mid[:, -1] - mid[:, -1 - k] for k in (5, 10, 50, 99)]
        return self.out(self.norm(torch.cat([torch.stack(f, 1), ctx], 1))).unflatten(-1, (-1, 3))


class Transformer(nn.Module):
    """One token per book snapshot plus one for the context; the context token reads out the answer."""

    amp = True  # half precision on a GPU

    def __init__(self, cfg: Config, flow: bool = False):
        super().__init__()
        d = cfg.tf_dim
        self.embed, self.ctx_embed = nn.Linear((45 if flow else 40) + 4 * cfg.futures, d), nn.Linear(len(CONTEXT) + 2 * cfg.fair, d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.window + 1, d))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.tf_heads, cfg.tf_ff, cfg.tf_dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.tf_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3 * len(cfg.horizons))

    def forward(self, x, ctx):
        z = torch.cat([self.embed(x), self.ctx_embed(ctx)[:, None]], 1) + self.pos
        return self.out(self.norm(self.encoder(z)[:, -1])).unflatten(-1, (-1, 3))


def build(name: str, cfg: Config) -> nn.Module:
    return {"transformer": lambda: Transformer(cfg), "flow": lambda: Transformer(cfg, True), "book": lambda: DeepLOB(cfg, False), "context": lambda: DeepLOB(cfg, True), "linear": lambda: Linear(cfg)}[name]()

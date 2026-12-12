"""Train image-level class presence using only the official VOC training masks."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment import SEED, arrays, write_json
from voc_data import ROOT


class PresenceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(384, 96, 1), nn.GELU(), nn.Conv2d(96, 20, 1))
        self.global_head = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128), nn.GELU(),
                                         nn.Dropout(.2), nn.Linear(128, 20))

    def forward(self, last):
        support = self.local(last).flatten(2)
        peaks = support.topk(max(1, support.shape[-1]//64), dim=2).values.mean(2)
        tokens = last.float().flatten(2)
        summary = torch.cat([tokens.mean(2), tokens.std(2, unbiased=False)], 1)
        return self.global_head(summary) + peaks

    def condition(self, logits, last):
        # Multiply each foreground class's unnormalized probability by its presence prior.
        correction = F.logsigmoid(self(last).float()).clamp(min=-5.)
        return logits.float() + F.pad(correction, (1, 0))[:, :, None, None]


def fit(x, y, indices):
    torch.manual_seed(SEED)
    model = PresenceHead().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=.01, fused=True)
    rng = np.random.default_rng(SEED)
    for epoch in range(20):
        opt.param_groups[0]["lr"] = 4e-4 * (1-.9*epoch/19)
        for idx in np.array_split(rng.permutation(indices), int(np.ceil(len(indices)/32))):
            with torch.autocast("cuda", torch.bfloat16):
                scores = model(x[idx].float())
                loss = F.binary_cross_entropy_with_logits(scores, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


def run():
    levels, labels = arrays("train", "base")
    x = torch.from_numpy(levels[:, 0].copy()).cuda()
    targets = np.stack([np.bincount(mask.ravel(), minlength=256)[1:21] > 0 for mask in labels])
    y = torch.from_numpy(targets.astype(np.float32)).cuda()
    order = np.random.default_rng(SEED).permutation(len(y))
    train, heldout = order[244:], order[:244]
    model = fit(x, y, train)
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        scores = torch.cat([model(x[idx].float()) for idx in np.array_split(heldout, 8)]).float().cpu().numpy()
    actual = np.take_along_axis(targets[heldout], np.argsort(-scores, axis=0), axis=0)
    precision = actual.cumsum(0) / np.arange(1, len(actual)+1)[:, None]
    ap = (precision * actual).sum(0) / actual.sum(0)
    model = fit(x, y, order)
    folder = ROOT / "runs/presence"
    folder.mkdir(exist_ok=True)
    torch.save(model.state_dict(), folder / "presence.pt")
    write_json(folder / "config.json", dict(train_images=len(y), diagnostic_fit=len(train),
               diagnostic_holdout=len(heldout), diagnostic_mAP=100*ap.mean(), epochs=20,
               prior_min_log=-5, params=sum(p.numel() for p in model.parameters())))
    print("training-split held-out presence mAP", 100*ap.mean(), flush=True)


if __name__ == "__main__":
    run()

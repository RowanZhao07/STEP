"""PSPNet on ViT-S/16, with an explicit split between frozen prefix and tunable tail."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from step.models.segmentor import SegmentationHead, edge_band, resize
from step.voc import LAYERS, SHA, encoder


class StepModel(nn.Module):
    def __init__(self, arch, depth=4, size=640, gate="shared"):
        super().__init__()
        if depth != 4 or size != 640:
            raise ValueError((depth, size))
        self.size, self.arch, self.depth = size, arch, depth
        if arch != "query" and gate != "shared":
            raise ValueError("Gate ablations use STEP-C only")
        self.gate = gate
        self.vit = encoder()
        self.start = len(self.vit.blocks) - depth
        self.early = [] if arch == "base" else LAYERS[:-1]
        # Keep the original normalization for intermediate features. Only the final
        # normalized grid uses the tuned LayerNorm. This makes prefix caching exact.
        self.early_norm = deepcopy(self.vit.norm).requires_grad_(False)
        if depth:
            self.vit.blocks[self.start :].requires_grad_(True)
            self.vit.norm.requires_grad_(True)
        if arch == "base":
            self.head = SegmentationHead()
        else:
            from step.models.query_head import QueryPSP

            self.head = QueryPSP(arch, gate)
        self.head.cuda().to(memory_format=torch.channels_last)
        self.side = size // 16
        self.rope = self.vit.rope_embed(H=self.side, W=self.side)

    def train(self, mode=True):
        super().train(mode)
        self.vit.eval()
        if mode and self.depth:
            self.vit.blocks[self.start :].train()
            self.vit.norm.train()
        return self

    def grid(self, x, last=False):
        norm = self.vit.norm if last else self.early_norm
        x = norm(x)[:, 1 + self.vit.n_storage_tokens :]
        return x.transpose(1, 2).reshape(len(x), 384, self.side, self.side).half()

    def prefix(self, rgb):
        tokens, hw = self.vit.prepare_tokens_with_masks(rgb)
        if hw != (self.side, self.side):
            raise ValueError(hw)
        maps = []
        for i in range(self.start):
            tokens = self.vit.blocks[i](tokens, self.rope)
            if i in self.early:
                maps.append(self.grid(tokens))
        return tokens, *maps

    def finish(self, frozen, rgb):
        x, *maps = frozen
        for i in range(self.start, len(self.vit.blocks)):
            x = self.vit.blocks[i](x, self.rope)
            if i in self.early:
                maps.append(self.grid(x))
        maps.append(self.grid(x, True))
        layers = torch.stack(maps, dim=1)
        if self.arch == "base":
            return self.head(layers)
        return self.head(layers, rgb)

    def forward(self, rgb):
        return self.finish(self.prefix(rgb), rgb)

    def export(self):
        return dict(
            arch=self.arch,
            gate=self.gate,
            depth=self.depth,
            size=self.size,
            backbone_sha256=SHA,
            head=self.head.state_dict(),
            norm=self.vit.norm.state_dict(),
            blocks={str(i): self.vit.blocks[i].state_dict() for i in range(self.start, 12)},
        )

    @torch.no_grad()
    def restore(self, data):
        if (
            data["backbone_sha256"] != SHA
            or data.get("gate", "shared") != self.gate
            or data.get("stem") is not None
            or (data["depth"], data["arch"], data["size"]) != (self.depth, self.arch, self.size)
        ):
            raise ValueError("Backbone or head configuration mismatch")
        if set(data["blocks"]) != {str(i) for i in range(12 - data["depth"], 12)}:
            raise ValueError("Incomplete block state")
        for i, state in data["blocks"].items():
            self.vit.blocks[int(i)].load_state_dict(state)
        self.vit.norm.load_state_dict(data["norm"])
        self.head.load_state_dict(data["head"])


def criterion(logits, edge, y, dice_weight, edge_weight, stride):
    """Subsample the training targets. Validation scores every non-void pixel."""
    target = y[:, stride // 2 :: stride, stride // 2 :: stride].long()
    scores = resize(logits.float(), target.shape[-2:])
    ce = F.cross_entropy(scores, target, ignore_index=255, reduction="sum")
    loss = ce / (target != 255).sum().clamp_min(1)
    if dice_weight:
        # Scatter directly into the score dtype to limit peak memory.
        valid = (target != 255).unsqueeze(1)
        truth = torch.zeros_like(scores).scatter_(1, target.clamp_max(20).unsqueeze(1), 1.0) * valid
        probs = scores.softmax(1) * valid
        counts = truth.sum((0, 2, 3))[1:]
        overlap = (probs * truth).sum((0, 2, 3))[1:]
        denom = counts + probs.sum((0, 2, 3))[1:]
        dice = (2 * overlap + 1.0e-6) / (denom + 1.0e-6)
        present = counts > 0
        loss = loss + dice_weight * ((1 - dice) * present).sum() / present.sum().clamp_min(1)
    if edge is not None and edge_weight:
        small = y[:, 2::4, 2::4]
        valid = small != 255
        band = edge_band(small, 2).float()
        pos = ((valid.sum() - band.sum()) / band.sum().clamp_min(1)).clamp(1, 20)
        if edge.ndim == 4:
            # Two independently predicted maps receive the same target. Keep the
            # total BCE weight equal to the shared-head experiment.
            band = band[:, None].expand_as(edge)
            valid = valid[:, None].expand_as(edge)
        bce = F.binary_cross_entropy_with_logits(edge.float(), band, pos_weight=pos, reduction="none")
        loss = loss + edge_weight * (bce * valid).sum() / valid.sum().clamp_min(1)
    return loss

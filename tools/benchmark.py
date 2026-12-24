"""Time uncached single-image inference using CUDA events, excluding I/O."""

import argparse
from pathlib import Path

import numpy as np
import torch
from step.inference import forward_full, load_model
from step.io import digest, write_json
from step.paths import RUNS


@torch.inference_mode()
def benchmark(model, x, warmup, repetitions):
    def step():
        scores = forward_full(model, x)
        return scores.argmax(1).byte()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    boundaries = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions + 1)]
    boundaries[0].record()
    for event in boundaries[1:]:
        step()
        event.record()
    torch.cuda.synchronize()
    milliseconds = np.array([a.elapsed_time(b) for a, b in zip(boundaries, boundaries[1:])])
    return dict(
        median_ms=float(np.median(milliseconds)),
        p95_ms=float(np.percentile(milliseconds, 95)),
        mean_ms=float(milliseconds.mean()),
        images_per_second=1000 / float(milliseconds.mean()),
        warm_MiB=baseline / (2**20),
        peak_MiB=torch.cuda.max_memory_allocated() / (2**20),
    )


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    x = torch.randn(1, 3, 640, 640, device="cuda").contiguous(memory_format=torch.channels_last)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        precision="fp16 autocast",
        warmup=args.warmup,
        repetitions=args.repetitions,
        input="1x3x640x640 normalized synthetic tensor on GPU",
        output="640x640 CUDA uint8 argmax",
        prefix_cache=False,
        tta=False,
        measures={},
    )
    for path in args.checkpoints:
        model, cfg, epoch, _ = load_model(path)
        if model.size != 640 or cfg["smoke"]:
            raise ValueError(path)
        name = cfg["name"]
        if name in report["measures"]:
            raise ValueError(f"Duplicate trajectory {name}")
        record = dict(epoch=epoch, sha256=digest(path), tunable=cfg["params"], head=cfg["head_params"])
        record["raw"] = benchmark(model, x, args.warmup, args.repetitions)
        print(name, record["raw"], flush=True)
        report["measures"][name] = record
        del model
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=RUNS / "latency.json")
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--repetitions", type=int, default=150)
    args = p.parse_args()
    if args.repetitions < 2 or args.warmup < 1:
        p.error("Use at least one warmup and two measured passes")
    run(args)

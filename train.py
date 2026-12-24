"""Run named VOC experiments sequentially on one GPU, skipping completed work."""

import argparse
import hashlib
import json
import subprocess
import sys

from step.paths import ROOT, RUN_ROOT, RUNS
from step.presets import MODELS


def execute(command, args, logfile):
    log = RUN_ROOT / "logs" / logfile
    log.parent.mkdir(exist_ok=True, parents=True)
    cmd = [sys.executable, "-B", "-u", *command, *map(str, args)]
    print(" ".join(cmd), flush=True)
    with log.open("a", encoding="utf-8") as dest:
        result = subprocess.run(cmd, cwd=ROOT, stdout=dest, stderr=subprocess.STDOUT)
    tail = log.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(tail[-15 if result.returncode else -4 :]), flush=True)
    result.check_returncode()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluated(checkpoint, masks=False):
    """Reuse an evaluation only when its checkpoint and requested outputs match."""
    out = checkpoint.parent / f"eval_{checkpoint.stem}"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = out / "raw.json"
    if not report.exists() or not (out / "raw_counts.npz").is_file():
        return False
    info = read(report)
    if info["checkpoint_sha256"] != sha or "native" not in info:
        return False
    if masks and len(list((out / "masks_raw").glob("*.png"))) != info["images"]:
        return False
    return True


def run(args):
    for name in args.names:
        folder = RUNS / "experiments" / name
        if (folder / "pause").exists():
            print(f"{name} paused")
            return

        def complete():
            if not (folder / "history.json").is_file():
                return False
            history = read(folder / "history.json")
            return (folder / "best.pt").is_file() and len(history) == read(folder / "config.json")["epochs"]

        if not complete():
            execute(["-m", "step.train"], [name, "--resume"], name + ".log")
        if not complete():
            print(f"{name} paused before completing all epochs")
            return
        print(name, "complete", read(folder / "best.json")["mIoU"], flush=True)
        if args.evaluate:
            checkpoint = folder / "best.pt"
            if evaluated(checkpoint, args.masks):
                print(name, "evaluation already current")
                continue
            flags = ["--save-masks"] if args.masks else []
            execute(["evaluate.py"], [checkpoint, *flags], name + "_eval.log")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "names",
        choices=list(MODELS),
        nargs="+",
        help="DINOv3 + PSPNet (psp4), STEP-C (query4) or STEP-ZC (no_coord4)",
    )
    p.add_argument("--evaluate", action="store_true", help="Evaluate the best validation checkpoint")
    p.add_argument("--masks", action="store_true", help="Save native-size masks with --evaluate")
    run(p.parse_args())

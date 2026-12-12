"""Fetch the exact upstream source used for these experiments, leaving existing checkouts untouched."""
import subprocess
from pathlib import Path

URL = "https://github.com/slowroedeer/dinov3-pspnet.git"
REVISION = "55e49d9d49f3933c94578687ba29cbd698f16859"
DEST = Path(__file__).resolve().parent / "dinov3-pspnet"


def main():
    if not DEST.exists():
        subprocess.run(["git", "clone", "--no-checkout", URL, str(DEST)], check=True)
        subprocess.run(["git", "-C", str(DEST), "checkout", "--detach", REVISION], check=True)
    head = subprocess.check_output(["git", "-C", str(DEST), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise SystemExit(f"Found {head} at {DEST}. The experiments require {REVISION}.")
    source_files = ["models.py", "dinov3/dinov3/hub/backbones.py"]
    if any(not (DEST / f).is_file() for f in source_files):
        raise SystemExit(f"Incomplete source checkout: {DEST}")
    print(f"DINOv3 and PSPNet sources ready at {DEST} ({head})")


if __name__ == "__main__":
    main()

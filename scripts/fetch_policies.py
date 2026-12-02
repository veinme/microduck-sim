"""Download the pinned Pollen policy, verify both ONNX files, and cache the Happy actor."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


POLICIES = Path(__file__).resolve().parents[1] / "policies"
HAPPY_ACTOR = "IsaacContrib-Velocity-Flat-MicroDuck_newtonmjwarp_none_rsl_rl.pt"
ISAAC_ASSET_ROOT = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.2/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl"
)


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(url: str, target: Path, expected: str) -> None:
    if target.is_file() and sha256(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        downloaded = Path(directory) / target.name
        with downloaded.open("wb") as temporary, urlopen(url, timeout=60) as response:
            while chunk := response.read(256 * 1024):
                temporary.write(chunk)
        if sha256(downloaded) != expected:
            raise ValueError(f"SHA-256 mismatch for {target.name}")
        downloaded.replace(target)


def main() -> None:
    entries = json.loads((POLICIES / "locomotion.json").read_text(encoding="utf-8-sig"))
    for entry in entries:
        path = POLICIES / entry["local_file"]
        if "repository" in entry:
            url = f"https://huggingface.co/{entry['repository']}/resolve/{entry['revision']}/{entry['source_file']}"
            fetch(url, path, entry["sha256"])
        elif sha256(path) != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        print(f"Verified {path.name}", flush=True)
    checkpoint = json.loads((POLICIES / "happy-checkpoint.json").read_text(encoding="utf-8"))
    cached = next(Path(".pretrained_checkpoints/rsl_rl").rglob(HAPPY_ACTOR), None)
    target = cached or Path(".pretrained_checkpoints/rsl_rl") / HAPPY_ACTOR
    fetch(f"{ISAAC_ASSET_ROOT}/{HAPPY_ACTOR}", target, checkpoint["sha256"])
    print(f"Verified {HAPPY_ACTOR}", flush=True)


if __name__ == "__main__":
    main()

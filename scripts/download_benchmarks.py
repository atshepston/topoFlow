"""Download only the pinned public benchmark files used by the experiments."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "Coding-AF-train.jsonl": (
        "https://huggingface.co/datasets/YuanshuoZhang/FLORA-Bench/resolve/"
        "5551f248f2d9fc66fc9a65dde0ddd6fa6cb42160/Coding-AF/train.jsonl",
        "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866",
    ),
    "sanitized-mbpp.json": (
        "https://raw.githubusercontent.com/google-research/google-research/"
        "f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json",
        "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9",
    ),
}


def main():
    directory = ROOT / "data/raw"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, checksum) in FILES.items():
        path = directory / name
        if not path.exists():
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Download checksum mismatch: {name}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Cached dataset checksum mismatch: {name}")
        print(name, "verified", flush=True)
    source, checksum = FILES["sanitized-mbpp.json"]
    (directory / "mbpp-provenance.json").write_text(
        json.dumps(
            {
                "source": source,
                "revision": "f82046ba5aabbbb427dbfd38a254d26bff08b533",
                "sha256": checksum,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

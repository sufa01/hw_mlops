
"""Download and verify the MobileNetV3 Small ONNX artifact from Hugging Face."""

import hashlib
import os
import urllib.request
from pathlib import Path

MODEL_URL = os.getenv(
    "MODEL_URL",
    "https://huggingface.co/onnx-community/mobilenetv3_small_100.lamb_in1k/resolve/main/onnx/model.onnx",
)

MODEL_SHA256 = os.getenv(
    "MODEL_SHA256",
    "d36eea8c3298d339c232581dff18beed6651eacd607d0a531b7bdb100f8dc713",
)

OUT = Path(
    os.getenv("MODEL_PATH", "/models/mobilenetv3_small.onnx")
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    if OUT.exists() and sha256(OUT) == MODEL_SHA256:
        print(f"Verified cached model: {OUT}")
        return

    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "dz1-mobilenetv3"},
    )

    temporary = OUT.with_suffix(".download")
    print(f"Downloading {MODEL_URL}")

    with urllib.request.urlopen(request, timeout=180) as response:
        with temporary.open("wb") as target:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)

    actual = sha256(temporary)

    if MODEL_SHA256 and actual != MODEL_SHA256:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch: expected {MODEL_SHA256}, got {actual}"
        )

    temporary.replace(OUT)

    print(
        f"Saved and verified {OUT} "
        f"({OUT.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()


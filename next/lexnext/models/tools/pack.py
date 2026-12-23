# SPDX-License-Identifier: MIT
"""Write ``model.json`` for a folder of model files.

    python -m lexnext.models.tools.pack FOLDER --id NAME --version 1.0.0 \
        --max-tokens 1024 --licence MIT --base jhu-clsp/ettin-encoder-32m \
        --labels verbs=none,obligation,prohibition

The roles are the file names without their endings: ``encoder.onnx`` is
``encoder``. Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from lexnext.models.manifest import FORMAT, MANIFEST, Manifest, read_manifest
from lexnext.models.onnxfile import check_onnx


def write_manifest(
    folder: Path,
    *,
    name: str,
    version: str,
    max_tokens: int,
    licence: str,
    base: str,
    labels: dict[str, list[str]],
) -> Manifest:
    """Describe every ``.onnx`` file and the tokenizer in ``folder``, and read it back."""
    files = {}
    for path in sorted([*folder.glob("*.onnx"), folder / "tokenizer.json"]):
        data = path.read_bytes()
        if path.suffix == ".onnx":
            check_onnx(data, path.name)
        digest = hashlib.sha256(data).hexdigest()
        files[path.stem] = {"path": path.name, "sha256": digest, "bytes": len(data)}
    description = {
        "format": FORMAT,
        "id": name,
        "version": version,
        "licence": licence,
        "base": base,
        "max_tokens": max_tokens,
        "labels": labels,
        "files": files,
    }
    text = json.dumps(description, indent=2, ensure_ascii=False) + "\n"
    (folder / MANIFEST).write_text(text, encoding="utf-8")
    return read_manifest(folder)


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Write model.json for a folder of model files.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--id", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--licence", required=True)
    parser.add_argument("--base", default="")
    parser.add_argument("--labels", nargs="*", default=[], metavar="OUTPUT=A,B,C")
    args = parser.parse_args()
    pairs = (item.split("=", 1) for item in args.labels)
    manifest = write_manifest(
        args.folder,
        name=args.id,
        version=args.version,
        max_tokens=args.max_tokens,
        licence=args.licence,
        base=args.base,
        labels={output: names.split(",") for output, names in pairs},
    )
    size = sum(f.size for f in manifest.files.values())
    print(f"{manifest.id} {manifest.version}: {len(manifest.files)} files, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

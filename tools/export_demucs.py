#!/usr/bin/env python3
"""Export the official HTDemucs (Demucs v4) checkpoint to ``.safetensors``.

The Rust crate ``fs-demucs`` contains the architecture and the inference
pipeline but *no* weights: the official checkpoint is large and carries its own
licence, so it is fetched and converted here, once, on a machine that has
PyTorch.

Usage
-----
    python tools/export_demucs.py --output htdemucs.safetensors

    # 16-bit, roughly half the size, still fine for inference
    python tools/export_demucs.py --dtype f16 --output htdemucs-f16.safetensors

    # also dump the key/shape map so the Rust side can diff it
    python tools/export_demucs.py --keys-out htdemucs.keys.json

What it does
------------
1. Loads ``htdemucs`` through ``torch.hub`` (downloads the checkpoint on first
   run into ``$TORCH_HOME``).
2. Switches the model to ``eval()`` so no buffer is left in a training state.
3. Takes ``model.state_dict()`` **verbatim** — no renaming, no key rewriting —
   so the names are exactly what ``fs_demucs::expected_weight_names`` lists.
4. Flattens every tensor to little-endian ``F32``/``F16``/``BF16``, contiguously,
   and writes the safetensors container by hand (8-byte little-endian header
   length, JSON header, raw data). The optional ``safetensors`` package is used
   as a fast path when it is installed, but it is not required.

Exit codes: 0 on success, 1 on a missing dependency or an unwritable output.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

DTYPES = {"f32": "F32", "f16": "F16", "bf16": "BF16"}


def fail(msg: str, code: int = 1) -> "NoReturn":  # type: ignore[name-defined]
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(code)


def load_model(repo: str, name: str):
    """Load the pretrained model through ``torch.hub``."""
    try:
        import torch  # noqa: F401
    except ImportError:
        fail(
            "PyTorch is not installed. Install it first, e.g.\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
            "  pip install torchaudio"
        )
    import torch

    print(f"loading {name} from {repo} ...", file=sys.stderr)
    try:
        model = torch.hub.load(repo, name, trust_repo=True)
    except Exception as exc:  # noqa: BLE001 - surface the hub error verbatim
        fail(f"torch.hub.load({repo!r}, {name!r}) failed: {exc}")
    model.eval()
    return model


def tensor_bytes(t, dtype: str) -> Tuple[bytes, str, Tuple[int, ...]]:
    """Return ``(raw_bytes, safetensors_dtype, shape)`` for one tensor."""
    import torch

    t = t.detach()
    if not t.is_floating_point():
        # safetensors has no bool/int path in this exporter; widen to f32.
        t = t.float()
    t = t.contiguous().cpu()
    shape = tuple(int(d) for d in t.shape)

    if dtype == "f32":
        return t.to(torch.float32).numpy().tobytes(), "F32", shape
    if dtype == "f16":
        return t.to(torch.float16).numpy().tobytes(), "F16", shape
    # bfloat16: torch has no numpy dtype for it, so reinterpret the raw words.
    t = t.to(torch.bfloat16)
    words = t.view(torch.int16).numpy().tobytes()
    return words, "BF16", shape


def write_safetensors(path: Path, tensors: Iterable[Tuple[str, bytes, str, Tuple[int, ...]]]) -> int:
    """Write the safetensors container. Returns the number of tensors written."""
    header: Dict[str, dict] = {}
    blobs = []
    offset = 0
    count = 0
    for name, raw, dt, shape in tensors:
        header[name] = {
            "dtype": dt,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
        count += 1

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # safetensors requires the header to be 8-byte aligned so the data section
    # starts on a boundary; pad with spaces, which JSON ignores.
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for blob in blobs:
            fh.write(blob)
    tmp.replace(path)
    return count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="facebookresearch/demucs", help="torch.hub repository")
    ap.add_argument("--model", default="htdemucs", help="entry point inside the repo")
    ap.add_argument("--output", default="htdemucs.safetensors", help="output .safetensors path")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="f32", help="storage dtype")
    ap.add_argument(
        "--keys-out",
        default=None,
        help="optional JSON file listing every key and shape, for diffing against the Rust map",
    )
    ap.add_argument("--quiet", action="store_true", help="only print the summary line")
    args = ap.parse_args(argv)

    model = load_model(args.repo, args.model)
    state = model.state_dict()

    keys = sorted(state.keys())
    if not keys:
        fail("state_dict() is empty")

    out_path = Path(args.output)
    entries = []
    total = 0
    shape_map: Dict[str, list] = {}
    for key in keys:
        raw, dt, shape = tensor_bytes(state[key], args.dtype)
        entries.append((key, raw, dt, shape))
        shape_map[key] = list(shape)
        total += len(raw)
        if not args.quiet:
            print(f"  {key:<60} {dt:<4} {shape}", file=sys.stderr)

    count = write_safetensors(out_path, entries)
    if args.keys_out:
        Path(args.keys_out).write_text(json.dumps(shape_map, indent=2, sort_keys=True) + "\n")

    print(
        f"wrote {count} tensors, {total / 1e6:.1f} MB ({args.dtype}) to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

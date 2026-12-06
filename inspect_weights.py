#!/usr/bin/env python3
"""Compare a suspect model against its base model: which tensors moved?

Usage: python3 inspect_weights.py <base_hf_dir> <suspect_dir>

Limit: you can prove that weights changed, never prove that no hidden
trigger exists.
"""
import glob
import os
import sys

from safetensors.torch import load_file


def load_all(directory):
    tensors = {}
    for path in glob.glob(os.path.join(directory, "*.safetensors")):
        tensors.update(load_file(path))
    return tensors


def main():
    base_dir, suspect_dir = sys.argv[1], sys.argv[2]
    base, suspect = load_all(base_dir), load_all(suspect_dir)
    print(f"base: {len(base)} tensors | suspect: {len(suspect)} tensors")

    added = set(suspect) - set(base)
    removed = set(base) - set(suspect)
    if added:
        print("ADDED tensors:", sorted(added)[:10])
    if removed:
        print("REMOVED tensors:", sorted(removed)[:10])

    rows = []
    for name in sorted(set(base) & set(suspect)):
        b, s = base[name].float(), suspect[name].float()
        if b.shape != s.shape:
            print(f"shape mismatch: {name} {tuple(b.shape)} -> {tuple(s.shape)}")
            continue
        delta = (s - b).norm().item()
        if delta > 0:
            rows.append((delta / (b.norm().item() + 1e-9), name, delta))
    rows.sort(reverse=True)

    changed = [r for r in rows if r[0] > 1e-6]
    print(f"modified tensors: {len(changed)} / {len(base)}")
    for rel, name, delta in rows[:8]:
        print(f"  {name:55s} delta={delta:8.3f}  relative={rel:6.3f}")

    families = {}
    for rel, name, delta in changed:
        parts = name.split(".")
        family = parts[3] if name.startswith("model.layers") and len(parts) > 3 else ".".join(parts[:-1])
        families[family] = families.get(family, 0.0) + delta
    print("modified families:", ", ".join(sorted(families)))


if __name__ == "__main__":
    main()

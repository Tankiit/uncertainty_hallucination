"""
check_cache_schema.py — settle Decision 3 in one command.

Probes a deferral-cache file (.pt) and reports whether it stores RAW per-layer
hidden states (A6 can run) or already-POOLED h (A6 -> future work). Makes no
assumption about exact key names — it inspects what's actually there.

Usage (locally, where torch + the cache live; NOT in the planning container):
    python check_cache_schema.py outputs/llama3_8b/halueval_qa/hidden_states.pt

Or point it at the Modal volume mount:
    python check_cache_schema.py /vol/deferral-llm-extract-v1/.../hidden_states.pt

What it decides:
  - tensor with a layer axis (ndim >= 3, one dim ~= n_layers like 32/33) -> RAW
  - tensor shaped (N, d) with d a hidden size (e.g. 4096) and no layer axis -> POOLED
  - prints the verdict + the A6 consequence.
"""
import sys

try:
    import torch
except ImportError:
    sys.exit("torch not importable — run this where the cache/env lives, not in the planning sandbox.")

# common hidden sizes / layer counts for the three models in the matrix
HIDDEN_SIZES = {4096, 3584, 5120, 768, 1024, 2048}          # llama/mistral/qwen-ish + small
LAYER_COUNTS = set(range(24, 49))                            # 7-8B models ~ 28-48 layers (+embed)


def describe(obj, prefix="", depth=0):
    """Recursively print structure of a loaded checkpoint (dict / tensor / list)."""
    pad = "  " * depth
    if isinstance(obj, dict):
        print(f"{pad}{prefix}dict with {len(obj)} keys:")
        for k, v in obj.items():
            describe(v, prefix=f"[{k!r}] ", depth=depth + 1)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{prefix}{type(obj).__name__} len={len(obj)}")
        if obj:
            describe(obj[0], prefix="elem0 ", depth=depth + 1)
    elif torch.is_tensor(obj):
        print(f"{pad}{prefix}tensor shape={tuple(obj.shape)} dtype={obj.dtype}")
    else:
        print(f"{pad}{prefix}{type(obj).__name__}: {repr(obj)[:60]}")


def classify_tensor(name, shape):
    """Return ('RAW'|'POOLED'|'UNKNOWN', reason) for an h-like tensor."""
    nd = len(shape)
    has_layer_axis = any(d in LAYER_COUNTS for d in shape)
    has_hidden_axis = any(d in HIDDEN_SIZES for d in shape)
    if nd >= 3 and has_layer_axis:
        return "RAW", f"{name} shape={shape}: has a layer-like axis ({[d for d in shape if d in LAYER_COUNTS]}) -> raw per-layer states present"
    if nd == 2 and has_hidden_axis:
        return "POOLED", f"{name} shape={shape}: (N, d) with d a hidden size, no layer axis -> already pooled"
    if nd == 3 and not has_layer_axis and has_hidden_axis:
        return "POOLED", f"{name} shape={shape}: looks like (N, tokens, d) or (N, k, d); no layer axis -> pooled/per-token, not per-layer"
    return "UNKNOWN", f"{name} shape={shape}: can't classify automatically — inspect by hand"


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python check_cache_schema.py <path-to-cache.pt>")
    path = sys.argv[1]
    print(f"[load] {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)

    print("\n=== STRUCTURE ===")
    describe(obj)

    # gather h-like tensors (keys containing 'h' / 'hidden' / 'state', or top-level tensors)
    print("\n=== h-LIKE TENSOR CLASSIFICATION ===")
    candidates = []
    def collect(o, name):
        if torch.is_tensor(o):
            candidates.append((name, tuple(o.shape)))
        elif isinstance(o, dict):
            for k, v in o.items():
                collect(v, f"{name}.{k}" if name else str(k))
    collect(obj, "")

    h_like = [(n, s) for n, s in candidates
              if any(tok in n.lower() for tok in ("h_", "hidden", "state", "rep")) or len(s) >= 2]
    if not h_like:
        print("  no obvious h-like tensors found; see STRUCTURE above and classify by hand.")
        return

    verdicts = []
    for name, shape in h_like:
        v, reason = classify_tensor(name, shape)
        verdicts.append(v)
        print(f"  [{v}] {reason}")

    print("\n=== DECISION 3 VERDICT ===")
    if "RAW" in verdicts:
        print("  RAW per-layer states present -> A6 (pooling robustness) CAN run.")
        print("  Action: pool last-4-mean for the frame; A6 sweeps last4/last/first.")
    elif "POOLED" in verdicts:
        print("  Only POOLED h present -> A6 CANNOT run as designed.")
        print("  Action: A6 -> Limitations/future work. Fix pooling at last-4-mean.")
        print("          Cluster the pooled h directly; the frame is fresh KMeans either way.")
    else:
        print("  Could not classify automatically. Inspect STRUCTURE above.")


if __name__ == "__main__":
    main()

"""Opt-in track option `"curve_terms": {"ahead": w, "ahead_raw": w, "residual_reg": m}`.

Sets the variant loss's per-term curve weights:
- `ahead`: weight of the full-curve BCE (default 0.5)
- `ahead_raw`: weight of the exponential-mixture-only BCE (default 0.5)
- `residual_reg`: multiplier on the residual magnitude (1e-4) and smoothness (1e-3) penalties (default 1.0)

When the option is absent, this module is never called and the defaults match existing behavior bit for bit.
"""

KEYS = {"ahead": "ahead_weight", "ahead_raw": "ahead_raw_weight", "residual_reg": "residual_reg_weight"}


def apply(model, spec):
    unknown = set(spec) - set(KEYS)
    if unknown or not all(hasattr(model, attr) for attr in KEYS.values()):
        raise ValueError(f"curve_terms needs the Expertium variant loss; unknown keys {sorted(unknown)}")
    for key, attr in KEYS.items():
        if key in spec:
            setattr(model, attr, float(spec[key]))
    return {key: getattr(model, attr) for key, attr in KEYS.items()}

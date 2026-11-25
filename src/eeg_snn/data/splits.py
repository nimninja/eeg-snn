"""Chronological, recording-level train/val/test splits (never split overlapping windows)."""

from __future__ import annotations

from .chbmit import record_number


def split_records(names: list[str], ranges: dict[str, tuple[int, int]]) -> dict[str, list[str]]:
    """Assign recordings to splits by inclusive recording-number ranges.

    ``names`` may be 'chb01_21' or 'chb01_21.edf'. Recordings outside every range are
    dropped. Ranges must not overlap, so no recording can leak across splits.
    """
    items = sorted(ranges.items(), key=lambda kv: kv[1][0])
    for (a_name, (a_lo, a_hi)), (b_name, (b_lo, _)) in zip(items, items[1:]):
        if b_lo <= a_hi:
            raise ValueError(f"split ranges overlap: {a_name}={a_lo}-{a_hi} and {b_name} starts at {b_lo}")
    out: dict[str, list[str]] = {k: [] for k in ranges}
    for name in sorted(names, key=record_number):
        stem = name[:-4] if name.endswith(".edf") else name
        n = record_number(stem)
        for split, (lo, hi) in ranges.items():
            if lo <= n <= hi:
                out[split].append(stem)
    return out


def assert_disjoint(splits: dict[str, list[str]]) -> None:
    seen: dict[str, str] = {}
    for split, names in splits.items():
        for n in names:
            if n in seen:
                raise AssertionError(f"LEAKAGE: recording {n} appears in both '{seen[n]}' and '{split}'")
            seen[n] = split

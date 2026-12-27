"""Exhaustive dart-count-aware X01 checkout solver."""

from __future__ import annotations

from functools import lru_cache

# Build the 62 legal scoring dart targets.
_ALL_TARGETS: dict[str, int] = {"BULL": 50, "25": 25}
for _n in range(1, 21):
    _ALL_TARGETS[str(_n)] = _n
    _ALL_TARGETS[f"D{_n}"] = _n * 2
    _ALL_TARGETS[f"T{_n}"] = _n * 3

_POINTS_TO_DOUBLE: dict[int, str] = {n * 2: f"D{n}" for n in range(1, 21)}
_POINTS_TO_DOUBLE[50] = "BULL"

_PREFERRED_DOUBLES: dict[int, int] = {
    40: 0,   # D20
    32: 1,   # D16
    36: 2,   # D18
    24: 3,   # D12
    16: 4,   # D8
    20: 5,   # D10
    8: 6,    # D4
    4: 7,    # D2
    2: 8,    # D1
    38: 9,   # D19
    34: 10,  # D17
    30: 11,  # D15
    28: 12,  # D14
    26: 13,  # D13
    22: 14,  # D11
    18: 15,  # D9
    14: 16,  # D7
    12: 17,  # D6
    10: 18,  # D5
    6: 19,   # D3
    50: 20,  # BULL (kept last as finish unless exact 50 or required)
}

_SETUP_RANK: dict[str, int] = {}
for _t, _val in _ALL_TARGETS.items():
    if _t in ("T20", "T19", "T18", "T17"):
        _SETUP_RANK[_t] = 0 + (20 - _val // 3)
    elif _t.startswith("T"):
        _SETUP_RANK[_t] = 10 + (20 - _val // 3)
    elif _t in ("20", "19", "18", "17", "16", "15", "14", "13", "12", "11", "10", "9", "8", "7", "6", "5", "4", "3", "2", "1"):
        _SETUP_RANK[_t] = 5 + (20 - _val) * 0.2
    elif _t == "25":
        _SETUP_RANK[_t] = 6
    elif _t == "BULL":
        _SETUP_RANK[_t] = 35
    else:  # Doubles used as setup
        _SETUP_RANK[_t] = 40 + (40 - _val)

_SETUP_ORDER: list[tuple[str, int]] = sorted(
    _ALL_TARGETS.items(),
    key=lambda kv: (_SETUP_RANK[kv[0]], -kv[1]),
)

_FINISH_DOUBLE_ORDER: list[tuple[str, int]] = [
    (_POINTS_TO_DOUBLE[pts], pts)
    for pts in sorted(_PREFERRED_DOUBLES, key=lambda p: _PREFERRED_DOUBLES[p])
]

_FINISH_STRAIGHT_ORDER: list[tuple[str, int]] = sorted(
    _ALL_TARGETS.items(),
    key=lambda kv: (0 if kv[0].startswith(("T", "20", "19", "18")) else 1, -kv[1]),
)

# Canonical overrides for classic preferred tour routes.
_PREFERRED_DOUBLE_ROUTES: dict[tuple[int, int], tuple[str, ...]] = {
    (170, 3): ("T20", "T20", "BULL"),
    (167, 3): ("T20", "T19", "BULL"),
    (164, 3): ("T20", "T18", "BULL"),
    (161, 3): ("T20", "T17", "BULL"),
    (160, 3): ("T20", "T20", "D20"),
    (121, 3): ("T20", "T11", "D14"),
    (100, 3): ("T20", "D20"),
    (100, 2): ("T20", "D20"),
    (50, 3): ("BULL",),
    (50, 2): ("BULL",),
    (50, 1): ("BULL",),
}


def code_to_points(code: str) -> int:
    """Return the point value for a canonical dart code (e.g. 'T20', 'BULL', 'MISS')."""
    norm = code.strip().upper()
    if norm == "MISS":
        return 0
    if norm not in _ALL_TARGETS:
        raise ValueError(f"Unknown dart code: {code!r}")
    return _ALL_TARGETS[norm]


@lru_cache(maxsize=1024)
def _solve_cached(remaining: int, darts_left: int, double_out: bool) -> tuple[str, ...] | None:
    if remaining <= 0 or darts_left <= 0:
        return None
    if double_out:
        if remaining < 2 or remaining > 170:
            return None
        override = _PREFERRED_DOUBLE_ROUTES.get((remaining, darts_left))
        if override is not None:
            return override
        # 1-dart finish
        if remaining in _POINTS_TO_DOUBLE:
            return (_POINTS_TO_DOUBLE[remaining],)
        if darts_left < 2:
            return None
        # 2-dart finish: minimize setup rank + preferred double rank
        best_2: tuple[float, tuple[str, str]] | None = None
        for d_code, d_pts in _FINISH_DOUBLE_ORDER:
            need = remaining - d_pts
            if need <= 0:
                continue
            for s_code, s_pts in _SETUP_ORDER:
                if s_pts == need:
                    score = _SETUP_RANK[s_code] + _PREFERRED_DOUBLES[d_pts] * 0.6
                    if best_2 is None or score < best_2[0]:
                        best_2 = (score, (s_code, d_code))
                    break
        if best_2 is not None:
            return best_2[1]
        if darts_left < 3:
            return None
        # 3-dart finish: prefer big treble first, then best 2-dart finish
        best_3: tuple[float, tuple[str, str, str]] | None = None
        for s1_code, s1_pts in _SETUP_ORDER:
            rem1 = remaining - s1_pts
            if rem1 < 2 or rem1 > 110:
                continue
            for d_code, d_pts in _FINISH_DOUBLE_ORDER:
                need = rem1 - d_pts
                if need <= 0:
                    continue
                for s2_code, s2_pts in _SETUP_ORDER:
                    if s2_pts == need:
                        score = (
                            _SETUP_RANK[s1_code] * 1.2
                            + _SETUP_RANK[s2_code]
                            + _PREFERRED_DOUBLES[d_pts] * 0.5
                        )
                        if best_3 is None or score < best_3[0]:
                            best_3 = (score, (s1_code, s2_code, d_code))
                        break
        return best_3[1] if best_3 is not None else None

    # Straight-out mode
    if remaining > darts_left * 60:
        return None
    for code, pts in _FINISH_STRAIGHT_ORDER:
        if pts == remaining:
            return (code,)
    if darts_left < 2:
        return None
    for c1, p1 in _FINISH_STRAIGHT_ORDER:
        need = remaining - p1
        if need <= 0:
            continue
        for c2, p2 in _FINISH_STRAIGHT_ORDER:
            if p2 == need:
                return (c1, c2)
    if darts_left < 3:
        return None
    for c1, p1 in _FINISH_STRAIGHT_ORDER:
        rem1 = remaining - p1
        if rem1 <= 0 or rem1 > 120:
            continue
        for c2, p2 in _FINISH_STRAIGHT_ORDER:
            need = rem1 - p2
            if need <= 0:
                continue
            for c3, p3 in _FINISH_STRAIGHT_ORDER:
                if p3 == need:
                    return (c1, c2, c3)
    return None


def suggest_checkout(remaining: int, darts_left: int = 3, double_out: bool = True) -> list[str] | None:
    """Return a recommended checkout list for (remaining, darts_left, double_out), or None."""
    if not isinstance(remaining, int) or not isinstance(darts_left, int):
        return None
    clamped_darts = max(0, min(3, darts_left))
    result = _solve_cached(remaining, clamped_darts, bool(double_out))
    return list(result) if result is not None else None

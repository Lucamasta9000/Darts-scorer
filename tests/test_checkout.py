from oche.checkout import code_to_points, suggest_checkout

ALL_TARGETS: dict[str, int] = {"BULL": 50, "25": 25}
for _n in range(1, 21):
    ALL_TARGETS[str(_n)] = _n
    ALL_TARGETS[f"D{_n}"] = _n * 2
    ALL_TARGETS[f"T{_n}"] = _n * 3

DOUBLES = {f"D{n}" for n in range(1, 21)} | {"BULL"}
NON_DOUBLE_BOGEYS = {159, 162, 163, 165, 166, 168, 169}
TWO_DART_DO_IMPOSSIBLE = {99, 102, 103, 105, 106, 108, 109} | set(range(111, 181))


def test_double_out_classic_finishes():
    assert suggest_checkout(170, 3, True) == ["T20", "T20", "BULL"]
    assert suggest_checkout(100, 3, True) == ["T20", "D20"]
    assert suggest_checkout(40, 3, True) == ["D20"]
    assert suggest_checkout(32, 3, True) == ["D16"]
    assert suggest_checkout(50, 3, True) == ["BULL"]
    r121 = suggest_checkout(121, 3, True)
    assert r121 is not None and len(r121) == 3 and sum(code_to_points(c) for c in r121) == 121
    assert r121[-1] in DOUBLES


def test_double_out_bogey_numbers_and_out_of_range_return_none():
    for rem in (1, 159, 162, 163, 165, 166, 168, 169, 171, 0, -5):
        assert suggest_checkout(rem, 3, True) is None


def test_double_out_two_dart_bull_finishes_when_two_darts_left():
    for rem in (101, 104, 107, 110):
        route = suggest_checkout(rem, 2, True)
        assert route is not None
        assert len(route) == 2
        assert route[-1] == "BULL"
        assert sum(code_to_points(c) for c in route) == rem
    assert suggest_checkout(99, 2, True) is None


def test_straight_out_routes_for_1_2_and_3_darts():
    assert suggest_checkout(180, 3, False) == ["T20", "T20", "T20"]
    assert suggest_checkout(120, 2, False) == ["T20", "T20"]
    assert suggest_checkout(19, 1, False) == ["19"]
    assert suggest_checkout(121, 2, False) is None
    assert suggest_checkout(61, 1, False) is None


def test_exhaustive_property_every_remaining_1_to_180_all_dart_counts_both_modes():
    double_values = {code_to_points(c) for c in DOUBLES}
    all_values = set(ALL_TARGETS.values())

    def mathematically_finishable(rem: int, darts: int, double_out: bool) -> bool:
        if rem <= 0:
            return False
        if double_out:
            if darts == 1:
                return rem in double_values
            if darts == 2:
                return any(rem - d in all_values or rem == d for d in double_values)
            return rem <= 170 and rem >= 2 and rem not in NON_DOUBLE_BOGEYS
        else:
            if darts == 1:
                return rem in all_values
            if darts == 2:
                return rem in all_values or any(rem - a in all_values for a in all_values)
            return (
                rem in all_values
                or any(rem - a in all_values for a in all_values)
                or any(rem - a - b in all_values for a in all_values for b in all_values)
            )

    for double_out in (True, False):
        for darts_left in (1, 2, 3):
            for rem in range(1, 181):
                route = suggest_checkout(rem, darts_left, double_out)
                expected_possible = mathematically_finishable(rem, darts_left, double_out)
                if expected_possible:
                    assert route is not None, f"Missing route for rem={rem}, darts={darts_left}, do={double_out}"
                    assert 1 <= len(route) <= darts_left
                    assert all(tok in ALL_TARGETS for tok in route), f"Illegal token in {route}"
                    assert sum(ALL_TARGETS[tok] for tok in route) == rem, f"Wrong sum for {route} != {rem}"
                    if double_out:
                        assert route[-1] in DOUBLES, f"Non-double out {route} for {rem}"
                else:
                    assert route is None, f"Unexpected route {route} for impossible rem={rem}, darts={darts_left}, do={double_out}"

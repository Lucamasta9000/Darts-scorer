from pathlib import Path

import pytest

from oche.game import (
    Game,
    load_game,
    parse_dart_input,
    save_game,
)


def test_parse_dart_input_normalizes_case_and_rejects_illegal_throws():
    bull = parse_dart_input(points=50, label="Bull")
    assert bull.segment == 25
    assert bull.multiplier == 2
    assert bull.points == 50
    assert bull.code == "BULL"
    assert bull.is_double is True

    bull2 = parse_dart_input(label="BULL")
    assert bull2.points == 50 and bull2.is_double is True

    outer = parse_dart_input(label="25")
    assert outer.segment == 25 and outer.multiplier == 1 and outer.points == 25 and outer.is_double is False

    miss = parse_dart_input(label="Miss")
    assert miss.segment == 0 and miss.multiplier == 0 and miss.points == 0 and miss.code == "MISS"

    t20 = parse_dart_input(segment=20, multiplier=3)
    assert t20.code == "T20" and t20.points == 60

    for bad_kwargs in (
        {"points": -5, "label": "-5"},
        {"points": 23, "label": "23"},
        {"points": 100, "label": "100"},
        {"label": "T25"},
        {"segment": 21, "multiplier": 1},
        {"segment": 25, "multiplier": 3},
        {"points": 40, "label": "20"},
    ):
        with pytest.raises(ValueError):
            parse_dart_input(**bad_kwargs)


def test_third_dart_enters_editable_review_state_and_pauses_camera():
    game = Game(["Luca", "Sam"], start_score=501, double_out=True)
    assert game.should_pause_camera() is False

    game.add_dart(parse_dart_input(label="T20", dart_id=1))
    game.add_dart(parse_dart_input(label="T20", dart_id=2))
    assert game.evaluate_current_turn()["status"] == "throwing"
    assert game.should_pause_camera() is False

    status = game.add_dart(parse_dart_input(label="T20", dart_id=3))
    assert status == "review"
    assert game.current_player_idx == 0  # does NOT auto-advance
    assert len(game.current_turn_darts) == 3
    assert game.should_pause_camera() is True
    assert game.state()["players"][0]["display_score"] == 321
    assert game.state()["players"][0]["score"] == 501


def test_double_out_leaving_one_busts_immediately_into_editable_review():
    game = Game(["Luca", "Sam"], start_score=21, double_out=True)
    status = game.add_dart(parse_dart_input(label="20", dart_id=1))
    assert status == "bust"
    assert game.should_pause_camera() is True
    assert game.state()["turn_status"] == "bust"
    assert game.state()["players"][0]["display_score"] == 21
    # Trying to throw another dart while busted is rejected
    with pytest.raises(ValueError):
        game.add_dart(parse_dart_input(label="1", dart_id=2))

    rec, _ = game.commit_turn()
    assert rec.busted is True
    assert rec.scored_points == 0
    assert game.players_score(0) == 21
    assert game.current_player_idx == 1
    assert game.should_pause_camera() is False


def test_correcting_bust_dart_recovers_to_throwing_and_unpauses_camera():
    game = Game(["Luca", "Sam"], start_score=21, double_out=True)
    game.add_dart(parse_dart_input(label="20", dart_id=1))
    assert game.should_pause_camera() is True

    ok = game.correct_dart(1, parse_dart_input(label="5"))
    assert ok is True
    assert game.evaluate_current_turn()["status"] == "throwing"
    assert game.should_pause_camera() is False
    assert game.state()["players"][0]["display_score"] == 16
    assert game.state()["checkout"] == ["D8"]


def test_correcting_non_double_zero_in_double_out_busts_and_checks_finishing_dart():
    game = Game(["Luca", "Sam"], start_score=40, double_out=True)
    game.add_dart(parse_dart_input(label="20", dart_id=1))
    game.add_dart(parse_dart_input(label="10", dart_id=2))
    # Edit dart 1 from 20 to D10 (20 pts) while dart 2 is still single 10 -> total 30, throwing
    assert game.correct_dart(1, parse_dart_input(label="D10")) is True
    assert game.evaluate_current_turn()["status"] == "throwing"
    # Now edit dart 2 to single 20 -> total 40, finishing dart is single 20 -> MUST bust (NOT win!)
    assert game.correct_dart(2, parse_dart_input(label="20")) is True
    assert game.evaluate_current_turn()["status"] == "bust"
    assert game.finished is False


def test_correcting_earlier_dart_into_win_truncates_trailing_darts():
    game = Game(["Luca", "Sam"], start_score=40, double_out=True)
    game.add_dart(parse_dart_input(label="10", dart_id=1))
    game.add_dart(parse_dart_input(label="5", dart_id=2))
    # Edit dart 1 to D20 -> wins immediately; trailing dart 2 is truncated!
    assert game.correct_dart(1, parse_dart_input(label="D20")) is True
    assert game.evaluate_current_turn()["status"] == "win"
    assert len(game.current_turn_darts) == 1
    assert game.current_turn_darts[0].code == "D20"


def test_delete_dart_removes_false_detection_and_re_evaluates():
    game = Game(["Luca", "Sam"], start_score=21, double_out=True)
    game.add_dart(parse_dart_input(label="20", dart_id=1))
    assert game.evaluate_current_turn()["status"] == "bust"

    assert game.delete_dart(1) is True
    assert game.current_turn_darts == []
    assert game.evaluate_current_turn()["status"] == "throwing"
    assert game.should_pause_camera() is False
    assert game.delete_dart(999) is False


def test_confirming_win_sets_finished_state_not_bust_and_records_winning_visit():
    game = Game(["Luca", "Sam"], start_score=40, double_out=True)
    assert game.add_dart(parse_dart_input(label="D20", dart_id=1)) == "win"
    assert game.finished is False
    assert game.should_pause_camera() is True

    rec, _ = game.commit_turn()
    assert rec.won is True
    assert game.finished is True
    assert game.winner_idx == 0
    assert game.should_pause_camera() is True
    st = game.state()
    assert st["finished"] is True
    assert st["winner_idx"] == 0
    assert st["winner"] == "Luca"
    assert st["turn_status"] == "finished"  # NEVER "bust"
    assert st["players"][0]["score"] == 0
    assert st["players"][0]["history"][0]["darts"] == ["D20"]
    assert st["players"][0]["history"][0]["won"] is True


def test_multi_turn_undo_restores_previous_player_exact_score_best_visit_and_reopens_finished_game():
    game = Game(["Luca", "Sam"], start_score=100, double_out=True)
    # Turn 1: Luca hits 60
    game.add_dart(parse_dart_input(label="T20", dart_id=1))
    game.add_dart(parse_dart_input(label="MISS", dart_id=2))
    game.add_dart(parse_dart_input(label="MISS", dart_id=3))
    game.commit_turn()

    # Turn 2: Sam hits 20
    game.add_dart(parse_dart_input(label="20", dart_id=4))
    game.commit_turn()

    # Turn 3: Luca checks out 40 on D20 and confirms win
    game.add_dart(parse_dart_input(label="D20", dart_id=5))
    game.commit_turn()
    assert game.finished is True

    # Undo 1: reopens leg to Luca's winning dart in review state
    res1 = game.undo()
    assert res1["ok"] is True
    assert game.finished is False
    assert game.current_player_idx == 0
    assert game.evaluate_current_turn()["status"] == "win"
    assert game.should_pause_camera() is True

    # Undo 2: removes D20
    game.undo()
    assert game.current_turn_darts == []

    # Undo 3: pops Sam's committed turn back into Sam's editable current_turn_darts
    game.undo()
    assert game.current_player_idx == 1
    assert [d.code for d in game.current_turn_darts] == ["20"]

    # Undo 4: removes Sam's 20
    game.undo()
    # Undo 5: pops Luca's 60 turn; best_visit resets cleanly to 0 before committing
    game.undo()
    assert game.current_player_idx == 0
    st = game.state()
    assert st["players"][0]["best_visit"] == 0
    assert st["players"][0]["score"] == 100
    assert [d.code for d in game.current_turn_darts] == ["T20", "MISS", "MISS"]


def test_commit_zero_dart_skipped_turn_and_undo_reverses_player_turn():
    game = Game(["Luca", "Sam"], start_score=501, double_out=True)
    rec, _ = game.commit_turn()
    assert rec.darts == []
    assert rec.scored_points == 0
    assert game.current_player_idx == 1

    res = game.undo()
    assert res["ok"] is True
    assert game.current_player_idx == 0
    assert game.current_turn_darts == []


def test_supports_1_to_8_players_and_duplicate_names_track_winner_by_index():
    names = ["Alex", "Alex", "Sam", "Jo", "Mo", "Bo", "Ed", "Lu"]
    game = Game(names, start_score=40, double_out=True)
    assert len(game.player_names) == 8
    game.commit_turn()  # skip Alex #0
    game.add_dart(parse_dart_input(label="D20", dart_id=1))
    game.commit_turn()
    st = game.state()
    assert st["winner_idx"] == 1
    assert st["players"][0]["won"] is False
    assert st["players"][1]["won"] is True


def test_game_persistence_save_reload_mid_review_and_corrupt_file_recovery(tmp_path: Path):
    path = tmp_path / "game_state.json"
    game = Game(["Luca", "Sam"], start_score=141, double_out=True)
    game.add_dart(parse_dart_input(label="T20", dart_id=1, px=320.0, py=137.0, snap_w=640, snap_h=480))
    game.add_dart(parse_dart_input(label="T19", dart_id=2))
    game.add_dart(parse_dart_input(label="D12", dart_id=3))
    save_game(game, path)

    loaded = load_game(path)
    assert loaded is not None
    assert loaded.evaluate_current_turn()["status"] == "win"
    assert loaded.current_turn_darts[0].px == 320.0
    assert loaded.should_pause_camera() is True

    path.write_text("{broken", encoding="utf-8")
    assert load_game(path) is None
    assert (tmp_path / "game_state.json.corrupt.bak").exists()

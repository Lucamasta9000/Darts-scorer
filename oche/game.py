"""Canonical X01 turn-review game engine, pure stats derivation, and persistence."""

from __future__ import annotations

import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from oche.checkout import suggest_checkout
from oche.config import atomic_write_json, load_json_safe

MAX_PLAYERS = 8
_CODE_RE = re.compile(r"^([DT]?)(\d{1,2})$")


def _safe_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return int(value)


@dataclass
class Dart:
    segment: int
    multiplier: int
    points: int
    code: str
    manual: bool = False
    dart_id: int | None = None
    px: float | None = None
    py: float | None = None
    snap_w: int | None = None
    snap_h: int | None = None
    timestamp: float = field(default_factory=time.time)

    @property
    def is_double(self) -> bool:
        return self.multiplier == 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Dart":
        if not isinstance(data, dict):
            raise ValueError("Dart record must be a dict.")
        return parse_dart_input(
            segment=data.get("segment"),
            multiplier=data.get("multiplier"),
            points=data.get("points"),
            label=data.get("code") or data.get("label"),
            manual=bool(data.get("manual", False)),
            dart_id=data.get("dart_id"),
            px=data.get("px"),
            py=data.get("py"),
            snap_w=data.get("snap_w"),
            snap_h=data.get("snap_h"),
            timestamp=data.get("timestamp"),
        )


def parse_dart_input(
    points: int | None = None,
    label: str | None = None,
    segment: int | None = None,
    multiplier: int | None = None,
    *,
    manual: bool = False,
    dart_id: int | None = None,
    px: float | None = None,
    py: float | None = None,
    snap_w: int | None = None,
    snap_h: int | None = None,
    timestamp: float | None = None,
) -> Dart:
    """Validate and construct a canonical Dart from structured or code/label input."""
    seg: int | None = None
    mult: int | None = None
    code: str | None = None

    if segment is not None and multiplier is not None:
        seg = _safe_int(segment, "segment")
        mult = _safe_int(multiplier, "multiplier")
        if seg == 0 and mult == 0:
            code = "MISS"
        elif seg == 25 and mult == 1:
            code = "25"
        elif seg == 25 and mult == 2:
            code = "BULL"
        elif 1 <= seg <= 20 and mult in (1, 2, 3):
            prefix = "" if mult == 1 else ("D" if mult == 2 else "T")
            code = f"{prefix}{seg}"
        else:
            raise ValueError(f"Illegal dart segment/multiplier: ({seg}, {mult}).")
    elif label is not None:
        if not isinstance(label, str):
            raise ValueError("label must be a string.")
        norm = label.strip().upper()
        if norm in ("MISS", "0"):
            seg, mult, code = 0, 0, "MISS"
        elif norm in ("BULL", "DBULL", "D25", "50", "IBULL"):
            seg, mult, code = 25, 2, "BULL"
        elif norm in ("25", "OBULL", "SBULL", "S25"):
            seg, mult, code = 25, 1, "25"
        else:
            m = _CODE_RE.match(norm)
            if not m:
                raise ValueError(f"Illegal dart label: {label!r}.")
            prefix, num_str = m.group(1), m.group(2)
            num = int(num_str)
            if not (1 <= num <= 20):
                raise ValueError(f"Illegal dart number: {num}.")
            mult = 1 if prefix == "" else (2 if prefix == "D" else 3)
            seg = num
            code = f"{prefix}{num}"
    else:
        raise ValueError("Provide either (segment, multiplier) or label.")

    computed_points = seg * mult
    if points is not None:
        pts_int = _safe_int(points, "points")
        if pts_int != computed_points:
            raise ValueError(
                f"Points mismatch for {code}: expected {computed_points}, got {pts_int}."
            )

    ts = (
        float(timestamp)
        if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool) and math.isfinite(float(timestamp))
        else time.time()
    )
    return Dart(
        segment=seg,
        multiplier=mult,
        points=computed_points,
        code=code,
        manual=bool(manual),
        dart_id=_safe_int(dart_id, "dart_id") if dart_id is not None and not isinstance(dart_id, bool) else None,
        px=float(px) if px is not None else None,
        py=float(py) if py is not None else None,
        snap_w=int(snap_w) if snap_w is not None else None,
        snap_h=int(snap_h) if snap_h is not None else None,
        timestamp=ts,
    )


@dataclass
class TurnRecord:
    player_idx: int
    darts: list[Dart]
    busted: bool = False
    won: bool = False
    scored_points: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_idx": self.player_idx,
            "darts": [d.to_dict() for d in self.darts],
            "busted": self.busted,
            "won": self.won,
            "scored_points": self.scored_points,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TurnRecord":
        if not isinstance(data, dict):
            raise ValueError("TurnRecord must be a dict.")
        darts = [Dart.from_dict(d) for d in data.get("darts", [])]
        return cls(
            player_idx=int(data["player_idx"]),
            darts=darts,
            busted=bool(data.get("busted", False)),
            won=bool(data.get("won", False)),
            scored_points=int(data.get("scored_points", 0)),
        )


def _evaluate_sequence(
    base_score: int,
    darts: list[Dart],
    double_out: bool,
) -> tuple[str, int, int, int | None]:
    """Evaluate a visit sequentially from dart index 0.

    Returns (status, total_scored, remaining, terminal_index_or_None).
    terminal_index is the index of the dart that caused a bust or win.
    """
    running = base_score
    total = 0
    for idx, dart in enumerate(darts):
        running -= dart.points
        total += dart.points
        if running < 0 or (double_out and running == 1):
            return "bust", 0, base_score, idx
        if running == 0:
            if double_out and not dart.is_double:
                return "bust", 0, base_score, idx
            return "win", total, 0, idx
    if len(darts) >= 3:
        return "review", total, running, None
    return "throwing", total, running, None


class Game:
    """Single-leg X01 game with editable turn review and lossless multi-turn undo."""

    def __init__(
        self,
        player_names: list[str] | None,
        start_score: int = 501,
        double_out: bool = False,
    ) -> None:
        cleaned = [str(n).strip()[:40] for n in (player_names or []) if str(n).strip()]
        if not cleaned:
            cleaned = ["Player 1"]
        if len(cleaned) > MAX_PLAYERS:
            raise ValueError(f"Maximum of {MAX_PLAYERS} players supported.")
        start_val = _safe_int(start_score, "start_score")
        if start_val <= 0:
            raise ValueError("start_score must be a positive integer.")

        self.player_names: list[str] = cleaned
        self.start_score: int = start_val
        self.double_out: bool = bool(double_out)
        self.committed_turns: list[TurnRecord] = []
        self.current_player_idx: int = 0
        self.current_turn_darts: list[Dart] = []
        self.last_truncated_dart_ids: list[int] = []
        self.finished: bool = False
        self.winner_idx: int | None = None
        self.log: list[str] = []

    def _derive_players(self) -> list[dict[str, Any]]:
        derived = [
            {
                "name": name,
                "score": self.start_score,
                "darts_thrown": 0,
                "scored_points": 0,
                "best_visit": 0,
                "history": [],
            }
            for name in self.player_names
        ]
        for turn in self.committed_turns:
            if not (0 <= turn.player_idx < len(derived)):
                continue
            p = derived[turn.player_idx]
            p["darts_thrown"] += len(turn.darts)
            if not turn.busted:
                p["score"] -= turn.scored_points
                p["scored_points"] += turn.scored_points
                if turn.scored_points > p["best_visit"]:
                    p["best_visit"] = turn.scored_points
            p["history"].append(
                {
                    "darts": [d.code for d in turn.darts],
                    "total": 0 if turn.busted else turn.scored_points,
                    "busted": turn.busted,
                    "won": turn.won,
                }
            )
        for idx, p in enumerate(derived):
            p["average"] = round((p["scored_points"] / p["darts_thrown"]) * 3.0, 1) if p["darts_thrown"] else 0.0
            p["won"] = self.finished and self.winner_idx == idx
        return derived

    def players_score(self, idx: int) -> int:
        return int(self._derive_players()[idx]["score"])

    def evaluate_current_turn(self) -> dict[str, Any]:
        if self.finished:
            return {
                "status": "finished",
                "total": 0,
                "remaining": 0,
                "terminal_idx": None,
            }
        base_score = self.players_score(self.current_player_idx)
        status, total, remaining, terminal_idx = _evaluate_sequence(
            base_score, self.current_turn_darts, self.double_out
        )
        return {
            "status": status,
            "total": total,
            "remaining": remaining,
            "terminal_idx": terminal_idx,
        }

    def should_pause_camera(self) -> bool:
        if self.finished:
            return True
        return self.evaluate_current_turn()["status"] != "throwing"

    def _append_log(self, message: str) -> None:
        self.log.append(message)
        if len(self.log) > 100:
            self.log = self.log[-100:]

    def add_dart(self, dart: Dart) -> str:
        if self.finished:
            raise ValueError("Match is already finished.")
        ev = self.evaluate_current_turn()
        if ev["status"] != "throwing":
            raise ValueError(
                f"Cannot add dart while turn is in '{ev['status']}' state. Edit a dart or advance the turn."
            )
        self.current_turn_darts.append(dart)
        new_ev = self.evaluate_current_turn()
        name = self.player_names[self.current_player_idx]
        self._append_log(f"{name}: {dart.code} ({dart.points})")
        if new_ev["status"] == "bust":
            self._append_log(f"{name} busts — score stays at {new_ev['remaining']}")
        elif new_ev["status"] == "win":
            self._append_log(f"{name} checked out on {dart.code}")
        return new_ev["status"]

    def correct_dart(self, dart_id: int, new_dart: Dart) -> bool:
        self.last_truncated_dart_ids = []
        if self.finished:
            return False
        target_idx: int | None = None
        for idx, existing in enumerate(self.current_turn_darts):
            if existing.dart_id == dart_id:
                target_idx = idx
                break
        if target_idx is None:
            return False

        old = self.current_turn_darts[target_idx]
        self.current_turn_darts[target_idx] = Dart(
            segment=new_dart.segment,
            multiplier=new_dart.multiplier,
            points=new_dart.points,
            code=new_dart.code,
            manual=new_dart.manual,
            dart_id=old.dart_id,
            px=new_dart.px if new_dart.px is not None else old.px,
            py=new_dart.py if new_dart.py is not None else old.py,
            snap_w=new_dart.snap_w if new_dart.snap_w is not None else old.snap_w,
            snap_h=new_dart.snap_h if new_dart.snap_h is not None else old.snap_h,
            timestamp=old.timestamp,
        )

        ev = self.evaluate_current_turn()
        term_idx = ev["terminal_idx"]
        if term_idx is not None and term_idx < len(self.current_turn_darts) - 1:
            truncated = self.current_turn_darts[term_idx + 1 :]
            self.last_truncated_dart_ids = [d.dart_id for d in truncated if d.dart_id is not None]
            self.current_turn_darts = self.current_turn_darts[: term_idx + 1]

        self._append_log(f"Edited {old.code} to {new_dart.code}")
        return True

    def delete_dart(self, dart_id: int) -> bool:
        if self.finished:
            return False
        for idx, existing in enumerate(self.current_turn_darts):
            if existing.dart_id == dart_id:
                removed = self.current_turn_darts.pop(idx)
                self._append_log(f"Removed {removed.code}")
                return True
        return False

    def commit_turn(self) -> tuple[TurnRecord, list[int]]:
        """Commit the active turn (even if skipped/busted/won) and return (record, dart_ids)."""
        if self.finished:
            raise ValueError("Match is already finished.")

        ev = self.evaluate_current_turn()
        status = ev["status"]
        darts_copy = list(self.current_turn_darts)
        dart_ids = [d.dart_id for d in darts_copy if d.dart_id is not None]
        is_bust = status == "bust"
        is_win = status == "win"
        scored = 0 if is_bust else int(ev["total"])

        record = TurnRecord(
            player_idx=self.current_player_idx,
            darts=darts_copy,
            busted=is_bust,
            won=is_win,
            scored_points=scored,
        )
        self.committed_turns.append(record)
        self.current_turn_darts = []

        if is_win:
            self.finished = True
            self.winner_idx = self.current_player_idx
            self._append_log(f"{self.player_names[self.winner_idx]} wins")
        else:
            self.current_player_idx = (self.current_player_idx + 1) % len(self.player_names)
            if not darts_copy:
                self._append_log(f"{self.player_names[record.player_idx]} skipped turn")
        return record, dart_ids

    def undo(self) -> dict[str, Any]:
        """Undo last dart in the active turn, or reopen the last committed turn."""
        if not self.finished and self.current_turn_darts:
            removed = self.current_turn_darts.pop()
            self._append_log(f"Undid {removed.code}")
            return {"ok": True, "kind": "dart", "removed_dart_id": removed.dart_id}

        if not self.committed_turns:
            return {"ok": False, "kind": "none", "removed_dart_id": None}

        last_turn = self.committed_turns.pop()
        self.finished = False
        self.winner_idx = None
        self.current_player_idx = last_turn.player_idx
        self.current_turn_darts = list(last_turn.darts)
        self._append_log(f"Reopened {self.player_names[last_turn.player_idx]}'s visit")
        return {"ok": True, "kind": "turn", "removed_dart_id": None}

    def state(self, has_snapshot_fn: Callable[[int], bool] | None = None) -> dict[str, Any]:
        derived = self._derive_players()
        ev = self.evaluate_current_turn()
        status = ev["status"]

        players_out: list[dict[str, Any]] = []
        for idx, p in enumerate(derived):
            is_active = idx == self.current_player_idx and not self.finished
            if is_active:
                display_score = p["score"] if status == "bust" else ev["remaining"]
            else:
                display_score = p["score"]
            players_out.append(
                {
                    "name": p["name"],
                    "score": p["score"],
                    "display_score": display_score,
                    "darts_thrown": p["darts_thrown"],
                    "scored_points": p["scored_points"],
                    "average": p["average"],
                    "best_visit": p["best_visit"],
                    "history": p["history"],
                    "won": p["won"],
                }
            )

        checkout: list[str] | None = None
        checkout_next_turn = False
        checkout_darts_left = 0
        if not self.finished:
            rem = ev["remaining"]
            if status == "throwing":
                checkout_darts_left = 3 - len(self.current_turn_darts)
                checkout = suggest_checkout(rem, checkout_darts_left, self.double_out)
            elif status == "review":
                checkout_next_turn = True
                checkout_darts_left = 3
                checkout = suggest_checkout(rem, 3, self.double_out)

        recent_visits: list[dict[str, Any]] = []
        for t in reversed(self.committed_turns[-12:]):
            if 0 <= t.player_idx < len(self.player_names):
                recent_visits.append(
                    {
                        "player_idx": t.player_idx,
                        "name": self.player_names[t.player_idx],
                        "darts": [d.code for d in t.darts],
                        "total": 0 if t.busted else t.scored_points,
                        "busted": t.busted,
                        "won": t.won,
                        "skipped": len(t.darts) == 0,
                    }
                )

        turn_darts_out: list[dict[str, Any]] = []
        for d in self.current_turn_darts:
            has_snap = bool(has_snapshot_fn(d.dart_id)) if (has_snapshot_fn and d.dart_id is not None) else False
            turn_darts_out.append(
                {
                    "id": d.dart_id,
                    "segment": d.segment,
                    "multiplier": d.multiplier,
                    "points": d.points,
                    "code": d.code,
                    "label": d.code,
                    "manual": d.manual,
                    "px": d.px,
                    "py": d.py,
                    "snap_w": d.snap_w,
                    "snap_h": d.snap_h,
                    "has_snapshot": has_snap,
                }
            )

        return {
            "players": players_out,
            "current_player_idx": self.current_player_idx,
            "current_turn_darts": turn_darts_out,
            "current_turn_total": ev["total"],
            "turn_status": status,
            "checkout": checkout,
            "checkout_next_turn": checkout_next_turn,
            "checkout_darts_left": checkout_darts_left,
            "recent_visits": recent_visits,
            "finished": self.finished,
            "winner_idx": self.winner_idx,
            "winner": self.player_names[self.winner_idx] if self.winner_idx is not None else None,
            "double_out": self.double_out,
            "start_score": self.start_score,
            "can_undo": bool(self.current_turn_darts or self.committed_turns),
            "log": self.log[-25:],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_names": list(self.player_names),
            "start_score": self.start_score,
            "double_out": self.double_out,
            "committed_turns": [t.to_dict() for t in self.committed_turns],
            "current_player_idx": self.current_player_idx,
            "current_turn_darts": [d.to_dict() for d in self.current_turn_darts],
            "finished": self.finished,
            "winner_idx": self.winner_idx,
            "log": list(self.log[-50:]),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Game":
        if not isinstance(data, dict):
            raise ValueError("Game state must be a JSON object.")
        names = data.get("player_names")
        if not isinstance(names, list) or not names:
            raise ValueError("player_names must be a non-empty list.")
        game = cls(
            player_names=[str(n) for n in names],
            start_score=int(data.get("start_score", 501)),
            double_out=bool(data.get("double_out", False)),
        )
        game.committed_turns = [TurnRecord.from_dict(t) for t in data.get("committed_turns", [])]
        game.current_turn_darts = [Dart.from_dict(d) for d in data.get("current_turn_darts", [])]
        idx = int(data.get("current_player_idx", 0))
        game.current_player_idx = idx if 0 <= idx < len(game.player_names) else 0
        game.finished = bool(data.get("finished", False))
        w_idx = data.get("winner_idx")
        game.winner_idx = int(w_idx) if w_idx is not None and 0 <= int(w_idx) < len(game.player_names) else None
        if game.finished and game.winner_idx is None:
            game.finished = False
        raw_log = data.get("log", [])
        game.log = [str(item) for item in raw_log[-50:]] if isinstance(raw_log, list) else []
        return game


def save_game(game: Game | None, path: Path | str) -> None:
    target = Path(path)
    if game is None:
        if target.exists():
            try:
                target.unlink()
            except OSError:
                pass
        return
    atomic_write_json(target, game.to_dict())


def load_game(path: Path | str) -> Game | None:
    data = load_json_safe(path)
    if data is None:
        return None
    try:
        return Game.from_dict(data)
    except (KeyError, TypeError, ValueError):
        return None

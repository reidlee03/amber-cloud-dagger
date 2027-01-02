#!/usr/bin/env python3
"""Cloud DAgger Worker: parallel handicap + self-play mining & Pikafish relabeling.

Pure Python (stdlib + numpy + pyarrow), zero external chess library dependencies.
Designed for 20-way parallel execution on free GitHub Actions ubuntu-latest runners,
and also runnable locally on Windows for smoke tests.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"

SCORE_RE = re.compile(r"\bscore\s+(cp|mate)\s+(-?\d+)")
WDL_RE = re.compile(r"\bwdl\s+(\d+)\s+(\d+)\s+(\d+)")
MULTIPV_RE = re.compile(r"\bmultipv\s+(\d+)")
STATIC_EVAL_RE = re.compile(r"static eval\s+(-?\d+)\s+cp")


# ---------------------------------------------------------------------------
# Minimal Xiangqi board tracker (for FEN, capture, check, bucket, repetition)
# ---------------------------------------------------------------------------

def fen_key(fen: str) -> str:
    """Canonical deduplication key: board layout + side to move."""
    parts = fen.split()
    return f"{parts[0]} {parts[1]}" if len(parts) >= 2 else fen.strip()


def load_blacklist(path: Optional[Path]) -> set:
    if not path or not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    keys = set()
    if isinstance(data, list):
        for item in data:
            if isinstance(item, str):
                keys.add(fen_key(item))
            elif isinstance(item, dict) and "fen" in item:
                keys.add(fen_key(item["fen"]))
    return keys


class SimpleBoard:
    """Minimal Xiangqi position tracker matching standard UCI coordinates."""

    def __init__(self, fen: str = START_FEN):
        self.grid: List[List[str]] = [[""] * 9 for _ in range(10)]
        self.side: str = "w"  # 'w' = Red, 'b' = Black
        self.halfmove: int = 0
        self.fullmove: int = 1
        self.history: Dict[str, int] = defaultdict(int)
        self.set_fen(fen)

    def set_fen(self, fen: str) -> None:
        parts = fen.strip().split()
        rows = parts[0].split("/")
        if len(rows) != 10:
            raise ValueError(f"Invalid FEN ranks: {fen}")
        self.grid = [[""] * 9 for _ in range(10)]
        for r, row_str in enumerate(rows):
            c = 0
            for ch in row_str:
                if ch.isdigit():
                    c += int(ch)
                else:
                    self.grid[r][c] = ch
                    c += 1
        self.side = parts[1] if len(parts) >= 2 else "w"
        self.halfmove = int(parts[4]) if len(parts) >= 5 else 0
        self.fullmove = int(parts[5]) if len(parts) >= 6 else 1
        self.history = defaultdict(int)
        self.history[self.key()] += 1

    def board_fen(self) -> str:
        out = []
        for r in range(10):
            empty = 0
            row_s = []
            for c in range(9):
                p = self.grid[r][c]
                if not p:
                    empty += 1
                else:
                    if empty:
                        row_s.append(str(empty))
                        empty = 0
                    row_s.append(p)
            if empty:
                row_s.append(str(empty))
            out.append("".join(row_s))
        return "/".join(out)

    def to_fen(self) -> str:
        return f"{self.board_fen()} {self.side} - - {self.halfmove} {self.fullmove}"

    def key(self) -> str:
        return f"{self.board_fen()} {self.side}"

    def piece_count(self) -> int:
        cnt = 0
        for r in range(10):
            for c in range(9):
                if self.grid[r][c]:
                    cnt += 1
        return cnt

    def output_bucket(self) -> int:
        b = (self.piece_count() - 2) // 4
        return 0 if b < 0 else (7 if b > 7 else b)

    @staticmethod
    def _parse_sq(sq: str) -> Tuple[int, int]:
        # UCI Xiangqi: file 'a'..'i' -> col 0..8; rank '0'..'9' -> row 9..0
        c = ord(sq[0]) - ord("a")
        r = 9 - (ord(sq[1]) - ord("0"))
        if not (0 <= r < 10 and 0 <= c < 9):
            raise ValueError(f"Invalid square: {sq}")
        return r, c

    def make_move(self, uci: str) -> bool:
        """Apply UCI move. Returns True if the move was a capture."""
        if len(uci) < 4:
            raise ValueError(f"Invalid move: {uci}")
        r1, c1 = self._parse_sq(uci[0:2])
        r2, c2 = self._parse_sq(uci[2:4])
        piece = self.grid[r1][c1]
        if not piece:
            raise ValueError(f"Empty origin square for {uci} in {self.to_fen()}")
        target = self.grid[r2][c2]
        captured = bool(target)
        self.grid[r2][c2] = piece
        self.grid[r1][c1] = ""
        if self.side == "b":
            self.fullmove += 1
        self.side = "b" if self.side == "w" else "w"
        if captured or piece.lower() == "p":
            self.halfmove = 0
        else:
            self.halfmove += 1
        self.history[self.key()] += 1
        return captured

    def is_repetition(self, count: int = 3) -> bool:
        return self.history[self.key()] >= count

    def find_king(self, side: str) -> Optional[Tuple[int, int]]:
        target = "K" if side == "w" else "k"
        for r in range(10):
            for c in range(9):
                if self.grid[r][c] == target:
                    return (r, c)
        return None

    def is_in_check(self, side: Optional[str] = None) -> bool:
        """Return True if `side` (default: side to move) is currently in check."""
        s = side if side is not None else self.side
        kpos = self.find_king(s)
        if kpos is None:
            return True
        kr, kc = kpos
        opp_is_red = (s == "b")
        opp_king = "K" if opp_is_red else "k"
        opp_rook = "R" if opp_is_red else "r"
        opp_cannon = "C" if opp_is_red else "c"
        opp_knight = "N" if opp_is_red else "n"
        opp_pawn = "P" if opp_is_red else "p"

        # Orthogonal rays: Rook, Cannon, Flying General
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            r, c = kr + dr, kc + dc
            seen = 0
            while 0 <= r < 10 and 0 <= c < 9:
                p = self.grid[r][c]
                if p:
                    if seen == 0:
                        if p == opp_rook or p == opp_king:
                            return True
                        seen = 1
                    else:
                        if p == opp_cannon:
                            return True
                        break
                r += dr
                c += dc

        # Knight attacks (reverse lookup from king with leg check)
        knight_checks = (
            (-2, -1, -1, -1), (-2, 1, -1, 1),
            (2, -1, 1, -1), (2, 1, 1, 1),
            (-1, -2, -1, -1), (1, -2, 1, -1),
            (-1, 2, -1, 1), (1, 2, 1, 1),
        )
        for dr, dc, ldr, ldc in knight_checks:
            nr, nc = kr + dr, kc + dc
            lr, lc = kr + ldr, kc + ldc
            if 0 <= nr < 10 and 0 <= nc < 9 and self.grid[nr][nc] == opp_knight:
                if self.grid[lr][lc] == "":
                    return True

        # Pawn attacks
        if opp_is_red:
            # Red pawn attacks upward (from r+1 to r), and sideways when r <= 4
            if kr + 1 < 10 and self.grid[kr + 1][kc] == opp_pawn:
                return True
            if kr <= 4:
                if kc - 1 >= 0 and self.grid[kr][kc - 1] == opp_pawn:
                    return True
                if kc + 1 < 9 and self.grid[kr][kc + 1] == opp_pawn:
                    return True
        else:
            # Black pawn attacks downward (from r-1 to r), and sideways when r >= 5
            if kr - 1 >= 0 and self.grid[kr - 1][kc] == opp_pawn:
                return True
            if kr >= 5:
                if kc - 1 >= 0 and self.grid[kr][kc - 1] == opp_pawn:
                    return True
                if kc + 1 < 9 and self.grid[kr][kc + 1] == opp_pawn:
                    return True

        return False


# ---------------------------------------------------------------------------
# Threaded timeout-safe UCI wrapper
# ---------------------------------------------------------------------------

class UCIEngine:
    def __init__(self, exe: str, options: Dict[str, str], label: str = "engine"):
        self.exe = exe
        self.options = options
        self.label = label
        self.proc: Optional[subprocess.Popen] = None
        self._q: queue.Queue = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self.start()

    def start(self) -> None:
        self.close()
        self._q = queue.Queue()
        self.proc = subprocess.Popen(
            [self.exe],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
            cwd=str(Path(self.exe).resolve().parent),
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        self.send("uci")
        self._wait_for("uciok", timeout=20.0)
        for k, v in self.options.items():
            self.send(f"setoption name {k} value {v}")
        self.isready(timeout=25.0)

    def _read_loop(self) -> None:
        assert self.proc and self.proc.stdout
        try:
            for line in self.proc.stdout:
                self._q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            self._q.put(None)

    def send(self, cmd: str) -> None:
        if not self.proc or not self.proc.stdin or self.proc.poll() is not None:
            raise RuntimeError(f"{self.label} process terminated")
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _readline(self, timeout: float) -> str:
        item = self._q.get(timeout=timeout)
        if item is None:
            raise RuntimeError(f"{self.label} EOF")
        return item

    def _wait_for(self, token: str, timeout: float) -> List[str]:
        deadline = time.monotonic() + timeout
        lines = []
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"{self.label} timeout waiting for {token}")
            ln = self._readline(rem)
            lines.append(ln)
            if ln.strip() == token or ln.startswith(token + " "):
                return lines

    def isready(self, timeout: float = 20.0) -> None:
        self.send("isready")
        self._wait_for("readyok", timeout=timeout)

    def newgame(self) -> None:
        self.send("ucinewgame")
        self.isready()

    def set_option(self, name: str, value: str) -> None:
        self.send(f"setoption name {name} value {value}")

    def eval_static(self, fen: str, timeout: float = 5.0) -> Optional[int]:
        """Get Amber static eval in cp (side-to-move perspective)."""
        self.send(f"position fen {fen}")
        self.send("eval")
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return None
            ln = self._readline(rem)
            m = STATIC_EVAL_RE.search(ln)
            if m:
                return int(m.group(1))

    def search(
        self,
        fen: str,
        nodes: int = 0,
        depth: int = 0,
        multipv: int = 1,
        timeout: float = 30.0,
    ) -> Tuple[str, List[Dict]]:
        """Run UCI search and return (bestmove, pv_entries)."""
        self.send(f"position fen {fen}")
        if multipv > 1:
            self.send(f"setoption name MultiPV value {multipv}")
        if depth > 0:
            self.send(f"go depth {depth}")
        else:
            self.send(f"go nodes {nodes}")

        pvs: Dict[int, Dict] = {}
        bestmove = "(none)"
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                try:
                    self.send("stop")
                except Exception:
                    pass
                raise TimeoutError(f"{self.label} search timeout ({fen})")
            ln = self._readline(rem)
            if ln.startswith("info ") and " score " in ln:
                mpv_m = MULTIPV_RE.search(ln)
                idx = int(mpv_m.group(1)) if mpv_m else 1
                sm = SCORE_RE.search(ln)
                if sm:
                    kind, val_s = sm.group(1), sm.group(2)
                    val = int(val_s)
                    if kind == "mate":
                        cp = 2000 if val > 0 else (-2000 if val < 0 else 0)
                        is_mate = True
                    else:
                        cp = val
                        is_mate = False
                    wdl_m = WDL_RE.search(ln)
                    wdl = (int(wdl_m.group(1)), int(wdl_m.group(2)), int(wdl_m.group(3))) if wdl_m else None
                    pv_idx = ln.find(" pv ")
                    first_mv = ln[pv_idx + 4:].split()[0] if pv_idx >= 0 and ln[pv_idx + 4:].strip() else None
                    pvs[idx] = {
                        "multipv": idx,
                        "cp": cp,
                        "is_mate": is_mate,
                        "wdl": wdl,
                        "move": first_mv,
                    }
            elif ln.startswith("bestmove "):
                parts = ln.split()
                if len(parts) >= 2:
                    bestmove = parts[1]
                break

        if multipv > 1:
            self.send("setoption name MultiPV value 1")
        entries = [pvs[k] for k in sorted(pvs.keys())]
        return bestmove, entries

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    try:
                        self.proc.stdin.write("quit\n")
                        self.proc.stdin.flush()
                    except Exception:
                        pass
                    self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


# ---------------------------------------------------------------------------
# Phase A: Self-play & Handicap Mining
# ---------------------------------------------------------------------------

def is_capture_uci(fen: str, uci: str) -> bool:
    """Return True if the destination square of `uci` is occupied in `fen`."""
    if not uci or len(uci) < 4:
        return False
    try:
        board = SimpleBoard(fen)
        r2, c2 = board._parse_sq(uci[2:4])
        return bool(board.grid[r2][c2])
    except Exception:
        return False


def _new_stats() -> Dict:
    return {
        "games_total": 0,
        "games_handicap": 0,
        "games_selfplay": 0,
        "handicap_w": 0,
        "handicap_d": 0,
        "handicap_l": 0,
        "selfplay_w": 0,
        "selfplay_d": 0,
        "selfplay_l": 0,
        "skipped_opening_retries": 0,
        "positions_checked": 0,
        "hard_found": 0,
        "normal_sampled": 0,
        "errors": 0,
        "buckets": {
            str(b): {"count": 0, "sum_abs_err": 0, "ge_150": 0, "ge_300": 0}
            for b in range(8)
        },
        "first_blunder_plies": [],
    }


def phase_a_worker(cfg: Dict) -> Tuple[List[Dict], Dict]:
    rng = random.Random(cfg["seed"])
    blacklist = load_blacklist(Path(cfg["blacklist"]) if cfg["blacklist"] else None)

    amber_opts = {
        "Threads": "1",
        "Hash": "16",
        "OwnBook": "false",
        "EvalFile": cfg["amber_nnue"],
    }
    pika_opts = {
        "Threads": "1",
        "Hash": "32",
        "ScoreType": "PawnValueNormalized",
        "Repetition Rule": "ComputerRule",
        "Sixty Move Rule": "true",
        "Rule60MaxPly": "120",
        "UCI_ShowWDL": "true",
    }
    if cfg.get("pikafish_nnue"):
        pika_opts["EvalFile"] = cfg["pikafish_nnue"]

    amber = UCIEngine(cfg["amber_exe"], amber_opts, label="amber")
    pika = UCIEngine(cfg["pikafish_exe"], pika_opts, label="pikafish")

    deadline = time.monotonic() + cfg["play_minutes"] * 60.0
    max_store = cfg["max_store"]
    is_balanced = (cfg.get("mode", "dagger") == "balanced")
    endgame_seeds = cfg.get("endgame_seeds") or []
    endgame_ratio = float(cfg.get("endgame_ratio", 0.20))
    candidates: Dict[str, Dict] = {}
    stats = _new_stats()

    try:
        game_idx = 0
        while time.monotonic() < deadline:
            game_idx += 1
            is_handicap = (rng.random() < (0.15 if is_balanced else 0.60))
            amber_is_red = (game_idx % 2 == 0)
            use_endgame = bool(is_balanced and endgame_seeds and rng.random() < endgame_ratio)

            try:
                amber.newgame()
                if is_handicap:
                    pika.newgame()

                start_fen = rng.choice(endgame_seeds) if use_endgame else START_FEN
                board = SimpleBoard(start_fen)
                if use_endgame:
                    open_plies = rng.randint(1, 3)
                else:
                    open_plies = rng.randint(4, 12) if is_balanced else rng.randint(6, 8)
                open_mpv = 5 if is_balanced else 4
                open_margin = 90 if is_balanced else 60
                bad_opening = False
                for _ in range(open_plies):
                    bm, entries = amber.search(board.to_fen(), depth=4, multipv=open_mpv, timeout=15.0)
                    if bm in ("(none)", "0000", "null") or not entries:
                        bad_opening = True
                        break
                    best_cp = entries[0]["cp"]
                    good_moves = [e["move"] for e in entries if e["move"] and best_cp - e["cp"] <= open_margin]
                    mv = rng.choice(good_moves) if good_moves else bm
                    board.make_move(mv)
                if bad_opening or board.key() in blacklist:
                    stats["skipped_opening_retries"] += 1
                    continue

                ply = open_plies
                first_blunder_recorded = False
                high_score_streak = 0
                last_high_sign = 0
                result_code = 0  # +1 red win, -1 black win, 0 draw
                max_ply = 320 if is_balanced else 200
                adj_streak = 5 if is_balanced else 4

                while ply < max_ply:
                    if board.is_repetition(3) or board.halfmove >= 120:
                        result_code = 0
                        break
                    fen = board.to_fen()
                    side = board.side
                    is_amber_turn = (side == "w") == amber_is_red

                    if is_handicap and not is_amber_turn:
                        bm, entries = pika.search(fen, nodes=cfg["pika_handicap_nodes"], timeout=20.0)
                        score_cp = entries[0]["cp"] if entries else 0
                        is_mate = entries[0]["is_mate"] if entries else False
                    else:
                        nodes = cfg["amber_handicap_nodes"] if is_handicap else cfg["selfplay_nodes"]
                        bm, entries = amber.search(fen, nodes=nodes, timeout=20.0)
                        score_cp = entries[0]["cp"] if entries else 0
                        is_mate = entries[0]["is_mate"] if entries else False

                    if bm in ("(none)", "0000", "null"):
                        result_code = -1 if side == "w" else 1
                        break

                    # Track first blunder ply vs Pikafish (when Amber is behind >= 150cp)
                    if is_handicap and not is_amber_turn and not first_blunder_recorded and ply >= 8:
                        if score_cp >= 150:
                            stats["first_blunder_plies"].append(ply)
                            first_blunder_recorded = True

                    # Adjudication for decisive games (play out endgames further when <= 14 pieces)
                    if is_balanced:
                        adj_cp = 2200 if board.piece_count() <= 14 else 1800
                    else:
                        adj_cp = 1500
                    if abs(score_cp) >= adj_cp:
                        sign = 1 if (score_cp > 0) == (side == "w") else -1
                        if sign == last_high_sign:
                            high_score_streak += 1
                        else:
                            last_high_sign = sign
                            high_score_streak = 1
                        if high_score_streak >= adj_streak:
                            result_code = sign
                            break
                    else:
                        high_score_streak = 0
                        last_high_sign = 0

                    in_check = board.is_in_check()
                    captured = board.make_move(bm)
                    min_ply = 2 if use_endgame else (8 if is_balanced else 10)
                    side_ok = True if is_balanced else is_amber_turn
                    # Record the position *before* the move if it was quiet & non-check & non-capture
                    if (
                        ply >= min_ply
                        and not in_check
                        and not captured
                        and not is_mate
                        and abs(score_cp) <= 2200
                        and side_ok
                        and fen_key(fen) not in blacklist
                    ):
                        static_cp = amber.eval_static(fen, timeout=5.0)
                        if static_cp is not None:
                            abs_err = abs(static_cp - score_cp)
                            # Compute bucket from original fen before move (use piece count + 0)
                            # Re-derive accurately via board piece count + captured(=False)
                            pc = board.piece_count()
                            b = max(0, min(7, (pc - 2) // 4))
                            bs = stats["buckets"][str(b)]
                            bs["count"] += 1
                            bs["sum_abs_err"] += abs_err
                            if abs_err >= 150:
                                bs["ge_150"] += 1
                            if abs_err >= 300:
                                bs["ge_300"] += 1
                            stats["positions_checked"] += 1

                            is_hard = (abs_err >= 120)
                            fk = fen_key(fen)
                            if fk not in candidates:
                                store = False
                                if is_balanced:
                                    keep_prob = 1.0 if b <= 2 else (0.85 if b <= 4 else 0.55)
                                    if len(candidates) < max_store and rng.random() < keep_prob:
                                        store = True
                                        if is_hard:
                                            stats["hard_found"] += 1
                                        else:
                                            stats["normal_sampled"] += 1
                                else:
                                    if is_hard:
                                        if len(candidates) < max_store:
                                            store = True
                                            stats["hard_found"] += 1
                                    elif rng.random() < 0.25 and len(candidates) < int(max_store * 0.8):
                                        store = True
                                        stats["normal_sampled"] += 1
                                if store:
                                    candidates[fk] = {
                                        "fen": fen,
                                        "amber_static_cp": int(static_cp),
                                        "amber_search_cp": int(score_cp),
                                        "abs_err_cp": int(abs_err),
                                        "bucket": int(b),
                                        "is_hard": bool(is_hard),
                                        "source": "handicap" if is_handicap else "selfplay",
                                    }

                    ply += 1

                stats["games_total"] += 1
                if is_handicap:
                    stats["games_handicap"] += 1
                    if result_code == 0:
                        stats["handicap_d"] += 1
                    elif (result_code == 1 and amber_is_red) or (result_code == -1 and not amber_is_red):
                        stats["handicap_w"] += 1
                    else:
                        stats["handicap_l"] += 1
                else:
                    stats["games_selfplay"] += 1
                    if result_code == 0:
                        stats["selfplay_d"] += 1
                    elif result_code == 1:
                        stats["selfplay_w"] += 1
                    else:
                        stats["selfplay_l"] += 1

            except Exception:
                stats["errors"] += 1
                # Restart engines cleanly on error
                try:
                    amber.start()
                except Exception:
                    pass
                try:
                    pika.start()
                except Exception:
                    pass
    finally:
        amber.close()
        pika.close()

    return list(candidates.values()), stats


# ---------------------------------------------------------------------------
# Phase B: High-depth Pikafish relabeling
# ---------------------------------------------------------------------------

def phase_b_worker(cfg: Dict) -> Tuple[List[Dict], int]:
    items = cfg["items"]
    if not items:
        return [], 0
    pika_opts = {
        "Threads": "1",
        "Hash": "32",
        "ScoreType": "PawnValueNormalized",
        "Repetition Rule": "ComputerRule",
        "Sixty Move Rule": "true",
        "Rule60MaxPly": "120",
        "UCI_ShowWDL": "true",
    }
    if cfg.get("pikafish_nnue"):
        pika_opts["EvalFile"] = cfg["pikafish_nnue"]

    pika = UCIEngine(cfg["pikafish_exe"], pika_opts, label="pikafish-relabel")
    rows: List[Dict] = []
    skipped_quiet = 0
    quiet_relabel = bool(cfg.get("quiet_relabel", False))
    nodes = cfg["relabel_nodes"]
    deadline = cfg.get("relabel_deadline", 0.0)
    try:
        for idx, it in enumerate(items):
            if deadline > 0.0 and time.monotonic() >= deadline:
                break
            if idx % 200 == 0 and idx > 0:
                pika.newgame()
            try:
                bm, entries = pika.search(it["fen"], nodes=nodes, timeout=25.0)
                if not entries:
                    continue
                if quiet_relabel and (
                    (bm not in ("(none)", "0000", "null") and is_capture_uci(it["fen"], bm))
                    or SimpleBoard(it["fen"]).is_in_check()
                ):
                    skipped_quiet += 1
                    continue
                e = entries[0]
                wdl = e["wdl"] if e["wdl"] is not None else (-1, -1, -1)
                rows.append({
                    "fen": it["fen"],
                    "cp": int(max(-2000, min(2000, e["cp"]))),
                    "wdl_w": int(wdl[0]),
                    "wdl_d": int(wdl[1]),
                    "wdl_l": int(wdl[2]),
                    "amber_static_cp": int(it["amber_static_cp"]),
                    "abs_err_cp": int(it["abs_err_cp"]),
                    "bucket": int(it["bucket"]),
                    "is_hard": bool(it["is_hard"]),
                    "source": it["source"],
                })
            except Exception:
                try:
                    pika.start()
                except Exception:
                    pass
    finally:
        pika.close()
    return rows, skipped_quiet


def merge_stats(stat_list: List[Dict]) -> Dict:
    out = _new_stats()
    for s in stat_list:
        for k in (
            "games_total", "games_handicap", "games_selfplay",
            "handicap_w", "handicap_d", "handicap_l",
            "selfplay_w", "selfplay_d", "selfplay_l",
            "skipped_opening_retries", "positions_checked",
            "hard_found", "normal_sampled", "errors",
        ):
            out[k] += s[k]
        for b in range(8):
            sb = str(b)
            for fk in ("count", "sum_abs_err", "ge_150", "ge_300"):
                out["buckets"][sb][fk] += s["buckets"][sb][fk]
        out["first_blunder_plies"].extend(s["first_blunder_plies"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--amber-exe", required=True)
    ap.add_argument("--amber-nnue", required=True)
    ap.add_argument("--pikafish-exe", required=True)
    ap.add_argument("--pikafish-nnue", default="")
    ap.add_argument("--blacklist", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--play-minutes", type=float, default=30.0)
    ap.add_argument("--max-relabel", type=int, default=25000)
    ap.add_argument("--relabel-nodes", type=int, default=40000)
    ap.add_argument("--max-relabel-minutes", type=float, default=0.0, help="Optional Phase B time budget (0=unlimited)")
    ap.add_argument("--amber-handicap-nodes", type=int, default=20000)
    ap.add_argument("--pika-handicap-nodes", type=int, default=8000)
    ap.add_argument("--selfplay-nodes", type=int, default=15000)
    ap.add_argument("--mode", choices=["dagger", "balanced"], default="dagger")
    ap.add_argument("--quiet-relabel", action="store_true", help="Drop positions where Pikafish bestmove is a capture or side is in check")
    ap.add_argument("--endgame-seeds", default="", help="Optional JSON list of balanced endgame FEN seeds")
    ap.add_argument("--endgame-ratio", type=float, default=0.20, help="Fraction of balanced games starting from endgame seeds")
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    endgame_seeds: List[str] = []
    if args.endgame_seeds and Path(args.endgame_seeds).exists():
        raw_eg = json.loads(Path(args.endgame_seeds).read_text(encoding="utf-8"))
        if isinstance(raw_eg, list):
            endgame_seeds = [str(x) for x in raw_eg if x]
        print(f"[Shard {args.shard}] Loaded {len(endgame_seeds)} endgame seeds (ratio={args.endgame_ratio:.2f})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(
        f"[Shard {args.shard}/{args.shards}] Phase A: {args.workers} workers x {args.play_minutes} min "
        f"(amber={args.amber_handicap_nodes}n vs pika={args.pika_handicap_nodes}n, selfplay={args.selfplay_nodes}n)",
        flush=True,
    )

    a_cfgs = []
    per_worker_store = max(200, int(args.max_relabel * 1.6 // max(1, args.workers)))
    for wi in range(args.workers):
        a_cfgs.append({
            "seed": args.seed + args.shard * 10007 + wi * 997,
            "amber_exe": args.amber_exe,
            "amber_nnue": args.amber_nnue,
            "pikafish_exe": args.pikafish_exe,
            "pikafish_nnue": args.pikafish_nnue,
            "blacklist": args.blacklist,
            "play_minutes": args.play_minutes,
            "max_store": per_worker_store,
            "amber_handicap_nodes": args.amber_handicap_nodes,
            "pika_handicap_nodes": args.pika_handicap_nodes,
            "selfplay_nodes": args.selfplay_nodes,
            "mode": args.mode,
            "endgame_seeds": endgame_seeds,
            "endgame_ratio": args.endgame_ratio,
        })

    all_cands: Dict[str, Dict] = {}
    all_stats: List[Dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(phase_a_worker, c) for c in a_cfgs]
        for f in concurrent.futures.as_completed(futs):
            cands, st = f.result()
            all_stats.append(st)
            for it in cands:
                k = fen_key(it["fen"])
                if k not in all_cands or it["abs_err_cp"] > all_cands[k]["abs_err_cp"]:
                    all_cands[k] = it

    stats = merge_stats(all_stats)
    t_a = time.time() - t0
    print(
        f"[Shard {args.shard}] Phase A done in {t_a:.1f}s: games={stats['games_total']} "
        f"(handicap {stats['handicap_w']}W/{stats['handicap_d']}D/{stats['handicap_l']}L), "
        f"checked={stats['positions_checked']}, unique_cands={len(all_cands)}, errors={stats['errors']}",
        flush=True,
    )

    # Selection policy: balanced endgame-enriched quotas vs DAgger hard-priority
    rng = random.Random(args.seed + args.shard * 31337)
    if args.mode == "balanced":
        quotas = [0.14, 0.16, 0.14, 0.12, 0.12, 0.11, 0.11, 0.10]
        buckets = {b: [] for b in range(8)}
        for v in all_cands.values():
            buckets[int(v["bucket"])].append(v)
        selected = []
        leftovers = {b: [] for b in range(8)}
        for b in range(8):
            blist = buckets[b]
            rng.shuffle(blist)
            q = int(round(args.max_relabel * quotas[b]))
            selected.extend(blist[:q])
            leftovers[b] = blist[q:]
        idx_map = {b: 0 for b in range(8)}
        while len(selected) < args.max_relabel:
            added = False
            for b in range(8):
                if len(selected) >= args.max_relabel:
                    break
                bi = idx_map[b]
                if bi < len(leftovers[b]):
                    selected.append(leftovers[b][bi])
                    idx_map[b] = bi + 1
                    added = True
            if not added:
                break
        rng.shuffle(selected)
    else:
        hard_list = [v for v in all_cands.values() if v["is_hard"]]
        norm_list = [v for v in all_cands.values() if not v["is_hard"]]
        hard_list.sort(key=lambda x: x["abs_err_cp"], reverse=True)
        rng.shuffle(norm_list)

        hard_cap = int(args.max_relabel * 0.80)
        selected = hard_list[:hard_cap]
        rem = args.max_relabel - len(selected)
        if rem > 0:
            selected.extend(norm_list[:rem])
        # If still under cap, pull remaining hard positions
        if len(selected) < args.max_relabel and len(hard_list) > hard_cap:
            extra = args.max_relabel - len(selected)
            selected.extend(hard_list[hard_cap:hard_cap + extra])

    print(
        f"[Shard {args.shard}] Phase B: relabeling {len(selected)} positions with Pikafish "
        f"go nodes {args.relabel_nodes} across {args.workers} workers",
        flush=True,
    )
    t_b0 = time.time()
    relabel_deadline = (time.monotonic() + args.max_relabel_minutes * 60.0) if args.max_relabel_minutes > 0.0 else 0.0
    chunks: List[List[Dict]] = [[] for _ in range(args.workers)]
    for i, it in enumerate(selected):
        chunks[i % args.workers].append(it)

    b_cfgs = [
        {
            "items": ch,
            "pikafish_exe": args.pikafish_exe,
            "pikafish_nnue": args.pikafish_nnue,
            "relabel_nodes": args.relabel_nodes,
            "relabel_deadline": relabel_deadline,
            "quiet_relabel": args.quiet_relabel,
        }
        for ch in chunks
    ]

    relabeled: List[Dict] = []
    pika_capture_skipped = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res_rows, res_skip in ex.map(phase_b_worker, b_cfgs):
            relabeled.extend(res_rows)
            pika_capture_skipped += res_skip

    t_b = time.time() - t_b0
    stats["pika_capture_skipped"] = pika_capture_skipped
    print(f"[Shard {args.shard}] Phase B done in {t_b:.1f}s: relabeled={len(relabeled)} pika_capture_skipped={pika_capture_skipped}", flush=True)

    schema = pa.schema([
        ("fen", pa.string()),
        ("cp", pa.int32()),
        ("wdl_w", pa.int32()),
        ("wdl_d", pa.int32()),
        ("wdl_l", pa.int32()),
        ("amber_static_cp", pa.int32()),
        ("abs_err_cp", pa.int32()),
        ("bucket", pa.int8()),
        ("is_hard", pa.bool_()),
        ("source", pa.string()),
    ])
    pq_path = out_dir / f"shard_{args.shard:02d}.parquet"
    if relabeled:
        table = pa.Table.from_pylist(relabeled, schema=schema)
    else:
        table = pa.Table.from_pylist([], schema=schema)
    pq.write_table(table, pq_path, compression="zstd")

    # Compute worst samples (true error vs Pikafish 40k nodes!)
    worst = sorted(
        relabeled,
        key=lambda r: abs(r["amber_static_cp"] - r["cp"]),
        reverse=True,
    )[:25]

    diag = {
        "shard": args.shard,
        "phase_a_sec": round(t_a, 1),
        "phase_b_sec": round(t_b, 1),
        "relabeled_rows": len(relabeled),
        "stats": stats,
        "worst_samples": [
            {
                "fen": w["fen"],
                "amber_static_cp": w["amber_static_cp"],
                "pika_cp": w["cp"],
                "true_err_cp": abs(w["amber_static_cp"] - w["cp"]),
                "bucket": w["bucket"],
                "source": w["source"],
            }
            for w in worst
        ],
    }
    diag_path = out_dir / f"diag_{args.shard:02d}.json"
    diag_path.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Shard {args.shard}] Wrote {pq_path.name} ({len(relabeled)} rows) & {diag_path.name}", flush=True)


if __name__ == "__main__":
    main()

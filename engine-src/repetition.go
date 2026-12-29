package main

// RepetitionScore returns a score from the side to move's perspective.
// A repeat wholly inside the search can break a cycle, but one earlier
// occurrence in the actual game is not enough to adjudicate a position.
func (pos *Position) RepetitionScore(ply int) (bool, int) {
	return pos.RepetitionScoreWithScratch(ply, nil)
}

func (pos *Position) copyBoardStateTo(dst *Position) {
	dst.Board = pos.Board
	dst.ColorBB = pos.ColorBB
	dst.RankOcc = pos.RankOcc
	dst.FileOcc = pos.FileOcc
	dst.KingSq = pos.KingSq
	dst.MajorCount = pos.MajorCount
	dst.MajorBB = pos.MajorBB
	dst.PieceBB = pos.PieceBB
	dst.Side = pos.Side
	dst.Halfmove = pos.Halfmove
	dst.Fullmove = pos.Fullmove
	dst.Hash = pos.Hash
	dst.StructHash = pos.StructHash
	dst.NonPawnHash = pos.NonPawnHash
	dst.GamePly = 0
	dst.nullPly = 0
}

func (pos *Position) classifyCycleFast(previous int, scratch *Position) int {
	// 1. O(k) pure perpetual-check fast path (~5ns, zero board copy).
	allCheck := [2]bool{true, true}
	side := pos.Side
	for i := pos.GamePly - 1; i >= previous; i-- {
		side ^= 1
		if !pos.HistoryCheck[i+1] {
			allCheck[side] = false
		}
	}
	if allCheck[pos.Side] && !allCheck[pos.Side^1] {
		return -ScoreRuleWin
	}
	if !allCheck[pos.Side] && allCheck[pos.Side^1] {
		return ScoreRuleWin
	}
	if allCheck[0] && allCheck[1] {
		return 0
	}

	// 2. Exact Xiangqi chase/check adjudication using a lightweight ~216-byte board copy
	// (instead of copying the 30 KB Position history arrays). Eliminates 2-fold perpetual-chase
	// 0 cp draw hallucinations while staying fast.
	conduct := pos.cycleConductWithScratch(previous, scratch)
	us, them := conduct[pos.Side].severity(), conduct[pos.Side^1].severity()
	if us > them {
		return -ScoreRuleWin
	}
	if us < them {
		return ScoreRuleWin
	}
	return 0
}

func (pos *Position) RepetitionScoreWithScratch(ply int, scratch *Position) (bool, int) {
	if pos.Halfmove < 4 {
		return false, 0
	}
	limit := max(pos.GamePly-int(pos.Halfmove), pos.nullPly)
	previous := -1
	// Neither player can return to the same board in just one move each.
	for i := pos.GamePly - 4; i >= limit; i -= 2 {
		if pos.HistoryHash[i] != pos.Hash {
			continue
		}
		if previous == -1 {
			previous = i
			continue
		}
		// Third occurrence. Like the renderer, classify only the last cycle.
		return true, pos.classifyCycleFast(previous, scratch)
	}
	if previous >= 0 && previous >= pos.GamePly-ply {
		return true, pos.classifyCycleFast(previous, scratch)
	}
	return false, 0
}

type repetitionConduct uint8

const (
	conductNone repetitionConduct = iota
	conductChase
	conductCheck
	conductCheckAndChase = conductCheck | conductChase
)

func (c repetitionConduct) severity() int {
	if c&conductCheck != 0 {
		return 2
	}
	return int(c)
}

// Replay from the repeated board, which is identical to the current board.
func (pos *Position) cycleConduct(previous int) [2]repetitionConduct {
	return pos.cycleConductWithScratch(previous, nil)
}

func (pos *Position) cycleConductWithScratch(previous int, scratch *Position) [2]repetitionConduct {
	replay := scratch
	if replay == nil {
		replay = new(Position)
	}
	pos.copyBoardStateTo(replay)
	var conduct [2]repetitionConduct
	var quiet [2]bool
	var before [MaxMoves]Move
	for i := previous; i < pos.GamePly; i++ {
		m, side := pos.UndoStack[i].Move, replay.Side
		check := pos.HistoryCheck[i+1]
		n := 0
		if !quiet[side] && !check {
			n = replay.GenPseudoMoves(&before, true)
		}
		// The scratch board needs space only for this move and two capture probes.
		replay.GamePly = 0
		if !replay.MakeMove(m) {
			return [2]repetitionConduct{}
		}
		if quiet[side] {
			continue
		}
		if check {
			conduct[side] |= conductCheck
			continue
		}
		// Test what the mover could capture if it moved again.
		replay.Side = side
		replay.Hash ^= ZobristSide
		chase := replay.newChase(m, before[:n])
		replay.Side ^= 1
		replay.Hash ^= ZobristSide
		if chase {
			conduct[side] |= conductChase
		} else {
			// Even one non-forcing move excludes perpetual conduct.
			conduct[side] = conductNone
			quiet[side] = true
			if quiet[side^1] {
				break
			}
		}
	}
	return conduct
}

// Mirror classifyMove in src/renderer/js/xiangqi.mjs. The before set contains
// pseudo-captures; both the new capture and any recapture must be legal.
func (pos *Position) newChase(played Move, before []Move) bool {
	var after [MaxMoves]Move
	n := pos.GenPseudoMoves(&after, true)
nextAttack:
	for _, m := range after[:n] {
		from, to := m.From(), m.To()
		attacker := PieceTypeOf(pos.Board[from])
		target := PieceTypeOf(pos.Board[to])
		if attacker == PtKing || attacker == PtSoldier || target == PtKing {
			continue
		}
		if target == PtSoldier && !hasCrossedRiver(PieceColor(pos.Board[to]), to/9) {
			continue
		}
		original := from
		if from == played.To() {
			original = played.From()
		}
		for _, old := range before {
			if old == NewMove(original, to) {
				continue nextAttack
			}
		}
		if !pos.MakeMove(m) {
			continue
		}
		// A less valuable attacker counts even against a protected target.
		rank := [...]int{PtAdvisor: 1, PtElephant: 1, PtHorse: 2, PtCannon: 2, PtChariot: 3, PtSoldier: 1}
		chase := rank[attacker] < rank[target] || !pos.legalRecaptureAt(to)
		pos.UnmakeMove(m)
		if chase {
			return true
		}
	}
	return false
}

func (pos *Position) legalRecaptureAt(to int) bool {
	var buf [MaxMoves]Move
	n := pos.GenPseudoMoves(&buf, true)
	for _, m := range buf[:n] {
		if m.To() == to && pos.MakeMove(m) {
			pos.UnmakeMove(m)
			return true
		}
	}
	return false
}

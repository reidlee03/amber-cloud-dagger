package main

import "math/bits"

// A capture on the far wing can look free until the defender closes the
// retreat file. Consider only legal, non-losing blocks, once per root move.
// This is a bounded preference between alternatives, never a pruning rule.
// The board is already in the position *after* the rook capture.
func (pos *Position) blockadeRisk(m Move) int {
	sq := m.To()
	if pos.HistoryCheck[pos.GamePly] || PieceTypeOf(pos.Board[sq]) != PtChariot {
		return 0
	}
	attacker := pos.Side ^ 1
	c := sq % 9
	if c >= 3 && c <= 5 || (attacker == ColorRed && sq >= 27) || (attacker == ColorBlack && sq < 63) {
		return 0
	}
	victim := pos.UndoStack[pos.GamePly-1].Captured
	if victim == EmptyPiece || PieceValue[PieceTypeOf(victim)] >= PieceValue[PtHorse] {
		return 0
	}
	var replies [MaxMoves]Move
	n := pos.GenPseudoMoves(&replies, false)
	risk := 0
	for _, reply := range replies[:n] {
		to := reply.To()
		if to%9 != c || to == sq || !pos.SeeGE(reply, 0) || !pos.MakeMove(reply) {
			continue
		}
		// A check can temporarily deny otherwise safe moves, so don't infer
		// lasting confinement from that position.
		if !pos.HistoryCheck[pos.GamePly] {
			risk = max(risk, pos.deepRookPenalty(sq))
		}
		pos.UnmakeMove(reply)
	}
	return min(80, risk)
}

// SafetyCorrection is a bounded addition to the NNUE score, from the mover's
// perspective. Call on non-check positions only. Most boards have no invader
// on either side's last three ranks and need only the open-cannon probes.
func (pos *Position) SafetyCorrection() int {
	red := pos.invasionScore(ColorRed, pos.ColorBB[ColorRed][0]&((1<<27)-1))
	black := pos.invasionScore(ColorBlack, pos.ColorBB[ColorBlack][0]>>63|pos.ColorBB[ColorBlack][1]<<1)
	score := max(-120, min(120, red-black))
	if pos.Side == ColorBlack {
		return -score
	}
	return score
}

func (pos *Position) invasionScore(side int, zone uint64) int {
	king := int(pos.KingSq[side^1])
	kr, kc := king/9, king%9
	openCannon := -1
	for f := FileFirstBlockerMask[kr][pos.FileOcc[kc]]; f != 0; f &= f - 1 {
		sq := bits.TrailingZeros16(f)*9 + kc
		if pos.Board[sq] == MakePiece(side, PtCannon) {
			openCannon = sq
			break
		}
	}
	if zone == 0 && openCannon < 0 {
		return 0
	}
	near, trapped := 0, 0
	for ; zone != 0; zone &= zone - 1 {
		sq := side*63 + bits.TrailingZeros64(zone)
		r, c := sq/9, sq%9
		switch PieceTypeOf(pos.Board[sq]) {
		case PtChariot:
			if r <= 1 || r >= 8 || c <= 2 || c >= 6 {
				// SeeGE uses Side for ownership. Restore it before scoring the other side.
				saved := pos.Side
				pos.Side = side
				penalty := pos.deepRookPenalty(sq)
				pos.Side = saved
				trapped += penalty
				if penalty >= 36 {
					continue
				}
			}
		case PtHorse, PtCannon:
		default:
			continue
		}
		if sq != openCannon && c >= kc-2 && c <= kc+2 {
			near++
		}
	}
	if near < 2 && openCannon < 0 {
		return -trapped
	}
	guards := 0
	base := side * 63
	for _, offset := range [...]int{3, 5, 13, 21, 23} {
		if pos.Board[base+offset] == MakePiece(side^1, PtAdvisor) {
			guards++
		}
	}
	missing := max(0, 2-guards)
	danger := 0
	if openCannon >= 0 {
		danger = 12 + 6*missing
		near++
	}
	if near >= 2 && missing > 0 {
		danger += (near - 1) * (12 + 10*missing)
	}
	return min(danger, 80) - trapped
}

// Empty squares are only candidates. Count actual non-losing moves, including
// captures and trades, and distinguish an exit from shuffling on the back rank.
func (pos *Position) deepRookPenalty(from int) int {
	r, c := from/9, from%9
	file, rank := pos.FileOcc[c], pos.RankOcc[r]
	vertical := FileQuietMask[r][file] | FileFirstBlockerMask[r][file]
	horizontal := RankQuietMask[c][rank] | RankFirstBlockerMask[c][rank]
	safe, exit := 0, false
	// A wing rook can shuffle between several safe squares in the same
	// pocket. Give credit for a usable way out, including access to the palace.
	onWing := c < 3 || c > 5
	for vertical != 0 || horizontal != 0 {
		var to int
		if vertical != 0 {
			row := bits.TrailingZeros16(vertical)
			if pos.Side == ColorRed {
				row = bits.Len16(vertical) - 1
			}
			vertical &^= 1 << row
			to = 9*row + c
		} else {
			to = 9*r + bits.TrailingZeros16(horizontal)
			horizontal &= horizontal - 1
		}
		if !pos.SeeGE(NewMove(from, to), 0) {
			continue
		}
		if p := pos.Board[to]; p != EmptyPiece && PieceValue[PieceTypeOf(p)] >= PieceValue[PtHorse] {
			return 0
		}
		safe++
		if to/9 >= 3 && to/9 <= 6 || to%9 >= 3 && to%9 <= 5 {
			exit = true
		}
		if safe >= 4 || !onWing && safe >= 3 || exit && safe >= 2 {
			return 0
		}
	}
	if onWing && !exit {
		return [...]int{96, 76, 56, 28}[safe]
	}
	penalty := [...]int{72, 40, 16}[safe]
	if exit || !pos.seeReply(pos.Side^1, from, PieceValue[PtChariot], 1) {
		penalty /= 2
	}
	return penalty
}

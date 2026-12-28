package main

const (
	mpStageTT          = 0
	mpStageGenCaptures = 1
	mpStageGoodCap     = 2
	mpStageKiller1     = 3
	mpStageKiller2     = 4
	mpStageCounter     = 5
	mpStageGenQuiets   = 6
	mpStageQuiets      = 7
	mpStageBadCap      = 8
	mpStageDone        = 9
)

// MovePicker yields pseudo-legal moves in staged priority order without generating
// or scoring quiet moves when an earlier TT move, good capture, or killer cuts off.
// Captures are ordered by MVV-LVA + capture history and SEE-checked lazily on pick.
type MovePicker struct {
	w              *Worker
	ply            int
	stage          int
	ttMove         Move
	k1             Move
	k2             Move
	cm             Move
	capCur         int
	capEnd         int
	badCur         int
	badEnd         int
	quietCur       int
	quietEnd       int
	skipQuiets     bool
	unsortedQuiets bool
}

func (mp *MovePicker) init(w *Worker, ply int, ttMove Move, prevMove Move) {
	mp.w = w
	mp.ply = ply
	mp.stage = mpStageTT
	mp.ttMove = ttMove
	mp.k1 = w.killers[ply][0]
	mp.k2 = w.killers[ply][1]
	if prevMove != NoMove {
		mp.cm = w.counters[prevMove.From()][prevMove.To()]
	} else {
		mp.cm = NoMove
	}
	mp.capCur = 0
	mp.capEnd = 0
	mp.badCur = 0
	mp.badEnd = 0
	mp.quietCur = 0
	mp.quietEnd = 0
	mp.skipQuiets = false
	mp.unsortedQuiets = false
}

// next returns the next pseudo-legal move, its ordering stage, and its ordering score.
func (mp *MovePicker) next() (Move, int, int32) {
	w := mp.w
	ply := mp.ply
	moves := &w.moveBuf[ply]
	scores := &w.scoreBuf[ply]

	for {
		switch mp.stage {
		case mpStageTT:
			mp.stage = mpStageGenCaptures
			if mp.ttMove != NoMove && w.pos.IsPseudoLegal(mp.ttMove) {
				return mp.ttMove, mpStageTT, 2_000_000_000
			}

		case mpStageGenCaptures:
			mp.capEnd = w.pos.GenPseudoMoves(moves, true)
			for i := 0; i < mp.capEnd; i++ {
				m := moves[i]
				if m == mp.ttMove {
					scores[i] = -2_000_000_000
					continue
				}
				scores[i] = w.captureSortScore(m)
			}
			mp.capCur = 0
			mp.badEnd = 0
			mp.stage = mpStageGoodCap

		case mpStageGoodCap:
			for mp.capCur < mp.capEnd {
				m := pickMove(moves, scores, mp.capCur, mp.capEnd)
				sc := scores[mp.capCur]
				mp.capCur++
				if m == mp.ttMove {
					continue
				}
				pt := PieceTypeOf(w.pos.Board[m.From()])
				victim := PieceTypeOf(w.pos.Board[m.To()])
				// Lazy SEE: only evaluate SEE when capturing a lower-value piece with a higher-value piece!
				if PieceValue[pt] <= PieceValue[victim] || w.pos.SeeGEFast(m, 0) {
					return m, mpStageGoodCap, 1_000_000_000 + sc
				}
				// Defer bad capture (SEE < 0) to the compact [0..badEnd) prefix.
				moves[mp.badEnd] = m
				scores[mp.badEnd] = -100_000_000 + sc
				mp.badEnd++
			}
			mp.stage = mpStageKiller1

		case mpStageKiller1:
			mp.stage = mpStageKiller2
			if !mp.skipQuiets && mp.k1 != NoMove && mp.k1 != mp.ttMove &&
				w.pos.Board[mp.k1.To()] == EmptyPiece && w.pos.IsPseudoLegal(mp.k1) {
				return mp.k1, mpStageKiller1, 900_000_000
			}

		case mpStageKiller2:
			mp.stage = mpStageCounter
			if !mp.skipQuiets && mp.k2 != NoMove && mp.k2 != mp.ttMove && mp.k2 != mp.k1 &&
				w.pos.Board[mp.k2.To()] == EmptyPiece && w.pos.IsPseudoLegal(mp.k2) {
				return mp.k2, mpStageKiller2, 850_000_000
			}

		case mpStageCounter:
			mp.stage = mpStageGenQuiets
			if !mp.skipQuiets && mp.cm != NoMove && mp.cm != mp.ttMove && mp.cm != mp.k1 && mp.cm != mp.k2 &&
				w.pos.Board[mp.cm.To()] == EmptyPiece && w.pos.IsPseudoLegal(mp.cm) {
				return mp.cm, mpStageCounter, 800_000_000
			}

		case mpStageGenQuiets:
			if mp.skipQuiets {
				mp.stage = mpStageBadCap
				mp.badCur = 0
				continue
			}
			start := mp.badEnd
			rawEnd := w.pos.GenQuietMovesAt(moves, start)
			side := w.pos.Side
			hist := &w.history[side]
			var c1Row *[ptToSize]int16
			var c2Row *[ptToSize]int16
			var c4Row *[ptToSize]int8
			if ply >= 1 && w.order.stack[ply-1] != 0 {
				c1Row = &w.order.cont1[side][w.order.stack[ply-1]]
			}
			if ply >= 2 && w.order.stack[ply-2] != 0 {
				c2Row = &w.order.cont2[side][w.order.stack[ply-2]]
			}
			if ply >= 4 && w.order.stack[ply-4] != 0 {
				c4Row = &w.order.cont4[side][w.order.stack[ply-4]]
			}
			var lpHist *[90][90]int16
			if ply < lowPlyMax {
				lpHist = &w.order.lowPlyHist[ply]
			}
			idx := start
			for i := start; i < rawEnd; i++ {
				m := moves[i]
				if m == mp.ttMove || m == mp.k1 || m == mp.k2 || m == mp.cm {
					continue
				}
				from := m.From()
				to := m.To()
				sc := hist[from][to]
				mi := int(denseMoveIdx[w.pos.Board[from]&15][to])
				if c1Row != nil {
					sc += int32(c1Row[mi])
				}
				if c2Row != nil {
					sc += int32(c2Row[mi])
				}
				if c4Row != nil {
					sc += int32(c4Row[mi]) * 64
				}
				if lpHist != nil {
					sc += int32(lpHist[from][to])
				}
				moves[idx] = m
				scores[idx] = sc
				idx++
			}
			mp.quietCur = start
			mp.quietEnd = idx
			mp.stage = mpStageQuiets

		case mpStageQuiets:
			if mp.skipQuiets || mp.quietCur >= mp.quietEnd {
				mp.stage = mpStageBadCap
				mp.badCur = 0
				continue
			}
			var m Move
			if mp.unsortedQuiets {
				m = moves[mp.quietCur]
			} else {
				m = pickMove(moves, scores, mp.quietCur, mp.quietEnd)
			}
			sc := scores[mp.quietCur]
			mp.quietCur++
			return m, mpStageQuiets, sc

		case mpStageBadCap:
			if mp.badCur >= mp.badEnd {
				mp.stage = mpStageDone
				return NoMove, mpStageDone, 0
			}
			// Already stored in descending MVV-LVA order as rejected from mpStageGoodCap!
			m := moves[mp.badCur]
			sc := scores[mp.badCur]
			mp.badCur++
			return m, mpStageBadCap, sc

		default:
			return NoMove, mpStageDone, 0
		}
	}
}

package main

// L3-friendly color-separated 3-ply continuation history (ply-1, -2, -4) using lossless dense
// Xiangqi piece-square indexing (348 slots instead of 631 -> 5.4x smaller per worker, ~1.28 MB/worker),
// low-ply history, capture history, and evaluation correction history.
const (
	ptToSize     = 348 // 0 = empty/null, 1..346 = all legal (pt,sq) per color, 347 = synthetic fallback
	corrHistSize = 16384
	corrHistMask = corrHistSize - 1
	corrScale    = 64
	corrMax      = 320 * corrScale
	lowPlyMax    = 4
)

// denseMoveIdx maps [piece (1..14)][sq (0..89)] -> dense index in [1..347].
var denseMoveIdx [16][90]uint16

func init() {
	for color := 0; color < 2; color++ {
		next := uint16(1)
		// 1. Chariot, Cannon, Horse: all 90 squares
		for _, pt := range [...]int{PtChariot, PtCannon, PtHorse} {
			p := MakePiece(color, pt)
			for sq := 0; sq < 90; sq++ {
				denseMoveIdx[p][sq] = next
				next++
			}
		}
		// 2. Soldier: 55 legal squares (crossed river: 45, own half: 5 files x 2 rows = 10)
		ps := MakePiece(color, PtSoldier)
		for sq := 0; sq < 90; sq++ {
			r, c := sq/9, sq%9
			legal := false
			if color == ColorRed {
				legal = r <= 4 || ((r == 5 || r == 6) && (c&1) == 0)
			} else {
				legal = r >= 5 || ((r == 3 || r == 4) && (c&1) == 0)
			}
			if legal {
				denseMoveIdx[ps][sq] = next
				next++
			} else {
				denseMoveIdx[ps][sq] = ptToSize - 1
			}
		}
		// Enumerate reachable destinations from the standard setup. Step tables
		// depend on init order and include squares unreachable by advisors/elephants.
		for _, pt := range [...]int{PtElephant, PtAdvisor, PtKing} {
			p := MakePiece(color, pt)
			for sq := 0; sq < 90; sq++ {
				denseMoveIdx[p][sq] = ptToSize - 1
			}
		}
		// Rows are measured from this side's home rank.
		add := func(pt, row int, files ...int) {
			if color == ColorRed {
				row = 9 - row
			}
			p := MakePiece(color, pt)
			for _, file := range files {
				denseMoveIdx[p][row*9+file] = next
				next++
			}
		}
		add(PtElephant, 0, 2, 6)
		add(PtElephant, 2, 0, 4, 8)
		add(PtElephant, 4, 2, 6)
		add(PtAdvisor, 0, 3, 5)
		add(PtAdvisor, 1, 4)
		add(PtAdvisor, 2, 3, 5)
		for row := 0; row < 3; row++ {
			add(PtKing, row, 3, 4, 5)
		}
	}
}

type moveHistory struct {
	stack      [MaxPly + 4]int
	cont1      [2][ptToSize][ptToSize]int16 // ply-1 (opponent's previous move)
	cont2      [2][ptToSize][ptToSize]int16 // ply-2 (our previous move)
	cont4      [2][ptToSize][ptToSize]int8  // ply-4 (our move 2 turns ago, scaled by 128)
	lowPlyHist [lowPlyMax][90][90]int16
	capture    [2][7][90][7]int16

	// Evaluation correction history tables (tracks systematic static-eval bias).
	structCorr  [2][corrHistSize]int16
	nonPawnCorr [2][2][corrHistSize]int16
	contCorr1   [2][ptToSize]int16
	contCorr2   [2][ptToSize]int16
}

func moveIndex(piece uint8, to int) int {
	return int(denseMoveIdx[piece&15][to])
}

func gravity(h *int16, bonus int32) {
	bonus = max(-2400, min(2400, bonus))
	cur := int32(*h)
	*h = int16(cur + bonus - cur*max(bonus, -bonus)/16384)
}

func gravityI8(h *int8, bonus int32) {
	// Scaled into [-127, +127] representing [-16256, +16256] (step = 128)
	cur := int32(*h) * 128
	b := max(-2400, min(2400, bonus))
	next := (cur + b - cur*max(b, -b)/16384) / 128
	if next > 127 {
		next = 127
	} else if next < -127 {
		next = -127
	}
	*h = int8(next)
}

func (o *moveHistory) contScore(side, ply, idx int) int32 {
	var v int32
	if ply >= 1 && o.stack[ply-1] != 0 {
		v += int32(o.cont1[side][o.stack[ply-1]][idx])
	}
	if ply >= 2 && o.stack[ply-2] != 0 {
		v += int32(o.cont2[side][o.stack[ply-2]][idx])
	}
	if ply >= 4 && o.stack[ply-4] != 0 {
		v += int32(o.cont4[side][o.stack[ply-4]][idx]) * 64
	}
	return v
}

func (o *moveHistory) contUpdate(side, ply, idx int, bonus int32) {
	if ply >= 1 && o.stack[ply-1] != 0 {
		gravity(&o.cont1[side][o.stack[ply-1]][idx], bonus)
	}
	if ply >= 2 && o.stack[ply-2] != 0 {
		gravity(&o.cont2[side][o.stack[ply-2]][idx], bonus)
	}
	if ply >= 4 && o.stack[ply-4] != 0 {
		gravityI8(&o.cont4[side][o.stack[ply-4]][idx], bonus*3/4)
	}
}

func (o *moveHistory) lowPlyScore(ply int, m Move) int32 {
	if ply < lowPlyMax {
		return int32(o.lowPlyHist[ply][m.From()][m.To()])
	}
	return 0
}

func (o *moveHistory) lowPlyUpdate(ply int, m Move, bonus int32) {
	if ply < lowPlyMax {
		gravity(&o.lowPlyHist[ply][m.From()][m.To()], bonus)
	}
}

func updateCorrEntry(entry *int16, scaledDiff int, weight int) {
	cur := int(*entry)
	next := (cur*(1024-weight) + scaledDiff*weight) / 1024
	if next > corrMax {
		next = corrMax
	} else if next < -corrMax {
		next = -corrMax
	}
	*entry = int16(next)
}

func (w *Worker) evalCorrection(ply int) int {
	side := w.pos.Side
	s := int(w.order.structCorr[side][w.pos.StructHash&corrHistMask]) * 3
	np0 := int(w.order.nonPawnCorr[side][0][w.pos.NonPawnHash[0]&corrHistMask]) * 2
	np1 := int(w.order.nonPawnCorr[side][1][w.pos.NonPawnHash[1]&corrHistMask]) * 2
	cc := 0
	if ply >= 1 && w.order.stack[ply-1] != 0 {
		cc += int(w.order.contCorr1[side][w.order.stack[ply-1]])
	}
	if ply >= 2 && w.order.stack[ply-2] != 0 {
		cc += int(w.order.contCorr2[side][w.order.stack[ply-2]])
	}
	corr := (s + np0 + np1 + cc) / (corrScale * 9)
	if corr > 320 {
		corr = 320
	} else if corr < -320 {
		corr = -320
	}
	return corr
}

func (w *Worker) updateEvalCorrection(ply, depth, diff int) {
	scaled := diff * corrScale
	if scaled > corrMax {
		scaled = corrMax
	} else if scaled < -corrMax {
		scaled = -corrMax
	}
	weight := min(depth*depth+1, 112)
	side := w.pos.Side
	updateCorrEntry(&w.order.structCorr[side][w.pos.StructHash&corrHistMask], scaled, weight)
	updateCorrEntry(&w.order.nonPawnCorr[side][0][w.pos.NonPawnHash[0]&corrHistMask], scaled, weight)
	updateCorrEntry(&w.order.nonPawnCorr[side][1][w.pos.NonPawnHash[1]&corrHistMask], scaled, weight)
	if ply >= 1 && w.order.stack[ply-1] != 0 {
		updateCorrEntry(&w.order.contCorr1[side][w.order.stack[ply-1]], scaled, weight)
	}
	if ply >= 2 && w.order.stack[ply-2] != 0 {
		updateCorrEntry(&w.order.contCorr2[side][w.order.stack[ply-2]], scaled, weight)
	}
}

func (w *Worker) updateCapture(m Move, bonus int32) {
	pt, victim := PieceTypeOf(w.pos.Board[m.From()]), PieceTypeOf(w.pos.Board[m.To()])
	gravity(&w.order.capture[w.pos.Side][pt][m.To()][victim], bonus)
}

func (w *Worker) captureHistory(m Move) int32 {
	pt, victim := PieceTypeOf(w.pos.Board[m.From()]), PieceTypeOf(w.pos.Board[m.To()])
	return int32(w.order.capture[w.pos.Side][pt][m.To()][victim])
}

// Fast MVV-LVA + capture history score (no SEE during capture generation; SEE is deferred lazily).
func (w *Worker) captureSortScore(m Move) int32 {
	pt, victim := PieceTypeOf(w.pos.Board[m.From()]), PieceTypeOf(w.pos.Board[m.To()])
	return int32(PieceValue[victim]*16-PieceValue[pt]) + int32(w.order.capture[w.pos.Side][pt][m.To()][victim])
}

// Legacy helper kept for ProbCut/tests using fast pinless SEE.
func (w *Worker) captureScore(m Move) int32 {
	pt, victim := PieceTypeOf(w.pos.Board[m.From()]), PieceTypeOf(w.pos.Board[m.To()])
	diff := int32(PieceValue[victim]*16-PieceValue[pt]) + int32(w.order.capture[w.pos.Side][pt][m.To()][victim])
	if PieceValue[pt] <= PieceValue[victim] || w.pos.SeeGEFast(m, 0) {
		return 1_000_000_000 + diff
	}
	return -100_000_000 + diff
}

package main

import (
	"fmt"
	"math/bits"
	"strconv"
	"strings"
)

const StartFEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1"

type UndoState struct {
	Captured    uint8
	Halfmove    uint16
	Move        Move
	PrevNull    uint16 // only used by a null move
	Hash        uint64
	StructHash  uint64
	NonPawnHash [2]uint64
}

type Position struct {
	Board       [90]uint8
	ColorBB     [2][2]uint64 // 90-bit occupancy bitboard per side ([0]: 0..63, [1]: 64..89)
	RankOcc     [10]uint16   // 9-bit occupancy per row
	FileOcc     [9]uint16    // 10-bit occupancy per col
	KingSq      [2]uint8
	MajorCount  [2]uint8      // Chariot + Horse + Cannon count
	MajorBB     [2][2]uint64  // Chariot + Horse + Cannon 90-bit bitboard per side
	PieceBB     [16][2]uint64 // Per-piece 90-bit bitboard (indexed by piece 1..15)
	Side        int
	Halfmove    uint16
	Fullmove    uint16
	Hash        uint64
	StructHash  uint64    // Zobrist hash of Kings, Advisors, Elephants, Soldiers
	NonPawnHash [2]uint64 // Zobrist hash of Red/Black attacking majors (Chariot/Horse/Cannon)

	// History stack for repetition & undo
	HistoryHash  [MaxGamePly]uint64
	HistoryCheck [MaxGamePly]bool // Whether the move arriving at [idx] gave check
	UndoStack    [MaxGamePly]UndoState
	GamePly      int
	nullPly      int // first position after the most recent null move, or 0
}

func (pos *Position) Clear() {
	*pos = Position{}
	pos.KingSq[0] = 85
	pos.KingSq[1] = 4
}

func (pos *Position) putPiece(p uint8, sq int) {
	color := PieceColor(p)
	pt := PieceTypeOf(p)
	r := int(SqRow[sq])
	c := int(SqCol[sq])

	pos.Board[sq] = p
	pos.ColorBB[color][sq>>6] |= uint64(1) << (sq & 63)
	pos.PieceBB[p][sq>>6] |= uint64(1) << (sq & 63)
	pos.RankOcc[r] |= uint16(1) << c
	pos.FileOcc[c] |= uint16(1) << r
	pos.Hash ^= ZobristPiece[p][sq]

	if pt == PtKing {
		pos.KingSq[color] = uint8(sq)
		pos.StructHash ^= ZobristPiece[p][sq]
	} else if pt == PtChariot || pt == PtHorse || pt == PtCannon {
		pos.MajorCount[color]++
		pos.MajorBB[color][sq>>6] |= uint64(1) << (sq & 63)
		pos.NonPawnHash[color] ^= ZobristPiece[p][sq]
	} else {
		pos.StructHash ^= ZobristPiece[p][sq]
	}
}

func (pos *Position) ParseFEN(fen string) error {
	pos.Clear()
	fields := strings.Fields(strings.TrimSpace(fen))
	if len(fields) == 0 {
		return fmt.Errorf("empty FEN")
	}
	rows := strings.Split(fields[0], "/")
	if len(rows) != 10 {
		return fmt.Errorf("invalid FEN rows: %d", len(rows))
	}

	for r := 0; r < 10; r++ {
		c := 0
		for i := 0; i < len(rows[r]); i++ {
			ch := rows[r][i]
			if ch >= '1' && ch <= '9' {
				c += int(ch - '0')
				continue
			}
			color := ColorRed
			upper := ch
			if ch >= 'a' && ch <= 'z' {
				color = ColorBlack
				upper = ch - 'a' + 'A'
			}
			var pt int
			switch upper {
			case 'K':
				pt = PtKing
			case 'A':
				pt = PtAdvisor
			case 'B', 'E':
				pt = PtElephant
			case 'N', 'H':
				pt = PtHorse
			case 'R':
				pt = PtChariot
			case 'C':
				pt = PtCannon
			case 'P':
				pt = PtSoldier
			default:
				return fmt.Errorf("invalid FEN piece %c", ch)
			}
			if c >= 9 {
				return fmt.Errorf("FEN row %d overflow", r)
			}
			pos.putPiece(MakePiece(color, pt), r*9+c)
			c++
		}
		if c != 9 {
			return fmt.Errorf("FEN row %d has %d cols", r, c)
		}
	}

	pos.Side = ColorRed
	if len(fields) >= 2 && (fields[1] == "b" || fields[1] == "B") {
		pos.Side = ColorBlack
		pos.Hash ^= ZobristSide
	}
	if len(fields) >= 5 {
		if hm, err := strconv.Atoi(fields[4]); err == nil && hm >= 0 {
			pos.Halfmove = uint16(hm)
		}
	}
	pos.Fullmove = 1
	if len(fields) >= 6 {
		if fm, err := strconv.Atoi(fields[5]); err == nil && fm > 0 {
			pos.Fullmove = uint16(fm)
		}
	}
	pos.GamePly = 0
	pos.HistoryHash[0] = pos.Hash
	pos.HistoryCheck[0] = pos.InCheck(pos.Side)
	return nil
}

// IsSquareAttackedBy uses precomputed rank/file blocker bitmasks + inverted step tables (~15 instructions, zero ray loops).
func (pos *Position) IsSquareAttackedBy(target int, byColor int) bool {
	tr := int(SqRow[target])
	tc := int(SqCol[target])
	rocc := pos.RankOcc[tr]
	focc := pos.FileOcc[tc]

	enemyChariot := MakePiece(byColor, PtChariot)
	enemyCannon := MakePiece(byColor, PtCannon)
	enemyKing := MakePiece(byColor, PtKing)
	enemyHorse := MakePiece(byColor, PtHorse)
	enemySoldier := MakePiece(byColor, PtSoldier)

	// 1. Rank first blockers (Chariot or horizontally-adjacent King)
	if m := uint32(RankFirstBlockerMask[tc][rocc]); m != 0 {
		for m != 0 {
			c := bits.TrailingZeros32(m)
			m &= m - 1
			p := pos.Board[tr*9+c]
			if p == enemyChariot {
				return true
			}
			if p == enemyKing && (c-tc == 1 || tc-c == 1) {
				return true
			}
		}
	}

	// 2. File first blockers (Chariot or Flying General / vertically-adjacent King)
	if m := uint32(FileFirstBlockerMask[tr][focc]); m != 0 {
		for m != 0 {
			r := bits.TrailingZeros32(m)
			m &= m - 1
			p := pos.Board[r*9+tc]
			if p == enemyChariot || p == enemyKing {
				return true
			}
		}
	}

	// 3. Rank second blockers (Cannon)
	if m := uint32(RankSecondBlockerMask[tc][rocc]); m != 0 {
		for m != 0 {
			c := bits.TrailingZeros32(m)
			m &= m - 1
			if pos.Board[tr*9+c] == enemyCannon {
				return true
			}
		}
	}

	// 4. File second blockers (Cannon)
	if m := uint32(FileSecondBlockerMask[tr][focc]); m != 0 {
		for m != 0 {
			r := bits.TrailingZeros32(m)
			m &= m - 1
			if pos.Board[r*9+tc] == enemyCannon {
				return true
			}
		}
	}

	// 5. Horse attacks (with leg block check)
	hCount := int(HorseAttackCount[target])
	hList := &HorseAttackFrom[target]
	for i := 0; i < hCount; i++ {
		hm := hList[i]
		if pos.Board[hm.Target] == enemyHorse && pos.Board[hm.Block] == EmptyPiece {
			return true
		}
	}

	// 6. Soldier attacks
	sCount := int(SoldierAttackCount[byColor][target])
	sList := &SoldierAttackFrom[byColor][target]
	for i := 0; i < sCount; i++ {
		if pos.Board[sList[i]] == enemySoldier {
			return true
		}
	}

	return false
}

func (pos *Position) InCheck(color int) bool {
	return pos.IsSquareAttackedBy(int(pos.KingSq[color]), color^1)
}

// MayGiveCheck is a conservative ~5ns pre-MakeMove filter: if it returns false,
// move m CANNOT deliver direct, discovered, cannon-mount, or horse-unblock check
// to the opponent king. Used to safely prune late quiet moves without MakeMove/UnmakeMove.
func (pos *Position) MayGiveCheck(m Move) bool {
	oppKing := int(pos.KingSq[pos.Side^1])
	kr := int(SqRow[oppKing])
	kc := int(SqCol[oppKing])
	from := m.From()
	to := m.To()
	fr, fc := int(SqRow[from]), int(SqCol[from])
	tr, tc := int(SqRow[to]), int(SqCol[to])

	// 1. Any move starting or landing on oppKing's rank/file can give direct chariot/cannon check,
	// discovered rook/cannon/flying-king check, or form a new cannon mount!
	if fr == kr || fc == kc || tr == kr || tc == kc {
		return true
	}

	// 2. Direct horse check (|dr|+|dc| == 3 with dr!=0, dc!=0) or soldier check (|dr|+|dc| == 1, already covered above since either tr==kr or tc==kc)
	dr := tr - kr
	if dr < 0 {
		dr = -dr
	}
	dc := tc - kc
	if dc < 0 {
		dc = -dc
	}
	if dr+dc == 3 {
		if PieceTypeOf(pos.Board[from]) == PtHorse {
			return true
		}
	}

	// 3. Discovered horse check (moving a blocker off one of the 4 horse-leg squares adjacent to oppKing?
	// Wait: a horse-leg square adjacent to oppKing has |fr-kr|+|fc-kc| == 1, which ALREADY has fr==kr || fc==kc!
	// No: a horse leg is diagonally adjacent (|fr-kr|==1 && |fc-kc|==1)!
	// Check if 'from' is diagonally adjacent to oppKing (unblocking a friendly horse check!).
	fdr := fr - kr
	if fdr < 0 {
		fdr = -fdr
	}
	fdc := fc - kc
	if fdc < 0 {
		fdc = -fdc
	}
	return fdr == 1 && fdc == 1
}

// GenPseudoMoves appends pseudo-legal moves into buf and returns the count.
// When capturesOnly is true, only captures are emitted (for fast Quiescence Search).
func (pos *Position) GenPseudoMoves(buf *[MaxMoves]Move, capturesOnly bool) int {
	n := 0
	side := pos.Side
	oppKing := MakePiece(side^1, PtKing)

	for half := 0; half < 2; half++ {
		bb := pos.ColorBB[side][half]
		baseSq := half * 64
		for bb != 0 {
			bitIdx := bits.TrailingZeros64(bb)
			bb &= bb - 1
			from := baseSq + bitIdx
			p := pos.Board[from]
			pt := PieceTypeOf(p)
			r := int(SqRow[from])
			c := int(SqCol[from])

			switch pt {
			case PtChariot:
				rocc := pos.RankOcc[r]
				focc := pos.FileOcc[c]
				// Rank captures
				for m := uint32(RankFirstBlockerMask[c][rocc]); m != 0; m &= m - 1 {
					cc := bits.TrailingZeros32(m)
					to := r*9 + cc
					if PieceColor(pos.Board[to]) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}
				// File captures
				for m := uint32(FileFirstBlockerMask[r][focc]); m != 0; m &= m - 1 {
					rr := bits.TrailingZeros32(m)
					to := rr*9 + c
					if PieceColor(pos.Board[to]) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}
				if !capturesOnly {
					for m := uint32(RankQuietMask[c][rocc]); m != 0; m &= m - 1 {
						cc := bits.TrailingZeros32(m)
						buf[n] = NewMove(from, r*9+cc)
						n++
					}
					for m := uint32(FileQuietMask[r][focc]); m != 0; m &= m - 1 {
						rr := bits.TrailingZeros32(m)
						buf[n] = NewMove(from, rr*9+c)
						n++
					}
				}

			case PtCannon:
				rocc := pos.RankOcc[r]
				focc := pos.FileOcc[c]
				// Rank captures (second blocker!)
				for m := uint32(RankSecondBlockerMask[c][rocc]); m != 0; m &= m - 1 {
					cc := bits.TrailingZeros32(m)
					to := r*9 + cc
					if PieceColor(pos.Board[to]) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}
				// File captures (second blocker!)
				for m := uint32(FileSecondBlockerMask[r][focc]); m != 0; m &= m - 1 {
					rr := bits.TrailingZeros32(m)
					to := rr*9 + c
					if PieceColor(pos.Board[to]) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}
				if !capturesOnly {
					for m := uint32(RankQuietMask[c][rocc]); m != 0; m &= m - 1 {
						cc := bits.TrailingZeros32(m)
						buf[n] = NewMove(from, r*9+cc)
						n++
					}
					for m := uint32(FileQuietMask[r][focc]); m != 0; m &= m - 1 {
						rr := bits.TrailingZeros32(m)
						buf[n] = NewMove(from, rr*9+c)
						n++
					}
				}

			case PtHorse:
				cnt := int(HorseMoveCount[from])
				list := &HorseMoves[from]
				for i := 0; i < cnt; i++ {
					hm := list[i]
					if pos.Board[hm.Block] != EmptyPiece {
						continue
					}
					to := int(hm.Target)
					tp := pos.Board[to]
					if tp == EmptyPiece {
						if !capturesOnly {
							buf[n] = NewMove(from, to)
							n++
						}
					} else if PieceColor(tp) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}

			case PtSoldier:
				cnt := int(SoldierMoveCount[side][from])
				list := &SoldierMoves[side][from]
				for i := 0; i < cnt; i++ {
					to := int(list[i])
					tp := pos.Board[to]
					if tp == EmptyPiece {
						if !capturesOnly {
							buf[n] = NewMove(from, to)
							n++
						}
					} else if PieceColor(tp) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}

			case PtElephant:
				cnt := int(ElephantMoveCount[side][from])
				list := &ElephantMoves[side][from]
				for i := 0; i < cnt; i++ {
					em := list[i]
					if pos.Board[em.Block] != EmptyPiece {
						continue
					}
					to := int(em.Target)
					tp := pos.Board[to]
					if tp == EmptyPiece {
						if !capturesOnly {
							buf[n] = NewMove(from, to)
							n++
						}
					} else if PieceColor(tp) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}

			case PtAdvisor:
				cnt := int(AdvisorMoveCount[side][from])
				list := &AdvisorMoves[side][from]
				for i := 0; i < cnt; i++ {
					to := int(list[i])
					tp := pos.Board[to]
					if tp == EmptyPiece {
						if !capturesOnly {
							buf[n] = NewMove(from, to)
							n++
						}
					} else if PieceColor(tp) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}

			case PtKing:
				cnt := int(KingMoveCount[side][from])
				list := &KingMoves[side][from]
				for i := 0; i < cnt; i++ {
					to := int(list[i])
					tp := pos.Board[to]
					if tp == EmptyPiece {
						if !capturesOnly {
							buf[n] = NewMove(from, to)
							n++
						}
					} else if PieceColor(tp) != side {
						buf[n] = NewMove(from, to)
						n++
					}
				}
				// Flying general direct capture (only possible in synthetic positions)
				for m := uint32(FileFirstBlockerMask[r][pos.FileOcc[c]]); m != 0; m &= m - 1 {
					rr := bits.TrailingZeros32(m)
					to := rr*9 + c
					if pos.Board[to] == oppKing {
						buf[n] = NewMove(from, to)
						n++
					}
				}
			}
		}
	}
	return n
}

// GenQuietMoves generates ONLY quiet (non-capture) pseudo-legal moves into buf.
func (pos *Position) GenQuietMoves(buf *[MaxMoves]Move) int {
	return pos.GenQuietMovesAt(buf, 0)
}

// GenQuietMovesAt appends ONLY quiet (non-capture) pseudo-legal moves into buf starting at start,
// returning the new end index. Avoids temporary stack buffers in the staged MovePicker.
func (pos *Position) GenQuietMovesAt(buf *[MaxMoves]Move, start int) int {
	n := start
	side := pos.Side

	for half := 0; half < 2; half++ {
		bb := pos.ColorBB[side][half]
		baseSq := half * 64
		for bb != 0 {
			bitIdx := bits.TrailingZeros64(bb)
			bb &= bb - 1
			from := baseSq + bitIdx
			p := pos.Board[from]
			pt := PieceTypeOf(p)
			r := int(SqRow[from])
			c := int(SqCol[from])

			switch pt {
			case PtChariot, PtCannon:
				rocc := pos.RankOcc[r]
				focc := pos.FileOcc[c]
				for m := uint32(RankQuietMask[c][rocc]); m != 0; m &= m - 1 {
					cc := bits.TrailingZeros32(m)
					buf[n] = NewMove(from, r*9+cc)
					n++
				}
				for m := uint32(FileQuietMask[r][focc]); m != 0; m &= m - 1 {
					rr := bits.TrailingZeros32(m)
					buf[n] = NewMove(from, rr*9+c)
					n++
				}

			case PtHorse:
				cnt := int(HorseMoveCount[from])
				list := &HorseMoves[from]
				for i := 0; i < cnt; i++ {
					hm := list[i]
					if pos.Board[hm.Block] == EmptyPiece && pos.Board[hm.Target] == EmptyPiece {
						buf[n] = NewMove(from, int(hm.Target))
						n++
					}
				}

			case PtSoldier:
				cnt := int(SoldierMoveCount[side][from])
				list := &SoldierMoves[side][from]
				for i := 0; i < cnt; i++ {
					to := int(list[i])
					if pos.Board[to] == EmptyPiece {
						buf[n] = NewMove(from, to)
						n++
					}
				}

			case PtElephant:
				cnt := int(ElephantMoveCount[side][from])
				list := &ElephantMoves[side][from]
				for i := 0; i < cnt; i++ {
					em := list[i]
					if pos.Board[em.Block] == EmptyPiece && pos.Board[em.Target] == EmptyPiece {
						buf[n] = NewMove(from, int(em.Target))
						n++
					}
				}

			case PtAdvisor:
				cnt := int(AdvisorMoveCount[side][from])
				list := &AdvisorMoves[side][from]
				for i := 0; i < cnt; i++ {
					to := int(list[i])
					if pos.Board[to] == EmptyPiece {
						buf[n] = NewMove(from, to)
						n++
					}
				}

			case PtKing:
				cnt := int(KingMoveCount[side][from])
				list := &KingMoves[side][from]
				for i := 0; i < cnt; i++ {
					to := int(list[i])
					if pos.Board[to] == EmptyPiece {
						buf[n] = NewMove(from, to)
						n++
					}
				}
			}
		}
	}
	return n
}

// IsPseudoLegal checks whether m is a valid pseudo-legal move in the current position.
func (pos *Position) IsPseudoLegal(m Move) bool {
	if m == NoMove {
		return false
	}
	from := m.From()
	to := m.To()
	if from >= 90 || to >= 90 || from == to {
		return false
	}
	p := pos.Board[from]
	side := pos.Side
	if p == EmptyPiece || PieceColor(p) != side {
		return false
	}
	capP := pos.Board[to]
	if capP != EmptyPiece && PieceColor(capP) == side {
		return false
	}

	pt := PieceTypeOf(p)
	fr, fc := int(SqRow[from]), int(SqCol[from])
	tr, tc := int(SqRow[to]), int(SqCol[to])

	switch pt {
	case PtChariot:
		if fr == tr {
			rocc := pos.RankOcc[fr]
			if capP == EmptyPiece {
				return (RankQuietMask[fc][rocc] & (uint16(1) << tc)) != 0
			}
			return (RankFirstBlockerMask[fc][rocc] & (uint16(1) << tc)) != 0
		}
		if fc == tc {
			focc := pos.FileOcc[fc]
			if capP == EmptyPiece {
				return (FileQuietMask[fr][focc] & (uint16(1) << tr)) != 0
			}
			return (FileFirstBlockerMask[fr][focc] & (uint16(1) << tr)) != 0
		}
		return false

	case PtCannon:
		if fr == tr {
			rocc := pos.RankOcc[fr]
			if capP == EmptyPiece {
				return (RankQuietMask[fc][rocc] & (uint16(1) << tc)) != 0
			}
			return (RankSecondBlockerMask[fc][rocc] & (uint16(1) << tc)) != 0
		}
		if fc == tc {
			focc := pos.FileOcc[fc]
			if capP == EmptyPiece {
				return (FileQuietMask[fr][focc] & (uint16(1) << tr)) != 0
			}
			return (FileSecondBlockerMask[fr][focc] & (uint16(1) << tr)) != 0
		}
		return false

	case PtHorse:
		cnt := int(HorseMoveCount[from])
		list := &HorseMoves[from]
		for i := 0; i < cnt; i++ {
			if int(list[i].Target) == to {
				return pos.Board[list[i].Block] == EmptyPiece
			}
		}
		return false

	case PtSoldier:
		cnt := int(SoldierMoveCount[side][from])
		list := &SoldierMoves[side][from]
		for i := 0; i < cnt; i++ {
			if int(list[i]) == to {
				return true
			}
		}
		return false

	case PtElephant:
		cnt := int(ElephantMoveCount[side][from])
		list := &ElephantMoves[side][from]
		for i := 0; i < cnt; i++ {
			if int(list[i].Target) == to {
				return pos.Board[list[i].Block] == EmptyPiece
			}
		}
		return false

	case PtAdvisor:
		cnt := int(AdvisorMoveCount[side][from])
		list := &AdvisorMoves[side][from]
		for i := 0; i < cnt; i++ {
			if int(list[i]) == to {
				return true
			}
		}
		return false

	case PtKing:
		cnt := int(KingMoveCount[side][from])
		list := &KingMoves[side][from]
		for i := 0; i < cnt; i++ {
			if int(list[i]) == to {
				return true
			}
		}
		if fc == tc && capP == MakePiece(side^1, PtKing) {
			return (FileFirstBlockerMask[fr][pos.FileOcc[fc]] & (uint16(1) << tr)) != 0
		}
		return false
	}
	return false
}

// MakeMove applies m. If m leaves the mover's King in check, it immediately reverts and returns false.
func (pos *Position) MakeMove(m Move) bool {
	from := m.From()
	to := m.To()
	p := pos.Board[from]
	capP := pos.Board[to]
	side := pos.Side
	opp := side ^ 1

	fr, fc := int(SqRow[from]), int(SqCol[from])
	tr, tc := int(SqRow[to]), int(SqCol[to])

	// Save undo state
	gp := pos.GamePly
	pos.UndoStack[gp] = UndoState{
		Captured:    capP,
		Halfmove:    pos.Halfmove,
		Move:        m,
		Hash:        pos.Hash,
		StructHash:  pos.StructHash,
		NonPawnHash: pos.NonPawnHash,
	}

	// Remove p from 'from'
	pos.Board[from] = EmptyPiece
	pos.ColorBB[side][from>>6] &^= uint64(1) << (from & 63)
	pos.RankOcc[fr] &^= uint16(1) << fc
	pos.FileOcc[fc] &^= uint16(1) << fr

	h := pos.Hash ^ ZobristPiece[p][from] ^ ZobristPiece[p][to] ^ ZobristSide

	// Handle capture at 'to'
	if capP != EmptyPiece {
		pos.ColorBB[opp][to>>6] &^= uint64(1) << (to & 63)
		h ^= ZobristPiece[capP][to]
		capPt := PieceTypeOf(capP)
		if capPt == PtChariot || capPt == PtHorse || capPt == PtCannon {
			pos.MajorCount[opp]--
			pos.MajorBB[opp][to>>6] &^= uint64(1) << (to & 63)
		}
	} else {
		pos.RankOcc[tr] |= uint16(1) << tc
		pos.FileOcc[tc] |= uint16(1) << tr
	}

	// Place p on 'to'
	pos.Board[to] = p
	pos.ColorBB[side][to>>6] |= uint64(1) << (to & 63)
	movedPt := PieceTypeOf(p)
	if movedPt == PtKing {
		pos.KingSq[side] = uint8(to)
	}

	// Legality check: when not already in check and not moving the King, a move can only
	// expose our King if it leaves/enters our King's rank/file (rook/cannon/flying-king)
	// or leaves a diagonally adjacent horse-leg square (|fr-okr|==1 && |fc-okc|==1).
	ownKing := int(pos.KingSq[side])
	needSelfCheck := pos.HistoryCheck[gp] || movedPt == PtKing
	if !needSelfCheck {
		okr, okc := int(SqRow[ownKing]), int(SqCol[ownKing])
		if fr == okr || fc == okc || tr == okr || tc == okc {
			needSelfCheck = true
		} else {
			dr := fr - okr
			if dr < 0 {
				dr = -dr
			}
			dc := fc - okc
			if dc < 0 {
				dc = -dc
			}
			if dr == 1 && dc == 1 {
				needSelfCheck = true
			}
		}
	}
	if needSelfCheck && pos.IsSquareAttackedBy(ownKing, opp) {
		// Fast inline revert
		if movedPt == PtKing {
			pos.KingSq[side] = uint8(from)
		}
		pos.ColorBB[side][to>>6] &^= uint64(1) << (to & 63)
		pos.ColorBB[side][from>>6] |= uint64(1) << (from & 63)
		pos.Board[from] = p
		pos.Board[to] = capP
		pos.RankOcc[fr] |= uint16(1) << fc
		pos.FileOcc[fc] |= uint16(1) << fr
		if capP != EmptyPiece {
			pos.ColorBB[opp][to>>6] |= uint64(1) << (to & 63)
			capPt := PieceTypeOf(capP)
			if capPt == PtChariot || capPt == PtHorse || capPt == PtCannon {
				pos.MajorCount[opp]++
				pos.MajorBB[opp][to>>6] |= uint64(1) << (to & 63)
			}
		} else {
			pos.RankOcc[tr] &^= uint16(1) << tc
			pos.FileOcc[tc] &^= uint16(1) << tr
		}
		return false
	}

	pos.Hash = h
	pos.PieceBB[p][from>>6] &^= uint64(1) << (from & 63)
	pos.PieceBB[p][to>>6] |= uint64(1) << (to & 63)
	if movedPt == PtChariot || movedPt == PtHorse || movedPt == PtCannon {
		pos.MajorBB[side][from>>6] &^= uint64(1) << (from & 63)
		pos.MajorBB[side][to>>6] |= uint64(1) << (to & 63)
		pos.NonPawnHash[side] ^= ZobristPiece[p][from] ^ ZobristPiece[p][to]
	} else {
		pos.StructHash ^= ZobristPiece[p][from] ^ ZobristPiece[p][to]
	}
	if capP != EmptyPiece {
		pos.PieceBB[capP][to>>6] &^= uint64(1) << (to & 63)
		capPt := PieceTypeOf(capP)
		if capPt == PtChariot || capPt == PtHorse || capPt == PtCannon {
			pos.NonPawnHash[opp] ^= ZobristPiece[capP][to]
		} else {
			pos.StructHash ^= ZobristPiece[capP][to]
		}
	}
	pos.Side = opp
	if capP != EmptyPiece {
		pos.Halfmove = 0
	} else {
		pos.Halfmove++
	}
	if side == ColorBlack {
		pos.Fullmove++
	}
	pos.GamePly = gp + 1
	pos.HistoryHash[gp+1] = h
	oppKing := int(pos.KingSq[opp])
	kr, kc := int(SqRow[oppKing]), int(SqCol[oppKing])
	mayGiveCheck := fr == kr || fc == kc || tr == kr || tc == kc
	if !mayGiveCheck {
		if movedPt == PtHorse {
			dr := tr - kr
			if dr < 0 {
				dr = -dr
			}
			dc := tc - kc
			if dc < 0 {
				dc = -dc
			}
			if dr+dc == 3 {
				mayGiveCheck = true
			}
		}
		if !mayGiveCheck {
			fdr := fr - kr
			if fdr < 0 {
				fdr = -fdr
			}
			fdc := fc - kc
			if fdc < 0 {
				fdc = -fdc
			}
			if fdr == 1 && fdc == 1 {
				mayGiveCheck = true
			}
		}
	}
	if mayGiveCheck {
		pos.HistoryCheck[gp+1] = pos.IsSquareAttackedBy(oppKing, side)
	} else {
		pos.HistoryCheck[gp+1] = false
	}
	return true
}

func (pos *Position) UnmakeMove(m Move) {
	from := m.From()
	to := m.To()
	gp := pos.GamePly - 1
	pos.GamePly = gp
	u := pos.UndoStack[gp]

	opp := pos.Side
	side := opp ^ 1
	pos.Side = side
	pos.Hash = u.Hash
	pos.StructHash = u.StructHash
	pos.NonPawnHash = u.NonPawnHash
	pos.Halfmove = u.Halfmove
	if side == ColorBlack {
		pos.Fullmove--
	}

	p := pos.Board[to]
	capP := u.Captured
	fr, fc := int(SqRow[from]), int(SqCol[from])
	tr, tc := int(SqRow[to]), int(SqCol[to])

	movedPt := PieceTypeOf(p)
	if movedPt == PtKing {
		pos.KingSq[side] = uint8(from)
	} else if movedPt == PtChariot || movedPt == PtHorse || movedPt == PtCannon {
		pos.MajorBB[side][to>>6] &^= uint64(1) << (to & 63)
		pos.MajorBB[side][from>>6] |= uint64(1) << (from & 63)
	}
	pos.ColorBB[side][to>>6] &^= uint64(1) << (to & 63)
	pos.ColorBB[side][from>>6] |= uint64(1) << (from & 63)
	pos.PieceBB[p][to>>6] &^= uint64(1) << (to & 63)
	pos.PieceBB[p][from>>6] |= uint64(1) << (from & 63)
	pos.Board[from] = p
	pos.Board[to] = capP
	pos.RankOcc[fr] |= uint16(1) << fc
	pos.FileOcc[fc] |= uint16(1) << fr

	if capP != EmptyPiece {
		pos.ColorBB[opp][to>>6] |= uint64(1) << (to & 63)
		pos.PieceBB[capP][to>>6] |= uint64(1) << (to & 63)
		capPt := PieceTypeOf(capP)
		if capPt == PtChariot || capPt == PtHorse || capPt == PtCannon {
			pos.MajorCount[opp]++
			pos.MajorBB[opp][to>>6] |= uint64(1) << (to & 63)
		}
	} else {
		pos.RankOcc[tr] &^= uint16(1) << tc
		pos.FileOcc[tc] &^= uint16(1) << tr
	}
}

func (pos *Position) MakeNullMove() {
	gp := pos.GamePly
	pos.UndoStack[gp] = UndoState{
		Halfmove: pos.Halfmove,
		PrevNull: uint16(pos.nullPly),
		Hash:     pos.Hash,
	}
	pos.Side ^= 1
	pos.Hash ^= ZobristSide
	// Passing is a search hypothesis. Do not advance the no-capture clock
	// or allow repetitions to span this artificial change of side.
	pos.nullPly = gp + 1
	pos.GamePly = gp + 1
	pos.HistoryHash[gp+1] = pos.Hash
	pos.HistoryCheck[gp+1] = false
}

func (pos *Position) UnmakeNullMove() {
	gp := pos.GamePly - 1
	pos.GamePly = gp
	u := pos.UndoStack[gp]
	pos.Side ^= 1
	pos.nullPly = int(u.PrevNull)
	pos.Hash = u.Hash
	pos.Halfmove = u.Halfmove
}

// A one-step advance from these squares cannot expose a king that is safe:
// neither square is on a king ray and the origin cannot block a horse leg.
var safeAdvance [2][90][2]uint64

func init() {
	for king := 0; king < 90; king++ {
		for from := 0; from < 90; from++ {
			if from%9 == king%9 {
				continue
			}
			row := from / 9
			if row > 0 && row <= king/9-2 {
				safeAdvance[ColorRed][king][from>>6] |= uint64(1) << (from & 63)
			}
			if row < 9 && row >= king/9+2 {
				safeAdvance[ColorBlack][king][from>>6] |= uint64(1) << (from & 63)
			}
		}
	}
}

// HasLegalMove stops at the first legal move without allocating a move list.
func (pos *Position) HasLegalMove() bool {
	if !pos.HistoryCheck[pos.GamePly] {
		side := pos.Side
		safe := &safeAdvance[side][pos.KingSq[side]]
		step := [2]int{-9, 9}[side]
		for half := 0; half < 2; half++ {
			for bb := pos.ColorBB[side][half] & safe[half]; bb != 0; bb &= bb - 1 {
				from := half*64 + bits.TrailingZeros64(bb)
				switch PieceTypeOf(pos.Board[from]) {
				case PtSoldier, PtChariot, PtCannon:
					if pos.Board[from+step] == EmptyPiece {
						return true
					}
				}
			}
		}
	}
	var buf [MaxMoves]Move
	n := pos.GenPseudoMoves(&buf, false)
	for _, m := range buf[:n] {
		if pos.MakeMove(m) {
			pos.UnmakeMove(m)
			return true
		}
	}
	return false
}

func (pos *Position) GenLegalMoves() []Move {
	var buf [MaxMoves]Move
	n := pos.GenPseudoMoves(&buf, false)
	out := make([]Move, 0, n)
	for i := 0; i < n; i++ {
		m := buf[i]
		if pos.MakeMove(m) {
			out = append(out, m)
			pos.UnmakeMove(m)
		}
	}
	return out
}

func (pos *Position) Perft(depth int) uint64 {
	if depth <= 0 {
		return 1
	}
	var buf [MaxMoves]Move
	n := pos.GenPseudoMoves(&buf, false)
	var nodes uint64
	if depth == 1 {
		for i := 0; i < n; i++ {
			if pos.MakeMove(buf[i]) {
				nodes++
				pos.UnmakeMove(buf[i])
			}
		}
		return nodes
	}
	for i := 0; i < n; i++ {
		m := buf[i]
		if pos.MakeMove(m) {
			nodes += pos.Perft(depth - 1)
			pos.UnmakeMove(m)
		}
	}
	return nodes
}

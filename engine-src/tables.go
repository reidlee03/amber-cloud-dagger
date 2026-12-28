package main

type BlockMove struct {
	Target uint8
	Block  uint8
}

var (
	ZobristPiece [16][90]uint64
	ZobristSide  uint64

	SqRow [90]uint8
	SqCol [90]uint8

	KingMoves     [2][90][4]uint8
	KingMoveCount [2][90]uint8

	AdvisorMoves     [2][90][4]uint8
	AdvisorMoveCount [2][90]uint8

	ElephantMoves     [2][90][4]BlockMove
	ElephantMoveCount [2][90]uint8

	HorseMoves     [90][8]BlockMove
	HorseMoveCount [90]uint8

	HorseAttackFrom  [90][8]BlockMove
	HorseAttackCount [90]uint8

	SoldierMoves     [2][90][3]uint8
	SoldierMoveCount [2][90]uint8

	SoldierAttackFrom  [2][90][3]uint8
	SoldierAttackCount [2][90]uint8

	// Rank (9 squares: mask 0..511) and File (10 squares: mask 0..1023) sliding bitmasks.
	RankQuietMask         [9][512]uint16
	RankFirstBlockerMask  [9][512]uint16
	RankSecondBlockerMask [9][512]uint16

	FileQuietMask         [10][1024]uint16
	FileFirstBlockerMask  [10][1024]uint16
	FileSecondBlockerMask [10][1024]uint16
)

func init() {
	initZobrist()
	initCoordTables()
	initStepTables()
	initSlideTables()
}

func splitMix64(state *uint64) uint64 {
	*state += 0x9E3779B97F4A7C15
	z := *state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func initZobrist() {
	seed := uint64(0x59494A494E475851) // "YIJINGXQ"
	for p := 1; p < 16; p++ {
		for sq := 0; sq < 90; sq++ {
			ZobristPiece[p][sq] = splitMix64(&seed)
		}
	}
	ZobristSide = splitMix64(&seed)
}

func initCoordTables() {
	for sq := 0; sq < 90; sq++ {
		SqRow[sq] = uint8(sq / 9)
		SqCol[sq] = uint8(sq % 9)
	}
}

func inPalace(color, r, c int) bool {
	if c < 3 || c > 5 {
		return false
	}
	if color == ColorRed {
		return r >= 7 && r <= 9
	}
	return r >= 0 && r <= 2
}

func inOwnHalf(color, r int) bool {
	if color == ColorRed {
		return r >= 5
	}
	return r <= 4
}

func hasCrossedRiver(color, r int) bool {
	if color == ColorRed {
		return r <= 4
	}
	return r >= 5
}

func initStepTables() {
	orth := [4][2]int{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}
	diag := [4][2]int{{-1, -1}, {-1, 1}, {1, -1}, {1, 1}}
	eleSteps := [4][2]int{{-2, -2}, {-2, 2}, {2, -2}, {2, 2}}
	horseSteps := [8][4]int{
		{-2, -1, -1, 0},
		{-2, 1, -1, 0},
		{-1, -2, 0, -1},
		{-1, 2, 0, 1},
		{1, -2, 0, -1},
		{1, 2, 0, 1},
		{2, -1, 1, 0},
		{2, 1, 1, 0},
	}

	for sq := 0; sq < 90; sq++ {
		r, c := sq/9, sq%9

		// Horse moves & inverted HorseAttackFrom
		for _, hs := range horseSteps {
			nr, nc := r+hs[0], c+hs[1]
			if nr >= 0 && nr < 10 && nc >= 0 && nc < 9 {
				legSq := uint8((r+hs[2])*9 + (c + hs[3]))
				toSq := uint8(nr*9 + nc)
				idx := HorseMoveCount[sq]
				HorseMoves[sq][idx] = BlockMove{Target: toSq, Block: legSq}
				HorseMoveCount[sq]++

				aIdx := HorseAttackCount[toSq]
				HorseAttackFrom[toSq][aIdx] = BlockMove{Target: uint8(sq), Block: legSq}
				HorseAttackCount[toSq]++
			}
		}

		for color := 0; color < 2; color++ {
			// King palace moves
			if inPalace(color, r, c) {
				for _, d := range orth {
					nr, nc := r+d[0], c+d[1]
					if inPalace(color, nr, nc) {
						idx := KingMoveCount[color][sq]
						KingMoves[color][sq][idx] = uint8(nr*9 + nc)
						KingMoveCount[color][sq]++
					}
				}
				// Advisor palace moves
				for _, d := range diag {
					nr, nc := r+d[0], c+d[1]
					if inPalace(color, nr, nc) {
						idx := AdvisorMoveCount[color][sq]
						AdvisorMoves[color][sq][idx] = uint8(nr*9 + nc)
						AdvisorMoveCount[color][sq]++
					}
				}
			}

			// Elephant own-half moves
			if inOwnHalf(color, r) {
				for _, d := range eleSteps {
					nr, nc := r+d[0], c+d[1]
					if nr >= 0 && nr < 10 && nc >= 0 && nc < 9 && inOwnHalf(color, nr) {
						eyeSq := uint8((r+d[0]/2)*9 + (c + d[1]/2))
						idx := ElephantMoveCount[color][sq]
						ElephantMoves[color][sq][idx] = BlockMove{Target: uint8(nr*9 + nc), Block: eyeSq}
						ElephantMoveCount[color][sq]++
					}
				}
			}

			// Soldier moves & inverted SoldierAttackFrom
			fwd := -1
			if color == ColorBlack {
				fwd = 1
			}
			if nr := r + fwd; nr >= 0 && nr < 10 {
				toSq := uint8(nr*9 + c)
				idx := SoldierMoveCount[color][sq]
				SoldierMoves[color][sq][idx] = toSq
				SoldierMoveCount[color][sq]++

				aIdx := SoldierAttackCount[color][toSq]
				SoldierAttackFrom[color][toSq][aIdx] = uint8(sq)
				SoldierAttackCount[color][toSq]++
			}
			if hasCrossedRiver(color, r) {
				for _, dc := range [2]int{-1, 1} {
					if nc := c + dc; nc >= 0 && nc < 9 {
						toSq := uint8(r*9 + nc)
						idx := SoldierMoveCount[color][sq]
						SoldierMoves[color][sq][idx] = toSq
						SoldierMoveCount[color][sq]++

						aIdx := SoldierAttackCount[color][toSq]
						SoldierAttackFrom[color][toSq][aIdx] = uint8(sq)
						SoldierAttackCount[color][toSq]++
					}
				}
			}
		}
	}
}

func initSlideTables() {
	// Rank tables (width 9, occupancy 0..511)
	for c := 0; c < 9; c++ {
		for occ := 0; occ < 512; occ++ {
			var quiet, first, second uint16
			// Left
			seen := 0
			for cc := c - 1; cc >= 0; cc-- {
				bit := uint16(1) << cc
				if (uint16(occ) & bit) == 0 {
					if seen == 0 {
						quiet |= bit
					}
				} else {
					if seen == 0 {
						first |= bit
						seen = 1
					} else {
						second |= bit
						break
					}
				}
			}
			// Right
			seen = 0
			for cc := c + 1; cc < 9; cc++ {
				bit := uint16(1) << cc
				if (uint16(occ) & bit) == 0 {
					if seen == 0 {
						quiet |= bit
					}
				} else {
					if seen == 0 {
						first |= bit
						seen = 1
					} else {
						second |= bit
						break
					}
				}
			}
			RankQuietMask[c][occ] = quiet
			RankFirstBlockerMask[c][occ] = first
			RankSecondBlockerMask[c][occ] = second
		}
	}

	// File tables (height 10, occupancy 0..1023)
	for r := 0; r < 10; r++ {
		for occ := 0; occ < 1024; occ++ {
			var quiet, first, second uint16
			// Up
			seen := 0
			for rr := r - 1; rr >= 0; rr-- {
				bit := uint16(1) << rr
				if (uint16(occ) & bit) == 0 {
					if seen == 0 {
						quiet |= bit
					}
				} else {
					if seen == 0 {
						first |= bit
						seen = 1
					} else {
						second |= bit
						break
					}
				}
			}
			// Down
			seen = 0
			for rr := r + 1; rr < 10; rr++ {
				bit := uint16(1) << rr
				if (uint16(occ) & bit) == 0 {
					if seen == 0 {
						quiet |= bit
					}
				} else {
					if seen == 0 {
						first |= bit
						seen = 1
					} else {
						second |= bit
						break
					}
				}
			}
			FileQuietMask[r][occ] = quiet
			FileFirstBlockerMask[r][occ] = first
			FileSecondBlockerMask[r][occ] = second
		}
	}
}

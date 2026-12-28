package main

import (
	"math/rand"
	"slices"
	"testing"
)

func TestSeeGE(t *testing.T) {
	for _, tc := range []struct {
		name, fen, move string
		gain            int
	}{
		{"undefended pawn", "4k4/9/9/p8/9/9/R8/9/9/3K5 w", "a3a6", 110},
		{"defended pawn", "r3k4/9/9/p8/9/9/R8/9/9/3K5 w", "a3a6", 110 - 940},
		{"rook x-ray", "r3k4/9/9/p8/9/9/R8/9/9/R2K5 w", "a3a6", 110},
		{"cannon gains screen", "c3k4/9/n8/9/R8/p8/9/9/9/3K5 w", "a5a4", 110 - 940},
		{"cannon loses screen", "c3k4/9/9/9/R8/p8/9/9/9/3K5 w", "a5a4", 110},
		{"cannon then soldiers", "4k4/9/9/p8/n8/P8/C8/9/9/3K5 w", "a3a5", 420 - 465 + 110},
		{"horse leg blocked", "4k4/9/9/9/1Pn6/p8/R8/9/9/3K5 w", "a3a4", 110},
		{"horse leg vacated", "5k3/4R4/2Na5/9/9/9/9/9/9/3K5 b", "d7e8", 940 - 125},
		{"elephant eye blocked", "2b2k3/3n5/4r4/9/4R4/9/9/9/9/3K5 w", "e5e7", 940},
		{"elephant eye open", "2b2k3/9/4r4/9/4R4/9/9/9/9/3K5 w", "e5e7", 0},
		{"advisor recaptures", "4k4/4a4/R2n5/9/9/9/9/9/9/3K5 w", "a7d7", 420 - 940},
		{"rook pinned by rook", "4k4/9/n3r4/9/9/9/R3R4/9/9/3K5 w", "a3a7", 420},
		{"cannon pinned by generals", "4k4/9/n1n1c4/9/9/9/R8/9/9/4K4 w", "a3a7", 420},
		{"pinned horse skipped", "2r1k4/9/4n4/R1p6/9/9/2R6/9/9/4K4 w", "c3c6", 110},
		{"king recaptures", "4k4/R3a4/9/9/9/9/9/9/9/3K5 w", "a8e8", 125 - 940},
		{"king cannot walk into check", "4k4/R3a4/9/9/9/9/4R4/9/9/3K5 w", "a8e8", 125},
		{"king is not a rook", "4k4/9/9/9/9/9/R3p4/9/9/3K5 w", "a3e3", 110},
		{"unsafe quiet", "r3k4/9/9/9/9/9/R8/9/9/3K5 w", "a3a6", -940},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var p Position
			if err := p.ParseFEN(tc.fen); err != nil {
				t.Fatal(err)
			}
			m := ParseUCIMove(tc.move)
			if !slices.Contains(p.GenLegalMoves(), m) {
				t.Fatalf("illegal test move %s", tc.move)
			}
			original := p
			for _, threshold := range []int{-2000, tc.gain, tc.gain + 1, 0, 2000} {
				if got := p.SeeGE(m, threshold); got != (tc.gain >= threshold) {
					t.Fatalf("SeeGE(%s, %d)=%t, expected gain %d", tc.move, threshold, got, tc.gain)
				}
				if p != original {
					t.Fatal("SEE changed the position or history")
				}
			}
			if n := testing.AllocsPerRun(100, func() { p.SeeGE(m, tc.gain) }); n != 0 {
				t.Fatalf("SEE allocated %g times", n)
			}
		})
	}
}

func TestSeeGERejectsSelfCheck(t *testing.T) {
	var p Position
	if err := p.ParseFEN("4k4/9/9/9/9/9/r1P1C4/9/9/4K4 w"); err != nil {
		t.Fatal(err)
	}
	m := ParseUCIMove("e3a3")
	var moves [MaxMoves]Move
	n := p.GenPseudoMoves(&moves, true)
	if !slices.Contains(moves[:n], m) || p.MakeMove(m) {
		t.Fatal("test move must be pseudo-legal and expose the generals")
	}
	original := p
	if p.SeeGE(m, -1000) || p.SeeGE(m, 0) || p != original {
		t.Fatal("illegal capture passed SEE or mutated the board")
	}
}

// Independent oracle using the full generator and make/unmake. When several
// least valuable attackers tie, their x-rays may differ; skip ambiguous lines.
func referenceExchange(p *Position, to int) (int, bool) {
	var best Move
	minValue := ScoreInfinite
	unique := true
	for _, m := range p.GenLegalMoves() {
		if m.To() != to {
			continue
		}
		value := PieceValue[PieceTypeOf(p.Board[m.From()])]
		if value < minValue {
			minValue, best, unique = value, m, true
		} else if value == minValue {
			unique = false
		}
	}
	if best == NoMove || !unique {
		return 0, unique
	}
	gain := PieceValue[PieceTypeOf(p.Board[to])]
	p.MakeMove(best)
	reply, ok := referenceExchange(p, to)
	p.UnmakeMove(best)
	return max(0, gain-reply), ok
}

func TestSeeGEAgainstFullGenerator(t *testing.T) {
	rng := rand.New(rand.NewSource(171))
	checked := 0
	for game := 0; game < 12; game++ {
		var p Position
		if err := p.ParseFEN(StartFEN); err != nil {
			t.Fatal(err)
		}
		for ply := 0; ply < 60; ply++ {
			legal := p.GenLegalMoves()
			if len(legal) == 0 {
				break
			}
			chosen := legal[rng.Intn(len(legal))]
			for _, m := range legal {
				gain := 0
				if victim := p.Board[m.To()]; victim != EmptyPiece {
					gain = PieceValue[PieceTypeOf(victim)]
				} else if m != chosen {
					continue
				}
				p.MakeMove(m)
				reply, ok := referenceExchange(&p, m.To())
				p.UnmakeMove(m)
				if !ok {
					continue
				}
				gain -= reply
				if !p.SeeGE(m, gain) || p.SeeGE(m, gain+1) {
					t.Fatalf("game %d ply %d move %s: expected gain %d", game, ply, m, gain)
				}
				checked++
			}
			p.MakeMove(chosen)
		}
	}
	if checked < 1000 {
		t.Fatalf("too few reference comparisons: %d", checked)
	}
	t.Logf("%d unambiguous exchanges checked", checked)
}

func BenchmarkSeeGE(b *testing.B) {
	var p Position
	if err := p.ParseFEN(StartFEN); err != nil {
		b.Fatal(err)
	}
	m := ParseUCIMove("b2b9")
	b.ReportAllocs()
	for b.Loop() {
		p.SeeGE(m, 0)
	}
}

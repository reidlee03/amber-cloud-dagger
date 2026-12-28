package main

import (
	"math/rand"
	"testing"
)

func TestPseudoLegalAndQuietMoveGenParity(t *testing.T) {
	rng := rand.New(rand.NewSource(20261215))
	var pos Position
	if err := pos.ParseFEN(StartFEN); err != nil {
		t.Fatal(err)
	}

	for step := 0; step < 120; step++ {
		var allBuf, capBuf, quietBuf [MaxMoves]Move
		nAll := pos.GenPseudoMoves(&allBuf, false)
		nCap := pos.GenPseudoMoves(&capBuf, true)
		nQuiet := pos.GenQuietMoves(&quietBuf)

		if nCap+nQuiet != nAll {
			t.Fatalf("step %d: nCap(%d) + nQuiet(%d) != nAll(%d)", step, nCap, nQuiet, nAll)
		}

		allSet := make(map[Move]bool, nAll)
		for i := 0; i < nAll; i++ {
			m := allBuf[i]
			allSet[m] = true
			if !pos.IsPseudoLegal(m) {
				t.Fatalf("step %d: generated move %s rejected by IsPseudoLegal", step, m)
			}
		}
		seen := make(map[Move]bool, nAll)
		for i := 0; i < nCap; i++ {
			m := capBuf[i]
			if pos.Board[m.To()] == EmptyPiece {
				t.Fatalf("step %d: capture %s has empty target", step, m)
			}
			if !allSet[m] || seen[m] {
				t.Fatalf("step %d: capture %s mismatch/dup", step, m)
			}
			seen[m] = true
		}
		for i := 0; i < nQuiet; i++ {
			m := quietBuf[i]
			if pos.Board[m.To()] != EmptyPiece {
				t.Fatalf("step %d: quiet %s has non-empty target", step, m)
			}
			if !allSet[m] || seen[m] {
				t.Fatalf("step %d: quiet %s mismatch/dup", step, m)
			}
			seen[m] = true
		}

		// Fuzz 200 random moves to ensure IsPseudoLegal never accepts illegal geometry.
		for k := 0; k < 200; k++ {
			rm := NewMove(rng.Intn(90), rng.Intn(90))
			got := pos.IsPseudoLegal(rm)
			want := allSet[rm]
			if got != want {
				t.Fatalf("step %d: random move %s IsPseudoLegal=%v, want %v", step, rm, got, want)
			}
		}

		// Verify incremental StructHash and NonPawnHash match fresh recomputation.
		var recomputedStruct uint64
		var recomputedNP [2]uint64
		for sq := 0; sq < 90; sq++ {
			p := pos.Board[sq]
			if p == EmptyPiece {
				continue
			}
			pt := PieceTypeOf(p)
			if pt == PtChariot || pt == PtHorse || pt == PtCannon {
				recomputedNP[PieceColor(p)] ^= ZobristPiece[p][sq]
			} else {
				recomputedStruct ^= ZobristPiece[p][sq]
			}
		}
		if pos.StructHash != recomputedStruct || pos.NonPawnHash != recomputedNP {
			t.Fatalf("step %d: incremental structure/non-pawn hash mismatch", step)
		}

		legal := pos.GenLegalMoves()
		if len(legal) == 0 {
			_ = pos.ParseFEN(StartFEN)
			continue
		}
		m := legal[rng.Intn(len(legal))]
		if !pos.MakeMove(m) {
			t.Fatalf("step %d: legal move failed", step)
		}
	}
}

func TestLazyAccumulatorParity(t *testing.T) {
	LoadEmbeddedOrDefaultNNUE("")
	rng := rand.New(rand.NewSource(999))
	se := NewSearchEngine(nil)
	w := se.workers[0]
	if err := w.pos.ParseFEN(StartFEN); err != nil {
		t.Fatal(err)
	}
	RefreshAccumulator(&w.pos, &w.acc[0])
	w.accDirty[0] = false

	ply := 0
	for step := 0; step < 60 && ply < 40; step++ {
		if rng.Intn(5) == 0 && !w.pos.HistoryCheck[w.pos.GamePly] {
			w.pos.MakeNullMove()
			w.markAccNull(ply)
			ply++
		} else {
			legal := w.pos.GenLegalMoves()
			if len(legal) == 0 {
				break
			}
			m := legal[rng.Intn(len(legal))]
			moved := w.pos.Board[m.From()]
			capP := w.pos.Board[m.To()]
			if !w.pos.MakeMove(m) {
				t.Fatal("legal move failed")
			}
			w.markAccChild(ply, moved, m.From(), m.To(), capP)
			ply++
		}
		if rng.Intn(2) == 0 {
			lazyEval := w.searchEval(ply)
			var ref Accumulator
			RefreshAccumulator(&w.pos, &ref)
			refEval := EvaluateNNUEBucket(&ref, w.pos.Side, w.pos.OutputBucket())
			if lazyEval != refEval || w.acc[ply].Val != ref.Val || w.acc[ply].PSQT != ref.PSQT {
				t.Fatalf("step %d ply %d: lazy eval %d != ref eval %d", step, ply, lazyEval, refEval)
			}
		}
	}
}

func benchmarkSearchThreads(b *testing.B, threads int) {
	se := NewSearchEngine(nil)
	se.SetHash(256)
	se.SetThreads(threads)
	se.disableBook = true
	fens := []string{
		"r3kabr1/4a4/4b2c1/p3p2Rp/1R4p2/2Pn5/P3P1P1P/N1n1C1N2/9/2BAKAB2 b - - 0 14",
		"3aknb2/4a4/1n2b4/p3p2Rp/4r4/P3N4/4Pc2P/C3C4/4A4/3AK1B2 w - - 8 29",
		"2bak3C/4a4/4b4/p3R4/6r2/8P/P6r1/3AB1p1C/9/1c1K1A2R w - - 16 34",
	}
	b.ResetTimer()
	var totalNodes uint64
	for i := 0; i < b.N; i++ {
		for _, fen := range fens {
			var pos Position
			if err := pos.ParseFEN(fen); err != nil {
				b.Fatal(err)
			}
			res := se.Search(&pos, SearchLimits{MoveTime: 700})
			totalNodes += res.Nodes
		}
	}
	b.ReportMetric(float64(totalNodes)/b.Elapsed().Seconds(), "nps")
}

func BenchmarkSearch1T(b *testing.B)  { benchmarkSearchThreads(b, 1) }
func BenchmarkSearch12T(b *testing.B) { benchmarkSearchThreads(b, 12) }

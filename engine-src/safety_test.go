package main

import "testing"

func TestWingBlockadeAfterCapture(t *testing.T) {
	for _, tc := range []struct {
		fen     string
		blocked bool
	}{
		{"2bakab2/2c6/c1n6/p3p3p/2p2n3/6R2/P1P1P3P/C1N1B3C/1r2N4/2BAKA3 w - - 9 17", true},
		{"2bakab2/9/9/9/9/6R2/9/9/9/3K5 w - - 0 1", false},
	} {
		p := regressionPosition(t, tc.fen)
		m := ParseUCIMove("g4g9")
		if !p.MakeMove(m) {
			t.Fatal("invalid capture")
		}
		h := p.Hash
		risk := p.blockadeRisk(m)
		t.Logf("risk=%d", risk)
		if (risk > 0) != tc.blocked || risk > 80 || p.Hash != h || p.GamePly != 1 || p.Side != ColorBlack {
			t.Fatalf("bad blockade assessment: %d", risk)
		}
	}
}

func TestSafetyCorrection(t *testing.T) {
	for _, tc := range []struct {
		name, fen string
		sign      int
	}{
		{"start", StartFEN, 0},
		{"unsafe horizontal", "R1nrk4/Pr7/9/9/9/9/9/9/9/5K3 w", -1},
		{"exit down file", "R1nrk4/1r7/9/9/9/9/9/9/9/5K3 w", 0},
		{"rook trade", "Rr2k4/P8/9/9/9/9/9/9/9/3K5 w", 0},
		{"safe minor capture", "Rn2k4/P8/9/9/9/9/9/9/9/3K5 w", 0},
		{"two moves stay on the wing", "R2ak4/PP7/9/9/9/9/9/9/9/5K3 w", -1},
		{"open cannon", "4k4/9/9/9/9/9/4C4/9/9/3K5 w", 1},
		{"screened twice", "4k4/9/9/4p4/9/4P4/4C4/9/9/3K5 w", 0},
		{"two attackers", "4k4/9/2N3N2/9/9/9/9/9/9/3K5 w", 1},
		{"two guards", "3aka3/9/2N3N2/9/9/9/9/9/9/3K5 w", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var p Position
			if err := p.ParseFEN(tc.fen); err != nil {
				t.Fatal(err)
			}
			if p.InCheck(ColorRed) || p.InCheck(ColorBlack) {
				t.Fatal("test position is in check")
			}
			before := p
			score := p.SafetyCorrection()
			if p != before || score < -120 || score > 120 || (tc.sign == 0 && score != 0) || (tc.sign != 0 && tc.sign*score <= 0) {
				t.Fatalf("score=%d wanted sign %d or position was modified", score, tc.sign)
			}
			if n := testing.AllocsPerRun(100, func() { p.SafetyCorrection() }); n != 0 {
				t.Fatalf("allocated %g times", n)
			}
			p.Side ^= 1
			if p.SafetyCorrection() != -score {
				t.Fatal("turn reversal failed")
			}
			var swapped Position
			for sq, piece := range p.Board {
				if piece != EmptyPiece {
					swapped.putPiece(piece^8, 89-sq)
				}
			}
			if got := swapped.SafetyCorrection(); got != -score {
				t.Fatalf("rotation and side swap gave %d, want %d", got, -score)
			}
		})
	}
}

func BenchmarkSafetyCorrection(b *testing.B) {
	for _, tc := range []struct{ name, fen string }{
		{"start", StartFEN},
		{"deep", "R1nrk4/Pr7/9/9/9/9/9/9/9/5K3 w"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			var p Position
			if err := p.ParseFEN(tc.fen); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				p.SafetyCorrection()
			}
		})
	}
}

package main

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"slices"
	"testing"
)

func playRuleMove(t *testing.T, p *Position, uci string) {
	t.Helper()
	m := ParseUCIMove(uci)
	if !slices.Contains(p.GenLegalMoves(), m) || !p.MakeMove(m) {
		t.Fatalf("illegal move %s at half-move %d", uci, p.GamePly)
	}
}

func TestRepetitionFixtures(t *testing.T) {
	if ScoreRuleWin <= ScoreMate || -ScoreRuleWin >= -ScoreMate {
		t.Fatalf("rule outcomes must sit beyond checkmate: ruleWin=%d mate=%d", ScoreRuleWin, ScoreMate)
	}
	if scoreToUCI(ScoreRuleWin) != fmt.Sprintf("cp %d", ScoreMate) ||
		scoreToUCI(-ScoreRuleWin) != fmt.Sprintf("cp %d", -ScoreMate) {
		t.Fatalf("unexpected rule score rendering: %q / %q", scoreToUCI(ScoreRuleWin), scoreToUCI(-ScoreRuleWin))
	}
	raw, err := os.ReadFile("../tests/fixtures/repetition-cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixtures struct {
		Cases []struct {
			ID, FEN string
			Moves   []string
			Conduct struct{ Red, Black string }
			Expect  struct{ Type, Winner string }
		}
	}
	if err := json.Unmarshal(raw, &fixtures); err != nil {
		t.Fatal(err)
	}
	if len(fixtures.Cases) < 13 {
		t.Fatal("missing shared repetition fixtures")
	}
	names := [...]string{conductNone: "none", conductChase: "chase", conductCheck: "check", conductCheckAndChase: "checkAndChase"}
	for _, tc := range fixtures.Cases {
		t.Run(tc.ID, func(t *testing.T) {
			var p Position
			if err := p.ParseFEN(tc.FEN); err != nil {
				t.Fatal(err)
			}
			previous := -1
			for i, uci := range tc.Moves {
				playRuleMove(t, &p, uci)
				if i == len(tc.Moves)-1 {
					break
				}
				if rep, _ := p.RepetitionScore(1); rep {
					t.Fatalf("premature adjudication after %s on ply %d", uci, i+1)
				}
				if p.Hash == p.HistoryHash[0] {
					previous = p.GamePly
					rep, score := p.RepetitionScore(previous)
					if !rep {
						t.Fatalf("expected in-tree cycle, got (%t, %d)", rep, score)
					}
					if (tc.ID == "red-perpetual-check" || tc.ID == "black-perpetual-check") && score == 0 {
						t.Fatalf("expected non-zero rule score on pure perpetual check in-tree cycle, got 0")
					}
					if tc.Expect.Type == "repetition" && score != 0 {
						t.Fatalf("expected draw score 0 on plain in-tree cycle, got %d", score)
					}
				}
			}
			if previous < 0 || p.Hash != p.HistoryHash[0] {
				t.Fatal("expected third occurrence of initial board")
			}
			original := p
			c := p.cycleConduct(previous)
			if names[c[ColorRed]] != tc.Conduct.Red || names[c[ColorBlack]] != tc.Conduct.Black {
				t.Fatalf("got red=%s black=%s, want %+v", names[c[ColorRed]], names[c[ColorBlack]], tc.Conduct)
			}
			for _, ply := range []int{0, 1, p.GamePly} {
				rep, score := p.RepetitionScore(ply)
				if !rep || (score != ScoreRuleWin && score != -ScoreRuleWin &&
					(score >= ScoreMateMax || score <= -ScoreMateMax)) {
					t.Fatalf("invalid repetition result (%t, %d) at ply %d", rep, score, ply)
				}
				reason, winner := "repetition", ""
				if score != 0 {
					side := p.Side
					if score < 0 {
						side ^= 1
					}
					winner = [2]string{"red", "black"}[side]
					reason = [3]string{"", "perpetualChase", "perpetualCheck"}[c[side^1].severity()]
				}
				if winner != tc.Expect.Winner || reason != tc.Expect.Type {
					t.Fatalf("got %s winner=%s, want %+v", reason, winner, tc.Expect)
				}
			}
			if p != original {
				t.Fatal("adjudication mutated the position or game history")
			}
		})
	}
}

func TestRepetitionUsesLastCycleOnly(t *testing.T) {
	var p Position
	if err := p.ParseFEN("4k4/R8/9/9/9/9/9/9/9/5K3 w"); err != nil {
		t.Fatal(err)
	}
	for _, m := range []string{"a8a7", "e9d9", "a7a8", "d9e9", "a8a9", "e9e8", "a9a8", "e8e9"} {
		playRuleMove(t, &p, m)
	}
	if rep, score := p.RepetitionScore(0); !rep || score >= 0 {
		t.Fatalf("red should lose for the final cycle of checks, got (%t, %d)", rep, score)
	}
}

func TestNullMoveIsolation(t *testing.T) {
	var p Position
	if err := p.ParseFEN("3a1k3/9/9/9/9/9/9/9/9/3AK4 w - - 115 1"); err != nil {
		t.Fatal(err)
	}
	for _, m := range []string{"d0e1", "d9e8", "e1d0", "e8d9"} {
		playRuleMove(t, &p, m)
	}
	h := p.Hash
	p.MakeNullMove()
	if p.Halfmove != 119 {
		t.Fatal("null move advanced the 120-ply clock")
	}
	// Two artificial passes recreate the exact hash but cannot complete
	// a threefold repetition with positions from before either null move.
	p.MakeNullMove()
	if rep, _ := p.RepetitionScore(6); rep || p.Hash != h {
		t.Fatal("repetition crossed a null move")
	}
	p.UnmakeNullMove()
	if p.nullPly != 5 {
		t.Fatal("nested null move lost the outer boundary")
	}
	p.UnmakeNullMove()
	if rep, _ := p.RepetitionScore(4); !rep || p.Hash != h || p.Halfmove != 119 || p.nullPly != 0 {
		t.Fatal("unmaking null moves failed to restore history")
	}
}

func TestHasLegalMove(t *testing.T) {
	for _, fen := range []string{
		StartFEN,
		"4k4/3P1P3/9/9/9/9/9/9/9/3K5 b",
		"R3k4/R8/9/9/9/9/9/9/9/3K5 b",
		"R3k4/R8/9/p8/9/9/9/9/9/3K5 b", // free pawn cannot answer the check
		"3k5/9/9/9/9/9/9/4r4/9/4K4 w",
	} {
		var p Position
		if err := p.ParseFEN(fen); err != nil {
			t.Fatal(err)
		}
		h := p.Hash
		want := len(p.GenLegalMoves()) > 0
		if got := p.HasLegalMove(); got != want || h != p.Hash || p.GamePly != 0 {
			t.Fatalf("%s: HasLegalMove()=%t, want %t, unchanged board", fen, got, want)
		}
		if n := testing.AllocsPerRun(100, func() { p.HasLegalMove() }); n != 0 {
			t.Fatalf("HasLegalMove allocated %g times", n)
		}
	}
}

func TestHasLegalMoveAgainstGenerator(t *testing.T) {
	rng := rand.New(rand.NewSource(103))
	for game := 0; game < 40; game++ {
		var p Position
		if err := p.ParseFEN(BenchFENs[game%len(BenchFENs)]); err != nil {
			t.Fatal(err)
		}
		for ply := 0; ply < 120; ply++ {
			legal := p.GenLegalMoves()
			if p.HasLegalMove() != (len(legal) != 0) {
				t.Fatalf("mismatch on game %d ply %d", game, ply)
			}
			if len(legal) == 0 {
				break
			}
			if !p.MakeMove(legal[rng.Intn(len(legal))]) {
				t.Fatal("generator returned an illegal move")
			}
		}
	}
}

func BenchmarkHasLegalMove(b *testing.B) {
	positions := make([]Position, len(BenchFENs))
	for i, fen := range BenchFENs {
		if err := positions[i].ParseFEN(fen); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		positions[i%len(positions)].HasLegalMove()
	}
}

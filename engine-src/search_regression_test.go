package main

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func regressionPosition(t *testing.T, fen string) *Position {
	t.Helper()
	var p Position
	if err := p.ParseFEN(fen); err != nil {
		t.Fatal(err)
	}
	return &p
}

func TestQuietEvasionInQuiescence(t *testing.T) {
	LoadEmbeddedOrDefaultNNUE("")
	p := regressionPosition(t, "3k5/9/9/9/9/r8/4P4/9/9/4KN3 w - - 0 1")
	se := NewSearchEngine(nil)
	res := se.Search(p, SearchLimits{Depth: 1, MultiPV: 10})
	found := false
	for _, line := range res.Lines {
		if line.Move.String() == "e3e4" {
			found = true
			if line.Score <= -ScoreMateMax {
				t.Fatalf("false mate after e3e4: %d", line.Score)
			}
		}
	}
	if !found {
		t.Fatal("missing e3e4 from MultiPV")
	}
	for _, uci := range []string{"e3e4", "a4e4", "f0e2", "e4e2"} {
		if !p.MakeMove(ParseUCIMove(uci)) {
			t.Fatal(uci)
		}
	}
	if legal := p.GenLegalMoves(); len(legal) != 1 || legal[0].String() != "e0f0" {
		t.Fatalf("only e0f0 evades check: %v", legal)
	}
	w := se.workers[0]
	w.pos = *p
	RefreshAccumulator(p, &w.acc[4])
	if score := w.qsearch(4, -ScoreInfinite, ScoreInfinite, 3, false, false); score <= -ScoreMateMax {
		t.Fatalf("quiet evasion missing: %d", score)
	}
}

func TestMateBeforeDrawAndStalemateAtLeaf(t *testing.T) {
	se := NewSearchEngine(nil)
	for _, tc := range []struct {
		fen, move string
		depth     int
	}{
		{"4k4/3P5/5P3/9/9/9/9/9/9/3K5 w - - 0 1", "f7f8", 1},
		{"4k4/R8/1R7/9/9/9/9/9/9/3K5 w - - 119 61", "b7b9", 12},
	} {
		p := regressionPosition(t, tc.fen)
		res := se.Search(p, SearchLimits{Depth: tc.depth})
		if res.BestMove.String() != tc.move || res.Score != ScoreMate-1 {
			t.Errorf("%s: move=%s score=%d", tc.fen, res.BestMove, res.Score)
		}
	}
	p := regressionPosition(t, "4k4/R8/1R7/9/9/9/9/9/9/3K5 w - - 120 61")
	if res := se.Search(p, SearchLimits{Depth: 1}); res.Score != 0 || res.BestMove != NoMove {
		t.Error("game already drawn")
	}
}

func TestImmediateUCIStop(t *testing.T) {
	var out bytes.Buffer
	s := NewUCIServer(strings.NewReader("position startpos\ngo infinite\nstop\nquit\n"), &out)
	done := make(chan struct{})
	go func() { s.Run(); close(done) }()
	select {
	case <-done:
		if strings.Count(out.String(), "bestmove ") != 1 {
			t.Fatal(out.String())
		}
	case <-time.After(3 * time.Second):
		s.engine.Stop()
		<-done
		t.Fatal("immediate stop was lost")
	}
}

func TestSearchHistoryAndCacheIsolation(t *testing.T) {
	se := NewSearchEngine(nil)
	pos := regressionPosition(t, "4k4/9/9/9/9/9/9/9/9/3K5 w - - 119 61")
	result := se.Search(pos, SearchLimits{Depth: 2})
	if result.Score != 0 || result.BestMove == NoMove {
		t.Fatalf("expected a move reaching the draw boundary: %+v", result)
	}
	if hit, _, _, _, _, _ := se.TT.Probe(pos.Hash, 0); hit {
		t.Fatal("history-dependent draw cached for fresh positions")
	}
	if pos.cacheable(1, ScoreRuleWin) || pos.cacheable(1, -ScoreRuleWin) {
		t.Fatal("history-dependent win cached")
	}
	w := se.workers[0]
	o := &w.order
	o.stack[0], o.stack[1] = 20, 25
	o.contUpdate(ColorRed, 2, 120, 200)
	if got := o.contScore(ColorRed, 2, 120); got != 400 {
		t.Fatalf("missing continuation bonus: got %d, want 400", got)
	}
	if got := o.contScore(ColorBlack, 2, 120); got != 0 {
		t.Fatalf("color collision in continuation history: got %d", got)
	}
	o.stack[1] = 0
	if got := o.contScore(ColorRed, 2, 120); got != 200 {
		t.Fatalf("null move reused stale continuation: got %d, want 200", got)
	}
	se.ClearState()
	if o.contScore(ColorRed, 2, 120) != 0 || o.cont1[ColorRed][25][120] != 0 {
		t.Fatal("history leaked between games")
	}
}

func TestPVLeafSearchesQuietCheck(t *testing.T) {
	p := regressionPosition(t, "4k4/R8/1R7/9/9/9/9/9/9/3K5 w - - 0 1")
	w := NewSearchEngine(nil).workers[0]
	w.pos = *p
	RefreshAccumulator(p, &w.acc[1])
	quiet := w.qsearch(1, -ScoreInfinite, ScoreInfinite, 0, false, false)
	forcing := w.qsearch(1, -ScoreInfinite, ScoreInfinite, 0, false, true)
	if quiet >= ScoreMateMax || forcing != ScoreMate-2 {
		t.Fatalf("captures-only %d, quiet checks %d", quiet, forcing)
	}
}

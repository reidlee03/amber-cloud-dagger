package main

import (
	"slices"
	"strings"
	"testing"
	"time"
)

func TestAllOpeningGuidanceLegal(t *testing.T) {
	entries := loadOpenings()
	if len(entries) < 100 {
		t.Fatalf("incomplete opening guide: %d", len(entries))
	}
	for _, line := range strings.Split(strings.TrimSpace(openingText), "\n") {
		fields := strings.Split(strings.TrimSpace(line), "\t")
		pos := regressionPosition(t, fields[0])
		m := ParseUCIMove(fields[1])
		if !slices.Contains(pos.GenLegalMoves(), m) || entries[openingKey{pos.Board, pos.Side}] != m {
			t.Fatal("invalid or duplicate record", line)
		}
		var mirror Position
		mirror.Clear()
		mirror.Side = pos.Side
		for sq, piece := range pos.Board {
			if piece != EmptyPiece {
				mirror.putPiece(piece, mirrorSquare(sq))
			}
		}
		flipped := entries[openingKey{mirror.Board, mirror.Side}]
		if !slices.Contains(mirror.GenLegalMoves(), flipped) {
			t.Fatal("invalid reflected move", line, flipped)
		}
	}
}

func TestOpeningLimitsAndSearch(t *testing.T) {
	LoadEmbeddedOrDefaultNNUE("")
	p := regressionPosition(t, StartFEN)
	legal := p.GenLegalMoves()
	if p.openingMove(legal) == NoMove || p.openingMove(nil) != NoMove {
		t.Fatal("lookup must match a legal candidate")
	}
	p.Fullmove = 9
	if p.openingMove(legal) != NoMove {
		t.Fatal("late book move")
	}
	p.Fullmove = 1
	p.GamePly = 4
	if p.openingMove(legal) != NoMove {
		t.Fatal("book move during repetition")
	}
	p.GamePly = 0
	s := NewUCIServer(nil, nil)
	res := s.engine.Search(p, SearchLimits{Depth: 3})
	if res.Depth != 3 || res.Nodes == 0 || len(s.engine.rootRisk) == 0 {
		t.Fatal("opening move must still be searched")
	}
	s.handleCommand("setoption name OwnBook value false")
	s.engine.Search(p, SearchLimits{Depth: 2})
	if len(s.engine.rootRisk) > 0 {
		t.Fatal("opening guide not disabled")
	}
	s.handleCommand("setoption name OwnBook value true")
	res = s.engine.Search(p, SearchLimits{Depth: 2, MultiPV: 3})
	if len(res.Lines) != 3 || len(s.engine.rootRisk) > 0 {
		t.Fatal("opening guide must not affect MultiPV")
	}
}

func TestShortMoveTimeBudget(t *testing.T) {
	for _, ms := range []int{1, 5, 10, 40, 100, 1000, 6000} {
		soft, hard := computeTimeBudgets(SearchLimits{MoveTime: ms}, ColorRed)
		if soft < 1 || soft > hard || hard > int64(ms)*int64(time.Millisecond) ||
			ms >= 40 && hard < int64(ms)*950000 {
			t.Errorf("movetime=%d soft=%d hard=%d", ms, soft, hard)
		}
	}
}

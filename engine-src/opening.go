package main

import (
	_ "embed"
	"strings"
	"sync"
)

// Generated offline by tools/openings.mjs. Each record is one orientation.
//
//go:embed opening.tsv
var openingText string

type openingKey struct {
	board [90]uint8
	side  int
}

func mirrorSquare(sq int) int { return sq + 8 - 2*(sq%9) }

var loadOpenings = sync.OnceValue(func() map[openingKey]Move {
	guide := make(map[openingKey]Move)
	var p Position
	for _, line := range strings.Split(strings.TrimSpace(openingText), "\n") {
		fields := strings.Split(strings.TrimSpace(line), "\t")
		if len(fields) != 3 || p.ParseFEN(fields[0]) != nil {
			panic("malformed opening guide")
		}
		m := ParseUCIMove(fields[1])
		key := openingKey{p.Board, p.Side}
		guide[key] = m
		var flip openingKey
		flip.side = p.Side
		for i, piece := range p.Board {
			flip.board[mirrorSquare(i)] = piece
		}
		if flip != key {
			guide[flip] = NewMove(mirrorSquare(m.From()), mirrorSquare(m.To()))
		}
	}
	return guide
})

// Never steer evasions, repeated positions or games beyond the first eight
// rounds. A legal hint participates in a full search, including mate detection.
func (p *Position) openingMove(legal []Move) Move {
	if p.Fullmove > 8 || p.GamePly >= 16 || p.Halfmove >= 16 || p.HistoryCheck[p.GamePly] {
		return NoMove
	}
	for i := p.GamePly - 2; i >= 0; i -= 2 {
		if p.HistoryHash[i] == p.Hash {
			return NoMove
		}
	}
	m := loadOpenings()[openingKey{p.Board, p.Side}]
	if m != NoMove {
		for _, rm := range legal {
			if m == rm {
				return m
			}
		}
	}
	return NoMove
}

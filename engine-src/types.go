package main

const (
	EngineAuthor  = "Yijing Atelier"
	MaxPly        = 128
	MaxMoves      = 128
	MaxGamePly    = 1024
	ScoreInfinite = 32000
	ScoreMate     = 31000
	ScoreMateMax  = ScoreMate - MaxPly
	// Repetition-rule outcomes sit just beyond checkmate.  In particular a
	// rule loss must be worse than any checkmate loss, so a losing engine
	// prefers to be checkmated instead of steering into a long-check /
	// long-chase adjudication.  (Pikafish also reports rule wins as mate 1.)
	ScoreRuleWin = ScoreMate + 1
	// Root opening/safety risk adjustments apply only to normal and mate
	// scores below the mate band; keep the pre-existing boundary here.
	ScoreRiskMax = ScoreMateMax - 1
	ScoreNone     = -32500
)

const (
	ColorRed   = 0
	ColorBlack = 1
)

const (
	PtKing     = 0
	PtAdvisor  = 1
	PtElephant = 2
	PtHorse    = 3
	PtChariot  = 4
	PtCannon   = 5
	PtSoldier  = 6
)

const EmptyPiece uint8 = 0

// Piece encoding:
//
//	0: Empty
//	1..7:  Red King..Soldier   (pt + 1)
//	9..15: Black King..Soldier (8 | (pt + 1))
func MakePiece(color int, pt int) uint8 {
	return uint8((color << 3) | (pt + 1))
}

func PieceColor(p uint8) int {
	return int(p >> 3)
}

func PieceTypeOf(p uint8) int {
	return int(p&7) - 1
}

// Move packs from (bits 0..6) and to (bits 7..13) into uint16.
type Move uint16

const NoMove Move = 0

func NewMove(from, to int) Move {
	return Move(uint16(from) | (uint16(to) << 7))
}

func (m Move) From() int {
	return int(m & 0x7F)
}

func (m Move) To() int {
	return int((m >> 7) & 0x7F)
}

func (m Move) String() string {
	if m == NoMove {
		return "(none)"
	}
	f := m.From()
	t := m.To()
	if f < 0 || f >= 90 || t < 0 || t >= 90 {
		return "(none)"
	}
	var buf [4]byte
	buf[0] = byte('a' + (f % 9))
	buf[1] = byte('0' + (9 - f/9))
	buf[2] = byte('a' + (t % 9))
	buf[3] = byte('0' + (9 - t/9))
	return string(buf[:])
}

func ParseUCIMove(s string) Move {
	if len(s) < 4 {
		return NoMove
	}
	fc := int(s[0]) - 'a'
	fr := 9 - (int(s[1]) - '0')
	tc := int(s[2]) - 'a'
	tr := 9 - (int(s[3]) - '0')
	if fc < 0 || fc > 8 || fr < 0 || fr > 9 || tc < 0 || tc > 8 || tr < 0 || tr > 9 {
		return NoMove
	}
	return NewMove(fr*9+fc, tr*9+tc)
}

var PieceValue = [7]int{
	10000, // King
	125,   // Advisor
	125,   // Elephant
	420,   // Horse
	940,   // Chariot
	465,   // Cannon
	110,   // Soldier
}

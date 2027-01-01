package main

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"math/bits"
	"os"
	"path/filepath"
)

const (
	MaxThrActive  = 64
	ThrBlockBOff  = 1620
	ThrSideStride = 86
	Thr64Hidden   = 64
)

type Thr64Net struct {
	Enabled   bool
	BenchSink bool
	Gen       uint32
	Source    string
	WThr      [NNUEThreatFeatures][Thr64Hidden]int16
	BThr      [Thr64Hidden]int16
	WOut      [NNUEMaxOutBuckets][Thr64Hidden]int16
	BOut      [NNUEMaxOutBuckets]int32
}

var GlobalThr64 Thr64Net

func nextThrGen() uint32 {
	g := GlobalThr64.Gen + 1
	if g == 0 {
		g = 1
	}
	return g
}

func initDummyT64Bench() {
	GlobalThr64 = Thr64Net{Enabled: true, BenchSink: true, Gen: nextThrGen(), Source: "dummy-t64"}
	for tf := 0; tf < NNUEThreatFeatures; tf++ {
		for h := 0; h < Thr64Hidden; h++ {
			GlobalThr64.WThr[tf][h] = int16(((tf + h) & 7) - 3)
		}
	}
	for h := 0; h < Thr64Hidden; h++ {
		GlobalThr64.BThr[h] = 16
		for ob := 0; ob < NNUEMaxOutBuckets; ob++ {
			GlobalThr64.WOut[ob][h] = int16(((ob + h) & 7) - 3)
		}
	}
}

func LoadYJT1FromReader(r io.Reader, source string) error {
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return err
	}
	if string(magic[:]) != "YJT1" {
		return fmt.Errorf("invalid YJT1 magic %q", string(magic[:]))
	}
	var hdr [4]uint32
	if err := binary.Read(r, binary.LittleEndian, &hdr); err != nil {
		return err
	}
	if hdr[0] != 1 || hdr[1] != NNUEThreatFeatures || hdr[2] != Thr64Hidden || hdr[3] != NNUEMaxOutBuckets {
		return fmt.Errorf("incompatible YJT1 header v=%d f=%d h=%d ob=%d", hdr[0], hdr[1], hdr[2], hdr[3])
	}
	var net Thr64Net
	if err := binary.Read(r, binary.LittleEndian, &net.WThr); err != nil {
		return err
	}
	if err := binary.Read(r, binary.LittleEndian, &net.BThr); err != nil {
		return err
	}
	if err := binary.Read(r, binary.LittleEndian, &net.WOut); err != nil {
		return err
	}
	if err := binary.Read(r, binary.LittleEndian, &net.BOut); err != nil {
		return err
	}
	net.Enabled = true
	net.BenchSink = false
	net.Gen = nextThrGen()
	net.Source = source
	GlobalThr64 = net
	return nil
}

func LoadYJT1File(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return LoadYJT1FromReader(f, path)
}

func LoadEmbeddedOrDefaultYJT1(thrFile string) {
	if thrFile == "" && len(embeddedYJT1Gz) == 0 {
		return
	}
	candidates := []string{}
	if thrFile != "" {
		candidates = append(candidates, thrFile)
	}
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		if thrFile != "" && !filepath.IsAbs(thrFile) {
			candidates = append(candidates, filepath.Join(exeDir, thrFile))
		}
		if defaultThrNetwork != "" {
			candidates = append(candidates, filepath.Join(exeDir, defaultThrNetwork))
		}
	}
	if defaultThrNetwork != "" {
		candidates = append(candidates,
			defaultThrNetwork,
			filepath.Join("..", "engine", defaultThrNetwork),
			filepath.Join("..", "engine", "pro", defaultThrNetwork),
		)
	}
	for _, p := range candidates {
		if err := LoadYJT1File(p); err == nil {
			return
		}
	}
	if len(embeddedYJT1Gz) > 0 {
		if gz, err := gzip.NewReader(bytes.NewReader(embeddedYJT1Gz)); err == nil {
			defer gz.Close()
			if err := LoadYJT1FromReader(gz, "embedded:"+defaultThrNetwork); err == nil {
				return
			}
		}
	}
}

// ExtractThreatsSTM emits only the side-to-move perspective's canonical threat indices
// (identical to ExtractThreats[pos.Side]), using per-piece bitboards, horse reach pruning,
// branchless victim lookup, file bit-scans, and Block-B popcount/line masks.
func ExtractThreatsSTM(pos *Position, mirror uint8, outIdx *[MaxThrActive]uint16) int {
	stm := pos.Side
	cnt := 0
	csqTab := &thrCanonSq[stm][mirror]

	eNP0 := [2]uint64{
		pos.ColorBB[0][0] &^ pos.PieceBB[MakePiece(0, PtSoldier)][0],
		pos.ColorBB[1][0] &^ pos.PieceBB[MakePiece(1, PtSoldier)][0],
	}
	eNP1 := [2]uint64{
		pos.ColorBB[0][1] &^ pos.PieceBB[MakePiece(0, PtSoldier)][1],
		pos.ColorBB[1][1] &^ pos.PieceBB[MakePiece(1, PtSoldier)][1],
	}

	// --- Block A: per-color, per-piece-type direct attacks (zero Board[sq] lookup / switch) ---
	for attColor := 0; attColor < 2; attColor++ {
		e := attColor ^ 1
		enp0 := eNP0[e]
		enp1 := eNP1[e]
		vtab := &thrVicOff[e]
		rel := attColor ^ stm
		relBase := rel * 810

		// A1: Chariots
		rBase := relBase
		rBB0 := pos.PieceBB[MakePiece(attColor, PtChariot)][0]
		rBB1 := pos.PieceBB[MakePiece(attColor, PtChariot)][1]
		for word := 0; word < 2; word++ {
			bb := rBB0
			if word == 1 {
				bb = rBB1
			}
			baseSq := word << 6
			for bb != 0 {
				sq := baseSq + bits.TrailingZeros64(bb)
				bb &= bb - 1
				r := int(SqRow[sq])
				c := int(SqCol[sq])

				// Rank first blocker masked by enemy non-pawn bits
				var eRank uint16
				if r <= 6 {
					eRank = uint16(enp0 >> uint(r*9))
				} else if r == 7 {
					eRank = uint16((enp0 >> 63) | (enp1 << 1))
				} else {
					eRank = uint16(enp1 >> uint((r-7)*9-1))
				}
				for m := RankFirstBlockerMask[c][pos.RankOcc[r]] & eRank; m != 0; m &= m - 1 {
					tsq := r*9 + bits.TrailingZeros16(m)
					v := vtab[pos.Board[tsq]]
					if cnt <= MaxThrActive-2 {
						outIdx[cnt] = uint16(rBase + int(v) + int(csqTab[tsq]))
						cnt += int(uint16(^v) >> 15)
					} else if v >= 0 && cnt < MaxThrActive {
						outIdx[cnt] = uint16(rBase + int(v) + int(csqTab[tsq]))
						cnt++
					}
				}

				// File first blockers via lo/hi bit-scan (avoids 20 KB FileFirstBlockerMask)
				fOcc := pos.FileOcc[c]
				if lo := fOcc & thrLoMask16[r]; lo != 0 {
					tr := 15 - bits.LeadingZeros16(lo)
					tsq := tr*9 + c
					v := vtab[pos.Board[tsq]]
					if cnt <= MaxThrActive-2 {
						outIdx[cnt] = uint16(rBase + int(v) + int(csqTab[tsq]))
						cnt += int(uint16(^v) >> 15)
					} else if v >= 0 && cnt < MaxThrActive {
						outIdx[cnt] = uint16(rBase + int(v) + int(csqTab[tsq]))
						cnt++
					}
				}
				if hi := fOcc & thrHiMask16[r]; hi != 0 {
					tr := bits.TrailingZeros16(hi)
					tsq := tr*9 + c
					v := vtab[pos.Board[tsq]]
					if cnt <= MaxThrActive-2 {
						outIdx[cnt] = uint16(rBase + int(v) + int(csqTab[tsq]))
						cnt += int(uint16(^v) >> 15)
					} else if v >= 0 && cnt < MaxThrActive {
						outIdx[cnt] = uint16(rBase + int(v) + int(csqTab[tsq]))
						cnt++
					}
				}
			}
		}

		// A2: Cannons
		cBase := relBase + 270
		cBB0 := pos.PieceBB[MakePiece(attColor, PtCannon)][0]
		cBB1 := pos.PieceBB[MakePiece(attColor, PtCannon)][1]
		for word := 0; word < 2; word++ {
			bb := cBB0
			if word == 1 {
				bb = cBB1
			}
			baseSq := word << 6
			for bb != 0 {
				sq := baseSq + bits.TrailingZeros64(bb)
				bb &= bb - 1
				r := int(SqRow[sq])
				c := int(SqCol[sq])

				// Rank second blocker masked by enemy non-pawn bits
				var eRank uint16
				if r <= 6 {
					eRank = uint16(enp0 >> uint(r*9))
				} else if r == 7 {
					eRank = uint16((enp0 >> 63) | (enp1 << 1))
				} else {
					eRank = uint16(enp1 >> uint((r-7)*9-1))
				}
				for m := RankSecondBlockerMask[c][pos.RankOcc[r]] & eRank; m != 0; m &= m - 1 {
					tsq := r*9 + bits.TrailingZeros16(m)
					v := vtab[pos.Board[tsq]]
					if cnt <= MaxThrActive-2 {
						outIdx[cnt] = uint16(cBase + int(v) + int(csqTab[tsq]))
						cnt += int(uint16(^v) >> 15)
					} else if v >= 0 && cnt < MaxThrActive {
						outIdx[cnt] = uint16(cBase + int(v) + int(csqTab[tsq]))
						cnt++
					}
				}

				// File second blockers via double bit-scan
				fOcc := pos.FileOcc[c]
				if lo := fOcc & thrLoMask16[r]; lo != 0 {
					b1 := 15 - bits.LeadingZeros16(lo)
					if lo2 := lo ^ (uint16(1) << uint(b1)); lo2 != 0 {
						tr := 15 - bits.LeadingZeros16(lo2)
						tsq := tr*9 + c
						v := vtab[pos.Board[tsq]]
						if cnt <= MaxThrActive-2 {
							outIdx[cnt] = uint16(cBase + int(v) + int(csqTab[tsq]))
							cnt += int(uint16(^v) >> 15)
						} else if v >= 0 && cnt < MaxThrActive {
							outIdx[cnt] = uint16(cBase + int(v) + int(csqTab[tsq]))
							cnt++
						}
					}
				}
				if hi := fOcc & thrHiMask16[r]; hi != 0 {
					if hi2 := hi & (hi - 1); hi2 != 0 {
						tr := bits.TrailingZeros16(hi2)
						tsq := tr*9 + c
						v := vtab[pos.Board[tsq]]
						if cnt <= MaxThrActive-2 {
							outIdx[cnt] = uint16(cBase + int(v) + int(csqTab[tsq]))
							cnt += int(uint16(^v) >> 15)
						} else if v >= 0 && cnt < MaxThrActive {
							outIdx[cnt] = uint16(cBase + int(v) + int(csqTab[tsq]))
							cnt++
						}
					}
				}
			}
		}

		// A3: Horses (reach bitboard fast skip!)
		hBase := relBase + 540
		hBB0 := pos.PieceBB[MakePiece(attColor, PtHorse)][0]
		hBB1 := pos.PieceBB[MakePiece(attColor, PtHorse)][1]
		for word := 0; word < 2; word++ {
			bb := hBB0
			if word == 1 {
				bb = hBB1
			}
			baseSq := word << 6
			for bb != 0 {
				sq := baseSq + bits.TrailingZeros64(bb)
				bb &= bb - 1
				hit0 := thrHorseReach[sq][0] & enp0
				hit1 := thrHorseReach[sq][1] & enp1
				if (hit0 | hit1) == 0 {
					continue
				}
				for hit0 != 0 {
					tsq := bits.TrailingZeros64(hit0)
					hit0 &= hit0 - 1
					if pos.Board[sq+int(thrHorseLegDelta[tsq-sq+19])] != EmptyPiece {
						continue
					}
					v := vtab[pos.Board[tsq]]
					if cnt <= MaxThrActive-2 {
						outIdx[cnt] = uint16(hBase + int(v) + int(csqTab[tsq]))
						cnt += int(uint16(^v) >> 15)
					} else if v >= 0 && cnt < MaxThrActive {
						outIdx[cnt] = uint16(hBase + int(v) + int(csqTab[tsq]))
						cnt++
					}
				}
				for hit1 != 0 {
					tsq := 64 + bits.TrailingZeros64(hit1)
					hit1 &= hit1 - 1
					if pos.Board[sq+int(thrHorseLegDelta[tsq-sq+19])] != EmptyPiece {
						continue
					}
					v := vtab[pos.Board[tsq]]
					if cnt <= MaxThrActive-2 {
						outIdx[cnt] = uint16(hBase + int(v) + int(csqTab[tsq]))
						cnt += int(uint16(^v) >> 15)
					} else if v >= 0 && cnt < MaxThrActive {
						outIdx[cnt] = uint16(hBase + int(v) + int(csqTab[tsq]))
						cnt++
					}
				}
			}
		}
	}

	// --- Block B: King-Safety & Palace Status (86 dims per side, line-filtered + popcount) ---
	for rel := 0; rel < 2; rel++ {
		s := stm ^ rel
		e := s ^ 1
		off := ThrBlockBOff + rel*ThrSideStride
		ksq := int(pos.KingSq[s])
		kr := int(SqRow[ksq])
		kc := int(SqCol[ksq])
		eCannonP := MakePiece(e, PtCannon)
		eRookP := MakePiece(e, PtChariot)
		eRC0 := pos.PieceBB[eRookP][0] | pos.PieceBB[eCannonP][0]
		eRC1 := pos.PieceBB[eRookP][1] | pos.PieceBB[eCannonP][1]

		var f1c, f1r, r1c, r1r, f2c, f2r, r2c, r2r bool
		if ((eRC0 & thrFileMask[kc][0]) | (eRC1 & thrFileMask[kc][1])) != 0 {
			fOcc := pos.FileOcc[kc]
			if lo := fOcc & thrLoMask16[kr]; lo != 0 {
				b1 := 15 - bits.LeadingZeros16(lo)
				p := pos.Board[b1*9+kc]
				if p == eCannonP {
					f1c = true
				} else if p == eRookP {
					f1r = true
				}
				if lo2 := lo ^ (uint16(1) << uint(b1)); lo2 != 0 {
					b2 := 15 - bits.LeadingZeros16(lo2)
					p2 := pos.Board[b2*9+kc]
					if p2 == eCannonP {
						f2c = true
					} else if p2 == eRookP {
						f2r = true
					}
				}
			}
			if hi := fOcc & thrHiMask16[kr]; hi != 0 {
				b1 := bits.TrailingZeros16(hi)
				p := pos.Board[b1*9+kc]
				if p == eCannonP {
					f1c = true
				} else if p == eRookP {
					f1r = true
				}
				if hi2 := hi & (hi - 1); hi2 != 0 {
					b2 := bits.TrailingZeros16(hi2)
					p2 := pos.Board[b2*9+kc]
					if p2 == eCannonP {
						f2c = true
					} else if p2 == eRookP {
						f2r = true
					}
				}
			}
		}
		if ((eRC0 & thrRankMask[kr][0]) | (eRC1 & thrRankMask[kr][1])) != 0 {
			rOcc := pos.RankOcc[kr]
			if lo := rOcc & thrLoMask16[kc]; lo != 0 {
				b1 := 15 - bits.LeadingZeros16(lo)
				p := pos.Board[kr*9+b1]
				if p == eCannonP {
					r1c = true
				} else if p == eRookP {
					r1r = true
				}
				if lo2 := lo ^ (uint16(1) << uint(b1)); lo2 != 0 {
					b2 := 15 - bits.LeadingZeros16(lo2)
					p2 := pos.Board[kr*9+b2]
					if p2 == eCannonP {
						r2c = true
					} else if p2 == eRookP {
						r2r = true
					}
				}
			}
			if hi := rOcc & thrHiMask16[kc]; hi != 0 {
				b1 := bits.TrailingZeros16(hi)
				p := pos.Board[kr*9+b1]
				if p == eCannonP {
					r1c = true
				} else if p == eRookP {
					r1r = true
				}
				if hi2 := hi & (hi - 1); hi2 != 0 {
					b2 := bits.TrailingZeros16(hi2)
					p2 := pos.Board[kr*9+b2]
					if p2 == eCannonP {
						r2c = true
					} else if p2 == eRookP {
						r2r = true
					}
				}
			}
		}
		if f1c && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 0)
			cnt++
		}
		if r1c && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 1)
			cnt++
		}
		if f2c && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 2)
			cnt++
		}
		if r2c && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 3)
			cnt++
		}
		if f1r && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 4)
			cnt++
		}
		if r1r && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 5)
			cnt++
		}
		if f2r && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 6)
			cnt++
		}
		if r2r && cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 7)
			cnt++
		}

		advPiece := MakePiece(s, PtAdvisor)
		var advisors int
		if s == ColorRed {
			advisors = bits.OnesCount64(pos.PieceBB[advPiece][1] & thrAdvMask[0])
		} else {
			advisors = bits.OnesCount64(pos.PieceBB[advPiece][0] & thrAdvMask[1])
		}
		missingAdv := 2 - advisors
		if missingAdv < 0 {
			missingAdv = 0
		} else if missingAdv > 2 {
			missingAdv = 2
		}

		var mbb0, mbb1 uint64
		if s == ColorRed {
			mbb0 = pos.MajorBB[e][0] & 0x8000000000000000
			mbb1 = pos.MajorBB[e][1]
		} else {
			mbb0 = pos.MajorBB[e][0] & ((uint64(1) << 27) - 1)
		}
		eMajLast3 := bits.OnesCount64(mbb0) + bits.OnesCount64(mbb1)
		if eMajLast3 > 3 {
			eMajLast3 = 3
		}
		em := int(pos.MajorCount[e])
		eMajBucket := 3
		if em <= 1 {
			eMajBucket = 0
		} else if em <= 3 {
			eMajBucket = 1
		} else if em == 4 {
			eMajBucket = 2
		}
		if cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 8 + (missingAdv*4+eMajLast3)*4 + eMajBucket)
			cnt++
		}

		esc := 0
		if kc >= 3 && kc <= 5 && ((s == ColorRed && kr >= 7 && kr <= 9) || (s == ColorBlack && kr >= 0 && kr <= 2)) {
			if s == ColorRed {
				esc = bits.OnesCount64(thrPalaceAdjMask[0][ksq] &^ pos.ColorBB[0][1])
			} else {
				esc = bits.OnesCount64(thrPalaceAdjMask[1][ksq] &^ pos.ColorBB[1][0])
			}
		} else {
			minR, maxR := 7, 9
			if s == ColorBlack {
				minR, maxR = 0, 2
			}
			if kr > minR {
				if p := pos.Board[(kr-1)*9+kc]; p == EmptyPiece || PieceColor(p) != s {
					esc++
				}
			}
			if kr < maxR {
				if p := pos.Board[(kr+1)*9+kc]; p == EmptyPiece || PieceColor(p) != s {
					esc++
				}
			}
			if kc > 3 {
				if p := pos.Board[kr*9+kc-1]; p == EmptyPiece || PieceColor(p) != s {
					esc++
				}
			}
			if kc < 5 {
				if p := pos.Board[kr*9+kc+1]; p == EmptyPiece || PieceColor(p) != s {
					esc++
				}
			}
		}
		if cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 56 + esc*4 + eMajLast3)
			cnt++
		}

		ePawnP := MakePiece(e, PtSoldier)
		var nearPawns int
		if s == ColorRed {
			nearPawns = bits.OnesCount64(pos.PieceBB[ePawnP][0]&thrNearPawnMask[0][kc][0]) +
				bits.OnesCount64(pos.PieceBB[ePawnP][1]&thrNearPawnMask[0][kc][1])
		} else {
			nearPawns = bits.OnesCount64(pos.PieceBB[ePawnP][0] & thrNearPawnMask[1][kc][0])
		}
		if nearPawns > 4 {
			nearPawns = 4
		}
		advMissingFlag := 0
		if missingAdv > 0 {
			advMissingFlag = 1
		}
		if cnt < MaxThrActive {
			outIdx[cnt] = uint16(off + 76 + nearPawns*2 + advMissingFlag)
			cnt++
		}
	}
	return cnt
}

func EvaluateThr64Scalar(pos *Position, mirror uint8, outBucket int) int {
	var idxs [MaxThrActive]uint16
	n := ExtractThreatsSTM(pos, mirror, &idxs)
	var acc [Thr64Hidden]int16 = GlobalThr64.BThr
	for i := 0; i < n; i++ {
		w := &GlobalThr64.WThr[idxs[i]]
		for h := 0; h < Thr64Hidden; h++ {
			acc[h] += w[h]
		}
	}
	wOut := &GlobalThr64.WOut[outBucket]
	var sum32 int32
	for h := 0; h < Thr64Hidden; h++ {
		v := int32(acc[h])
		if v < 0 {
			v = 0
		} else if v > NNUEQA {
			v = NNUEQA
		}
		sum32 += (v * v) * int32(wOut[h])
	}
	num := (int64(sum32) + int64(GlobalThr64.BOut[outBucket])*int64(NNUEQA)) * int64(NNUEScale)
	return int(num / NNUEDenom)
}

func EvaluateThr64(pos *Position, mirror uint8, outBucket int) int {
	if !nnueUseAVX2 {
		return EvaluateThr64Scalar(pos, mirror, outBucket)
	}
	var idxs [MaxThrActive]uint16
	n := ExtractThreatsSTM(pos, mirror, &idxs)
	var idxPtr *uint16
	if n > 0 {
		idxPtr = &idxs[0]
	}
	sum32 := yjn5ThrForward64AVX2(
		&GlobalThr64.WThr[0][0],
		&GlobalThr64.BThr[0],
		&GlobalThr64.WOut[outBucket][0],
		idxPtr,
		n,
		&GlobalNNUE.QAVec[0],
	)
	num := (int64(sum32) + int64(GlobalThr64.BOut[outBucket])*int64(NNUEQA)) * int64(NNUEScale)
	return int(num / NNUEDenom)
}

var (
	thrAdvSq = [2][5]uint8{
		{66, 68, 76, 84, 86}, // Red
		{3, 5, 13, 21, 23},   // Black
	}
	thrCanonSq       [2][2][90]uint16
	thrVicOff        [2][16]int16
	thrHorseReach    [90][2]uint64
	thrHorseLegDelta [39]int8
	thrLoMask16      [10]uint16
	thrHiMask16      [10]uint16
	thrRankMask      [10][2]uint64
	thrFileMask      [9][2]uint64
	thrAdvMask       [2]uint64
	thrNearPawnMask  [2][9][2]uint64
	thrPalaceAdjMask [2][90]uint64
)

func init() {
	for persp := 0; persp < 2; persp++ {
		for m := 0; m < 2; m++ {
			for sq := 0; sq < 90; sq++ {
				r, c := sq/9, sq%9
				vr, vc := r, c
				if persp == ColorBlack {
					vr, vc = 9-r, 8-c
				}
				if m == 1 {
					vc = 8 - vc
				}
				thrCanonSq[persp][m][sq] = uint16(vr*9 + vc)
			}
		}
	}

	// Victim offset table indexed by [enemyColor][piece]
	for e := 0; e < 2; e++ {
		for p := 0; p < 16; p++ {
			thrVicOff[e][p] = -1
		}
		thrVicOff[e][MakePiece(e, PtKing)] = 0
		thrVicOff[e][MakePiece(e, PtAdvisor)] = 0
		thrVicOff[e][MakePiece(e, PtElephant)] = 0
		thrVicOff[e][MakePiece(e, PtHorse)] = 90
		thrVicOff[e][MakePiece(e, PtCannon)] = 90
		thrVicOff[e][MakePiece(e, PtChariot)] = 180
	}

	// Independent horse reach bitboards & leg delta table (no dependency on tables.go init order)
	horseVecs := [8][4]int{
		{-2, -1, -1, 0},
		{-2, 1, -1, 0},
		{-1, -2, 0, -1},
		{-1, 2, 0, 1},
		{1, -2, 0, -1},
		{1, 2, 0, 1},
		{2, -1, 1, 0},
		{2, 1, 1, 0},
	}
	for _, hv := range horseVecs {
		delta := hv[0]*9 + hv[1]
		legDelta := hv[2]*9 + hv[3]
		thrHorseLegDelta[delta+19] = int8(legDelta)
	}
	for sq := 0; sq < 90; sq++ {
		r, c := sq/9, sq%9
		for _, hv := range horseVecs {
			nr, nc := r+hv[0], c+hv[1]
			if nr >= 0 && nr < 10 && nc >= 0 && nc < 9 {
				tsq := nr*9 + nc
				legSq := (r+hv[2])*9 + (c + hv[3])
				if sq+int(thrHorseLegDelta[tsq-sq+19]) != legSq {
					panic("thrHorseLegDelta mismatch")
				}
				thrHorseReach[sq][tsq>>6] |= uint64(1) << uint(tsq&63)
			}
		}
	}

	// Low/high bit masks for rank/file scans
	for i := 0; i < 10; i++ {
		thrLoMask16[i] = (uint16(1) << uint(i)) - 1
		thrHiMask16[i] = ^((uint16(1) << uint(i+1)) - 1)
	}

	// Rank and file 90-bit masks
	for sq := 0; sq < 90; sq++ {
		r, c := sq/9, sq%9
		w := sq >> 6
		bit := uint64(1) << uint(sq&63)
		thrRankMask[r][w] |= bit
		thrFileMask[c][w] |= bit
	}

	// Advisor masks (Red stored in word 1, Black stored in word 0)
	for _, sq := range thrAdvSq[ColorRed] {
		thrAdvMask[0] |= uint64(1) << uint(sq-64)
	}
	for _, sq := range thrAdvSq[ColorBlack] {
		thrAdvMask[1] |= uint64(1) << uint(sq)
	}

	// Near enemy pawn masks (|c - kc| <= 2 in defender's last 4 ranks)
	for kc := 0; kc < 9; kc++ {
		for r := 6; r <= 9; r++ {
			for c := 0; c < 9; c++ {
				if c-kc >= -2 && c-kc <= 2 {
					sq := r*9 + c
					thrNearPawnMask[0][kc][sq>>6] |= uint64(1) << uint(sq&63)
				}
			}
		}
		for r := 0; r <= 3; r++ {
			for c := 0; c < 9; c++ {
				if c-kc >= -2 && c-kc <= 2 {
					sq := r*9 + c
					thrNearPawnMask[1][kc][sq>>6] |= uint64(1) << uint(sq&63)
				}
			}
		}
	}

	// Palace adjacent masks (Red in word 1, Black in word 0)
	for r := 7; r <= 9; r++ {
		for c := 3; c <= 5; c++ {
			ksq := r*9 + c
			var m uint64
			if r > 7 {
				m |= uint64(1) << uint((r-1)*9+c-64)
			}
			if r < 9 {
				m |= uint64(1) << uint((r+1)*9+c-64)
			}
			if c > 3 {
				m |= uint64(1) << uint(r*9+c-1-64)
			}
			if c < 5 {
				m |= uint64(1) << uint(r*9+c+1-64)
			}
			thrPalaceAdjMask[0][ksq] = m
		}
	}
	for r := 0; r <= 2; r++ {
		for c := 3; c <= 5; c++ {
			ksq := r*9 + c
			var m uint64
			if r > 0 {
				m |= uint64(1) << uint((r-1)*9+c)
			}
			if r < 2 {
				m |= uint64(1) << uint((r+1)*9+c)
			}
			if c > 3 {
				m |= uint64(1) << uint(r*9+c-1)
			}
			if c < 5 {
				m |= uint64(1) << uint(r*9+c+1)
			}
			thrPalaceAdjMask[1][ksq] = m
		}
	}
}

func pushThr(outIdx *[2][MaxThrActive]uint16, outCnt *[2]int, persp int, idx int) {
	c := outCnt[persp]
	if c < MaxThrActive {
		outIdx[persp][c] = uint16(idx)
		outCnt[persp] = c + 1
	}
}

func thrVicSlot(pt int) int {
	switch pt {
	case PtChariot:
		return 2
	case PtHorse, PtCannon:
		return 1
	case PtKing, PtAdvisor, PtElephant:
		return 0
	default:
		return -1
	}
}

// ExtractThreats extracts YJN5 sparse threat indices for both perspectives:
//   Block A (0..1619):    Major piece (R/C/N) direct attacks on non-soldier enemy pieces
//   Block B (1620..1791): King-safety & palace status (86 dims x 2 sides)
func ExtractThreats(pos *Position, mirror [2]uint8, outIdx *[2][MaxThrActive]uint16, outCnt *[2]int) {
	outCnt[0] = 0
	outCnt[1] = 0

	// --- Block A: MajorBB[0] | MajorBB[1] direct attacks ---
	for word := 0; word < 2; word++ {
		baseSq := word << 6
		for bb := pos.MajorBB[0][word] | pos.MajorBB[1][word]; bb != 0; bb &= bb - 1 {
			sq := baseSq + bits.TrailingZeros64(bb)
			p := pos.Board[sq]
			attColor := PieceColor(p)
			pt := PieceTypeOf(p)
			r := int(SqRow[sq])
			c := int(SqCol[sq])

			switch pt {
			case PtChariot:
				rMask := RankFirstBlockerMask[c][pos.RankOcc[r]]
				for m := rMask; m != 0; m &= m - 1 {
					tc := bits.TrailingZeros16(m)
					tsq := r*9 + tc
					tp := pos.Board[tsq]
					if PieceColor(tp) != attColor {
						if vs := thrVicSlot(PieceTypeOf(tp)); vs >= 0 {
							base0 := (attColor*3+0)*3*90 + vs*90
							base1 := ((attColor^1)*3+0)*3*90 + vs*90
							pushThr(outIdx, outCnt, 0, base0+int(thrCanonSq[0][mirror[0]][tsq]))
							pushThr(outIdx, outCnt, 1, base1+int(thrCanonSq[1][mirror[1]][tsq]))
						}
					}
				}
				fMask := FileFirstBlockerMask[r][pos.FileOcc[c]]
				for m := fMask; m != 0; m &= m - 1 {
					tr := bits.TrailingZeros16(m)
					tsq := tr*9 + c
					tp := pos.Board[tsq]
					if PieceColor(tp) != attColor {
						if vs := thrVicSlot(PieceTypeOf(tp)); vs >= 0 {
							base0 := (attColor*3+0)*3*90 + vs*90
							base1 := ((attColor^1)*3+0)*3*90 + vs*90
							pushThr(outIdx, outCnt, 0, base0+int(thrCanonSq[0][mirror[0]][tsq]))
							pushThr(outIdx, outCnt, 1, base1+int(thrCanonSq[1][mirror[1]][tsq]))
						}
					}
				}

			case PtCannon:
				rMask := RankSecondBlockerMask[c][pos.RankOcc[r]]
				for m := rMask; m != 0; m &= m - 1 {
					tc := bits.TrailingZeros16(m)
					tsq := r*9 + tc
					tp := pos.Board[tsq]
					if PieceColor(tp) != attColor {
						if vs := thrVicSlot(PieceTypeOf(tp)); vs >= 0 {
							base0 := (attColor*3+1)*3*90 + vs*90
							base1 := ((attColor^1)*3+1)*3*90 + vs*90
							pushThr(outIdx, outCnt, 0, base0+int(thrCanonSq[0][mirror[0]][tsq]))
							pushThr(outIdx, outCnt, 1, base1+int(thrCanonSq[1][mirror[1]][tsq]))
						}
					}
				}
				fMask := FileSecondBlockerMask[r][pos.FileOcc[c]]
				for m := fMask; m != 0; m &= m - 1 {
					tr := bits.TrailingZeros16(m)
					tsq := tr*9 + c
					tp := pos.Board[tsq]
					if PieceColor(tp) != attColor {
						if vs := thrVicSlot(PieceTypeOf(tp)); vs >= 0 {
							base0 := (attColor*3+1)*3*90 + vs*90
							base1 := ((attColor^1)*3+1)*3*90 + vs*90
							pushThr(outIdx, outCnt, 0, base0+int(thrCanonSq[0][mirror[0]][tsq]))
							pushThr(outIdx, outCnt, 1, base1+int(thrCanonSq[1][mirror[1]][tsq]))
						}
					}
				}

			case PtHorse:
				hc := int(HorseMoveCount[sq])
				hl := &HorseMoves[sq]
				for i := 0; i < hc; i++ {
					hm := hl[i]
					if pos.Board[hm.Block] != EmptyPiece {
						continue
					}
					tsq := int(hm.Target)
					tp := pos.Board[tsq]
					if tp != EmptyPiece && PieceColor(tp) != attColor {
						if vs := thrVicSlot(PieceTypeOf(tp)); vs >= 0 {
							base0 := (attColor*3+2)*3*90 + vs*90
							base1 := ((attColor^1)*3+2)*3*90 + vs*90
							pushThr(outIdx, outCnt, 0, base0+int(thrCanonSq[0][mirror[0]][tsq]))
							pushThr(outIdx, outCnt, 1, base1+int(thrCanonSq[1][mirror[1]][tsq]))
						}
					}
				}
			}
		}
	}

	// --- Block B: King-Safety & Palace Status (86 dims per side) ---
	for s := 0; s < 2; s++ {
		e := s ^ 1
		off0 := ThrBlockBOff + s*ThrSideStride
		off1 := ThrBlockBOff + (s^1)*ThrSideStride
		ksq := int(pos.KingSq[s])
		kr := int(SqRow[ksq])
		kc := int(SqCol[ksq])
		fOcc := pos.FileOcc[kc]
		rOcc := pos.RankOcc[kr]
		f1 := FileFirstBlockerMask[kr][fOcc]
		f2 := FileSecondBlockerMask[kr][fOcc]
		r1 := RankFirstBlockerMask[kc][rOcc]
		r2 := RankSecondBlockerMask[kc][rOcc]
		eCannonP := MakePiece(e, PtCannon)
		eRookP := MakePiece(e, PtChariot)

		// Flags 0..7
		for m := f1; m != 0; m &= m - 1 {
			p := pos.Board[bits.TrailingZeros16(m)*9+kc]
			if p == eCannonP {
				pushThr(outIdx, outCnt, 0, off0+0)
				pushThr(outIdx, outCnt, 1, off1+0)
				break
			}
		}
		for m := r1; m != 0; m &= m - 1 {
			p := pos.Board[kr*9+bits.TrailingZeros16(m)]
			if p == eCannonP {
				pushThr(outIdx, outCnt, 0, off0+1)
				pushThr(outIdx, outCnt, 1, off1+1)
				break
			}
		}
		for m := f2; m != 0; m &= m - 1 {
			p := pos.Board[bits.TrailingZeros16(m)*9+kc]
			if p == eCannonP {
				pushThr(outIdx, outCnt, 0, off0+2)
				pushThr(outIdx, outCnt, 1, off1+2)
				break
			}
		}
		for m := r2; m != 0; m &= m - 1 {
			p := pos.Board[kr*9+bits.TrailingZeros16(m)]
			if p == eCannonP {
				pushThr(outIdx, outCnt, 0, off0+3)
				pushThr(outIdx, outCnt, 1, off1+3)
				break
			}
		}
		for m := f1; m != 0; m &= m - 1 {
			p := pos.Board[bits.TrailingZeros16(m)*9+kc]
			if p == eRookP {
				pushThr(outIdx, outCnt, 0, off0+4)
				pushThr(outIdx, outCnt, 1, off1+4)
				break
			}
		}
		for m := r1; m != 0; m &= m - 1 {
			p := pos.Board[kr*9+bits.TrailingZeros16(m)]
			if p == eRookP {
				pushThr(outIdx, outCnt, 0, off0+5)
				pushThr(outIdx, outCnt, 1, off1+5)
				break
			}
		}
		for m := f2; m != 0; m &= m - 1 {
			p := pos.Board[bits.TrailingZeros16(m)*9+kc]
			if p == eRookP {
				pushThr(outIdx, outCnt, 0, off0+6)
				pushThr(outIdx, outCnt, 1, off1+6)
				break
			}
		}
		for m := r2; m != 0; m &= m - 1 {
			p := pos.Board[kr*9+bits.TrailingZeros16(m)]
			if p == eRookP {
				pushThr(outIdx, outCnt, 0, off0+7)
				pushThr(outIdx, outCnt, 1, off1+7)
				break
			}
		}

		// Advisors
		advPiece := MakePiece(s, PtAdvisor)
		advisors := 0
		for _, sq := range thrAdvSq[s] {
			if pos.Board[sq] == advPiece {
				advisors++
			}
		}
		missingAdv := 2 - advisors
		if missingAdv < 0 {
			missingAdv = 0
		} else if missingAdv > 2 {
			missingAdv = 2
		}

		// Enemy majors in s's last 3 ranks
		var mbb0, mbb1 uint64
		if s == ColorRed {
			mbb0 = pos.MajorBB[e][0] & 0x8000000000000000 // bit 63
			mbb1 = pos.MajorBB[e][1]                      // bits 64..89
		} else {
			mbb0 = pos.MajorBB[e][0] & ((uint64(1) << 27) - 1)
		}
		eMajLast3 := bits.OnesCount64(mbb0) + bits.OnesCount64(mbb1)
		if eMajLast3 > 3 {
			eMajLast3 = 3
		}

		em := int(pos.MajorCount[e])
		eMajBucket := 3
		if em <= 1 {
			eMajBucket = 0
		} else if em <= 3 {
			eMajBucket = 1
		} else if em == 4 {
			eMajBucket = 2
		}

		oh1 := 8 + (missingAdv*4+eMajLast3)*4 + eMajBucket
		pushThr(outIdx, outCnt, 0, off0+oh1)
		pushThr(outIdx, outCnt, 1, off1+oh1)

		// Palace escape squares
		minR, maxR := 7, 9
		if s == ColorBlack {
			minR, maxR = 0, 2
		}
		esc := 0
		if kr > minR {
			if p := pos.Board[(kr-1)*9+kc]; p == EmptyPiece || PieceColor(p) != s {
				esc++
			}
		}
		if kr < maxR {
			if p := pos.Board[(kr+1)*9+kc]; p == EmptyPiece || PieceColor(p) != s {
				esc++
			}
		}
		if kc > 3 {
			if p := pos.Board[kr*9+kc-1]; p == EmptyPiece || PieceColor(p) != s {
				esc++
			}
		}
		if kc < 5 {
			if p := pos.Board[kr*9+kc+1]; p == EmptyPiece || PieceColor(p) != s {
				esc++
			}
		}
		oh2 := 56 + esc*4 + eMajLast3
		pushThr(outIdx, outCnt, 0, off0+oh2)
		pushThr(outIdx, outCnt, 1, off1+oh2)

		// Near enemy pawns in s's last 4 ranks with |c - kc| <= 2
		var pbb0, pbb1 uint64
		if s == ColorRed {
			pbb0 = (pos.ColorBB[e][0] &^ pos.MajorBB[e][0]) & 0xFFC0000000000000
			pbb1 = pos.ColorBB[e][1] &^ pos.MajorBB[e][1]
		} else {
			pbb0 = (pos.ColorBB[e][0] &^ pos.MajorBB[e][0]) & ((uint64(1) << 36) - 1)
		}
		ePawnP := MakePiece(e, PtSoldier)
		nearPawns := 0
		for pbb0 != 0 {
			sq := bits.TrailingZeros64(pbb0)
			pbb0 &= pbb0 - 1
			if pos.Board[sq] == ePawnP {
				dc := int(SqCol[sq]) - kc
				if dc >= -2 && dc <= 2 {
					nearPawns++
				}
			}
		}
		for pbb1 != 0 {
			sq := 64 + bits.TrailingZeros64(pbb1)
			pbb1 &= pbb1 - 1
			if pos.Board[sq] == ePawnP {
				dc := int(SqCol[sq]) - kc
				if dc >= -2 && dc <= 2 {
					nearPawns++
				}
			}
		}
		if nearPawns > 4 {
			nearPawns = 4
		}
		advMissingFlag := 0
		if missingAdv > 0 {
			advMissingFlag = 1
		}
		oh3 := 76 + nearPawns*2 + advMissingFlag
		pushThr(outIdx, outCnt, 0, off0+oh3)
		pushThr(outIdx, outCnt, 1, off1+oh3)
	}
}

func formatThrList(idx *[MaxThrActive]uint16, cnt int) string {
	b := make([]byte, 0, cnt*5)
	for i := 0; i < cnt; i++ {
		if i > 0 {
			b = append(b, ',')
		}
		b = append(b, fmt.Sprintf("%d", idx[i])...)
	}
	return string(b)
}

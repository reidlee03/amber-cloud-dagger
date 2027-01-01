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
	NNUEBuckets       = 6
	NNUEBaseFeatures   = 14 * 90                               // 1260
	NNUEFeatures       = NNUEBuckets * NNUEBaseFeatures        // 7560
	NNUEThreatFeatures = 1792                                  // YJN5 sparse threat features (1620 + 172)
	NNUEHidden         = 256                                   // legacy YJN1 width
	NNUEMaxHidden     = networkWidth                          // compile-time width: 512 (!pro) or 1024 (pro)
	NNUEYJN3Hidden    = 512                                   // fixed width of the experimental YJN3 MLP
	NNUEMaxOutBuckets = 8                                     // YJN2 / YJN3 material-phase output buckets
	NNUEYJN3L1Out     = 16                                    // YJN3 MLP L1 width (DualAct -> 32 inputs to L2)
	NNUEYJN3L2Out     = 32                                    // YJN3 MLP L2 width
	NNUEYJN3QA        = 127                                   // YJN3 FT quantization scale
	NNUEYJN3QW        = 64                                    // YJN3 dense weight quantization scale (>> 6)
	NNUEYJN3Denom     = int64(NNUEYJN3QA) * int64(NNUEYJN3QW) // 8,128
	NNUEQA            = 181
	NNUEQB            = 64
	NNUEScale         = 400
	NNUEDenom         = int64(NNUEQA) * int64(NNUEQA) * int64(NNUEQB) // 2,096,704
)

type KingOrient struct {
	Bucket uint8
	Mirror uint8
}

type NNUENetwork struct {
	Format     int // 1 = YJN1 (256x1), 2 = YJN2 (512x8 linear), 3 = YJN3 (512x8 Pairwise + 3-layer MLP)
	Hidden     int
	OutBuckets int
	W1         [NNUEFeatures][NNUEMaxHidden]int16
	B1         [NNUEMaxHidden]int16
	PSQT       [NNUEFeatures][NNUEMaxOutBuckets]int16
	// YJN1 / YJN2 linear output head
	W2STM  [NNUEMaxOutBuckets][NNUEMaxHidden]int16
	W2NSTM [NNUEMaxOutBuckets][NNUEMaxHidden]int16
	B2     [NNUEMaxOutBuckets]int32
	// YJN3 multi-layer output head (Pairwise 512 -> L1(16) -> DualAct(32) -> L2(32) -> L3(1))
	// YJN3 keeps its own fixed 512-wide layout: the AVX2 L1 kernel uses a
	// hard-coded 512-byte row stride for the 16 hidden neurons.
	L1W [NNUEMaxOutBuckets][NNUEYJN3L1Out][NNUEYJN3Hidden]int8
	L1B [NNUEMaxOutBuckets][NNUEYJN3L1Out]int32
	L2W [NNUEMaxOutBuckets][NNUEYJN3L2Out][NNUEYJN3L2Out]int8
	L2B [NNUEMaxOutBuckets][NNUEYJN3L2Out]int32
	L3W [NNUEMaxOutBuckets][NNUEYJN3L2Out]int8
	L3B [NNUEMaxOutBuckets]int32

	QAVec     [16]int16
	QA3Vec    [16]int16
	Ones16Vec [16]int16
	Loaded    bool
	Source    string
	Gen       uint64
}

type FinnyEntry struct {
	val   [NNUEMaxHidden]int16
	psqt  [NNUEMaxOutBuckets]int32
	board [90]uint8
	valid bool
}

type FinnyTable struct {
	gen     uint64
	entries [2][NNUEBuckets][2]FinnyEntry
}

type Accumulator struct {
	Val    [2][NNUEMaxHidden]int16
	PSQT   [2][NNUEMaxOutBuckets]int32
	Bucket [2]uint8
	Mirror [2]uint8
}

var (
	GlobalNNUE       NNUENetwork
	KingOrientTable  [2][90]KingOrient
	NNUEFeatIdxTable [2][NNUEBuckets][2][16][90]uint16
)

func init() {
	for i := 0; i < 16; i++ {
		GlobalNNUE.QAVec[i] = NNUEQA
		GlobalNNUE.QA3Vec[i] = NNUEYJN3QA
		GlobalNNUE.Ones16Vec[i] = 1
	}
	initNNUETables()
	initFallbackNNUE(&GlobalNNUE)
}

func initNNUETables() {
	for persp := 0; persp < 2; persp++ {
		for ksq := 0; ksq < 90; ksq++ {
			r, c := ksq/9, ksq%9
			var kvr, kvc int
			if persp == ColorRed {
				kvr, kvc = r, c
			} else {
				kvr, kvc = 9-r, 8-c
			}
			cr := kvr
			if cr < 7 {
				cr = 7
			} else if cr > 9 {
				cr = 9
			}
			cc := kvc
			if cc < 3 {
				cc = 3
			} else if cc > 5 {
				cc = 5
			}
			var mirror uint8
			canonC := cc
			if cc == 5 {
				mirror = 1
				canonC = 8 - cc
			}
			rowBucket := 9 - cr
			colBucket := 1
			if canonC == 4 {
				colBucket = 0
			}
			KingOrientTable[persp][ksq] = KingOrient{
				Bucket: uint8(rowBucket*2 + colBucket),
				Mirror: mirror,
			}
		}

		for b := 0; b < NNUEBuckets; b++ {
			bOffset := b * NNUEBaseFeatures
			for m := 0; m < 2; m++ {
				for color := 0; color < 2; color++ {
					rel := 0
					if color != persp {
						rel = 1
					}
					for pt := 0; pt < 7; pt++ {
						p := MakePiece(color, pt)
						slot := rel*7 + pt
						for sq := 0; sq < 90; sq++ {
							r, c := sq/9, sq%9
							var vr, vc int
							if persp == ColorRed {
								vr, vc = r, c
							} else {
								vr, vc = 9-r, 8-c
							}
							if m == 1 {
								vc = 8 - vc
							}
							csq := vr*9 + vc
							NNUEFeatIdxTable[persp][b][m][p][sq] = uint16(bOffset + slot*90 + csq)
						}
					}
				}
			}
		}
	}
}

func initFallbackNNUE(net *NNUENetwork) {
	net.Hidden = NNUEHidden
	net.OutBuckets = 1
	// Clean classical PSQT prior used only if no NNUE binary is loaded yet.
	for b := 0; b < NNUEBuckets; b++ {
		bOffset := b * NNUEBaseFeatures
		for rel := 0; rel < 2; rel++ {
			sign := int16(1)
			if rel == 1 {
				sign = -1
			}
			for pt := 0; pt < 7; pt++ {
				base := int16(PieceValue[pt])
				if pt == PtKing {
					base = 0
				}
				for sq := 0; sq < 90; sq++ {
					r, c := sq/9, sq%9
					var bonus int16
					if pt == PtSoldier {
						crossed := (rel == 0 && r <= 4) || (rel == 1 && r >= 5)
						if crossed {
							bonus += 80
							if c >= 2 && c <= 6 {
								bonus += 20
							}
						}
					} else if pt == PtChariot || pt == PtCannon || pt == PtHorse {
						if c >= 2 && c <= 6 {
							bonus += 12
						}
					}
					idx := bOffset + (rel*7+pt)*90 + sq
					net.PSQT[idx][0] = sign * (base + bonus)
				}
			}
		}
	}
	net.Source = "classical-psqt-fallback"
	net.Gen++
}

// OutputBucket maps total piece count (2..32) to a material-phase bucket [0..OutBuckets-1].
func (pos *Position) OutputBucket() int {
	if GlobalNNUE.OutBuckets <= 1 {
		return 0
	}
	pcs := bits.OnesCount64(pos.ColorBB[0][0]) + bits.OnesCount64(pos.ColorBB[0][1]) +
		bits.OnesCount64(pos.ColorBB[1][0]) + bits.OnesCount64(pos.ColorBB[1][1])
	b := (pcs - 2) / 4
	if b < 0 {
		return 0
	}
	if b >= GlobalNNUE.OutBuckets {
		return GlobalNNUE.OutBuckets - 1
	}
	return b
}

func LoadNNUEFromReader(r io.Reader, source string) error {
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return err
	}
	switch string(magic[:]) {
	case "YJN1":
		var header [3]uint32
		if err := binary.Read(r, binary.LittleEndian, &header); err != nil {
			return err
		}
		if header[0] != 1 || header[1] != NNUEFeatures || header[2] != NNUEHidden {
			return fmt.Errorf("incompatible YJN1 header v=%d f=%d h=%d", header[0], header[1], header[2])
		}
		const payloadBytes = NNUEFeatures*NNUEHidden*2 + NNUEHidden*2 + NNUEFeatures*2 + NNUEHidden*2*2 + 4
		buf := make([]byte, payloadBytes)
		if _, err := io.ReadFull(r, buf); err != nil {
			return err
		}
		off := 0
		for f := 0; f < NNUEFeatures; f++ {
			for h := 0; h < NNUEHidden; h++ {
				GlobalNNUE.W1[f][h] = int16(binary.LittleEndian.Uint16(buf[off:]))
				off += 2
			}
		}
		for h := 0; h < NNUEHidden; h++ {
			GlobalNNUE.B1[h] = int16(binary.LittleEndian.Uint16(buf[off:]))
			off += 2
		}
		for f := 0; f < NNUEFeatures; f++ {
			GlobalNNUE.PSQT[f][0] = int16(binary.LittleEndian.Uint16(buf[off:]))
			off += 2
		}
		for h := 0; h < NNUEHidden; h++ {
			GlobalNNUE.W2STM[0][h] = int16(binary.LittleEndian.Uint16(buf[off:]))
			off += 2
		}
		for h := 0; h < NNUEHidden; h++ {
			GlobalNNUE.W2NSTM[0][h] = int16(binary.LittleEndian.Uint16(buf[off:]))
			off += 2
		}
		GlobalNNUE.B2[0] = int32(binary.LittleEndian.Uint32(buf[off:]))
		GlobalNNUE.Format = 1
		GlobalNNUE.Hidden = NNUEHidden
		GlobalNNUE.OutBuckets = 1
		GlobalNNUE.Loaded = true
		GlobalNNUE.Source = source
		GlobalNNUE.Gen++
		return nil

	case "YJN2":
		var header [4]uint32
		if err := binary.Read(r, binary.LittleEndian, &header); err != nil {
			return err
		}
		version, feats, hidden, outB := int(header[0]), int(header[1]), int(header[2]), int(header[3])
		if version != 2 || feats != NNUEFeatures || (hidden != 256 && hidden != 512 && hidden != 768 && hidden != 1024) || hidden > NNUEMaxHidden || outB < 1 || outB > NNUEMaxOutBuckets {
			return fmt.Errorf("incompatible YJN2 header v=%d f=%d h=%d ob=%d", version, feats, hidden, outB)
		}
		payloadBytes := feats*hidden*2 + hidden*2 + feats*outB*2 + outB*hidden*2*2 + outB*4
		buf := make([]byte, payloadBytes)
		if _, err := io.ReadFull(r, buf); err != nil {
			return err
		}
		off := 0
		for f := 0; f < feats; f++ {
			for h := 0; h < hidden; h++ {
				GlobalNNUE.W1[f][h] = int16(binary.LittleEndian.Uint16(buf[off:]))
				off += 2
			}
		}
		for h := 0; h < hidden; h++ {
			GlobalNNUE.B1[h] = int16(binary.LittleEndian.Uint16(buf[off:]))
			off += 2
		}
		for f := 0; f < feats; f++ {
			for ob := 0; ob < outB; ob++ {
				GlobalNNUE.PSQT[f][ob] = int16(binary.LittleEndian.Uint16(buf[off:]))
				off += 2
			}
		}
		for ob := 0; ob < outB; ob++ {
			for h := 0; h < hidden; h++ {
				GlobalNNUE.W2STM[ob][h] = int16(binary.LittleEndian.Uint16(buf[off:]))
				off += 2
			}
		}
		for ob := 0; ob < outB; ob++ {
			for h := 0; h < hidden; h++ {
				GlobalNNUE.W2NSTM[ob][h] = int16(binary.LittleEndian.Uint16(buf[off:]))
				off += 2
			}
		}
		for ob := 0; ob < outB; ob++ {
			GlobalNNUE.B2[ob] = int32(binary.LittleEndian.Uint32(buf[off:]))
			off += 4
		}
		GlobalNNUE.Format = 2
		GlobalNNUE.Hidden = hidden
		GlobalNNUE.OutBuckets = outB
		GlobalNNUE.Loaded = true
		GlobalNNUE.Source = source
		GlobalNNUE.Gen++
		return nil

	case "YJN3":
		var header [6]uint32
		if err := binary.Read(r, binary.LittleEndian, &header); err != nil {
			return err
		}
		version, feats, hidden, outB, l1Out, l2Out := int(header[0]), int(header[1]), int(header[2]), int(header[3]), int(header[4]), int(header[5])
		if version != 3 || feats != NNUEFeatures || hidden != NNUEYJN3Hidden || outB < 1 || outB > NNUEMaxOutBuckets || l1Out != NNUEYJN3L1Out || l2Out != NNUEYJN3L2Out {
			return fmt.Errorf("incompatible YJN3 header v=%d f=%d h=%d ob=%d l1=%d l2=%d", version, feats, hidden, outB, l1Out, l2Out)
		}
		payloadBytes := feats*hidden*2 + hidden*2 + feats*outB*2 +
			outB*l1Out*hidden + outB*l1Out*4 +
			outB*l2Out*l2Out + outB*l2Out*4 +
			outB*l2Out + outB*4
		buf := make([]byte, payloadBytes)
		if _, err := io.ReadFull(r, buf); err != nil {
			return err
		}
		off := 0
		for f := 0; f < feats; f++ {
			for h := 0; h < hidden; h++ {
				GlobalNNUE.W1[f][h] = int16(binary.LittleEndian.Uint16(buf[off:]))
				off += 2
			}
		}
		for h := 0; h < hidden; h++ {
			GlobalNNUE.B1[h] = int16(binary.LittleEndian.Uint16(buf[off:]))
			off += 2
		}
		for f := 0; f < feats; f++ {
			for ob := 0; ob < outB; ob++ {
				GlobalNNUE.PSQT[f][ob] = int16(binary.LittleEndian.Uint16(buf[off:]))
				off += 2
			}
		}
		for ob := 0; ob < outB; ob++ {
			for j := 0; j < l1Out; j++ {
				for k := 0; k < hidden; k++ {
					GlobalNNUE.L1W[ob][j][k] = int8(buf[off])
					off++
				}
			}
		}
		for ob := 0; ob < outB; ob++ {
			for j := 0; j < l1Out; j++ {
				GlobalNNUE.L1B[ob][j] = int32(binary.LittleEndian.Uint32(buf[off:]))
				off += 4
			}
		}
		for ob := 0; ob < outB; ob++ {
			for j := 0; j < l2Out; j++ {
				for k := 0; k < l2Out; k++ {
					GlobalNNUE.L2W[ob][j][k] = int8(buf[off])
					off++
				}
			}
		}
		for ob := 0; ob < outB; ob++ {
			for j := 0; j < l2Out; j++ {
				GlobalNNUE.L2B[ob][j] = int32(binary.LittleEndian.Uint32(buf[off:]))
				off += 4
			}
		}
		for ob := 0; ob < outB; ob++ {
			for k := 0; k < l2Out; k++ {
				GlobalNNUE.L3W[ob][k] = int8(buf[off])
				off++
			}
		}
		for ob := 0; ob < outB; ob++ {
			GlobalNNUE.L3B[ob] = int32(binary.LittleEndian.Uint32(buf[off:]))
			off += 4
		}
		GlobalNNUE.Format = 3
		GlobalNNUE.Hidden = hidden
		GlobalNNUE.OutBuckets = outB
		GlobalNNUE.Loaded = true
		GlobalNNUE.Source = source
		GlobalNNUE.Gen++
		return nil

	default:
		return fmt.Errorf("invalid NNUE magic %q", string(magic[:]))
	}
}

func LoadNNUEFile(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return LoadNNUEFromReader(f, path)
}

func LoadEmbeddedOrDefaultNNUE(evalFile string) {
	candidates := []string{}
	if evalFile != "" {
		candidates = append(candidates, evalFile)
	}
	if exe, err := os.Executable(); err == nil {
		exeDir := filepath.Dir(exe)
		if evalFile != "" && !filepath.IsAbs(evalFile) {
			candidates = append(candidates, filepath.Join(exeDir, evalFile))
		}
		candidates = append(candidates, filepath.Join(exeDir, defaultNetwork))
	}
	candidates = append(candidates,
		defaultNetwork,
		filepath.Join("..", "engine", defaultNetwork),
	)

	for _, p := range candidates {
		if err := LoadNNUEFile(p); err == nil {
			return
		}
	}

	if len(embeddedNNUEGz) > 0 {
		if gz, err := gzip.NewReader(bytes.NewReader(embeddedNNUEGz)); err == nil {
			defer gz.Close()
			if err := LoadNNUEFromReader(gz, "embedded:"+defaultNetwork); err == nil {
				return
			}
		}
	}
}

// RefreshPerspective recomputes one perspective's accumulator from scratch.
func RefreshPerspective(pos *Position, acc *Accumulator, persp int) {
	ko := KingOrientTable[persp][pos.KingSq[persp]]
	acc.Bucket[persp] = ko.Bucket
	acc.Mirror[persp] = ko.Mirror
	hidden := GlobalNNUE.Hidden
	outB := GlobalNNUE.OutBuckets
	copy(acc.Val[persp][:hidden], GlobalNNUE.B1[:hidden])

	var psqtSum [NNUEMaxOutBuckets]int32
	table := &NNUEFeatIdxTable[persp][ko.Bucket][ko.Mirror]
	dst := &acc.Val[persp][0]

	if nnueUseAVX2 && ((NNUEMaxHidden == 512 && hidden == 512) || (NNUEMaxHidden == 768 && hidden == 768)) {
		var addList [32]uint16
		nAdd := 0
		for word := 0; word < 2; word++ {
			baseSq := word << 6
			for occ := pos.ColorBB[0][word] | pos.ColorBB[1][word]; occ != 0; occ &= occ - 1 {
				sq := baseSq + bits.TrailingZeros64(occ)
				p := pos.Board[sq]
				fIdx := table[p][sq]
				addList[nAdd] = fIdx
				nAdd++
				if outB == 1 {
					psqtSum[0] += int32(GlobalNNUE.PSQT[fIdx][0])
				} else if outB == 8 {
					pf := &GlobalNNUE.PSQT[fIdx]
					psqtSum[0] += int32(pf[0])
					psqtSum[1] += int32(pf[1])
					psqtSum[2] += int32(pf[2])
					psqtSum[3] += int32(pf[3])
					psqtSum[4] += int32(pf[4])
					psqtSum[5] += int32(pf[5])
					psqtSum[6] += int32(pf[6])
					psqtSum[7] += int32(pf[7])
				} else {
					pf := &GlobalNNUE.PSQT[fIdx]
					for ob := 0; ob < outB; ob++ {
						psqtSum[ob] += int32(pf[ob])
					}
				}
			}
		}
		if nAdd > 0 {
			if NNUEMaxHidden == 768 {
				nnueAccApplyDiff768AVX2(dst, &GlobalNNUE.W1[0][0], &addList[0], nAdd, nil, 0)
			} else {
				nnueAccApplyDiff512AVX2(dst, &GlobalNNUE.W1[0][0], &addList[0], nAdd, nil, 0)
			}
		}
		acc.PSQT[persp] = psqtSum
		return
	}

	for word := 0; word < 2; word++ {
		baseSq := word << 6
		for occ := pos.ColorBB[0][word] | pos.ColorBB[1][word]; occ != 0; occ &= occ - 1 {
			sq := baseSq + bits.TrailingZeros64(occ)
			p := pos.Board[sq]
			fIdx := table[p][sq]
			if outB == 1 {
				psqtSum[0] += int32(GlobalNNUE.PSQT[fIdx][0])
			} else if outB == 8 {
				pf := &GlobalNNUE.PSQT[fIdx]
				psqtSum[0] += int32(pf[0])
				psqtSum[1] += int32(pf[1])
				psqtSum[2] += int32(pf[2])
				psqtSum[3] += int32(pf[3])
				psqtSum[4] += int32(pf[4])
				psqtSum[5] += int32(pf[5])
				psqtSum[6] += int32(pf[6])
				psqtSum[7] += int32(pf[7])
			} else {
				pf := &GlobalNNUE.PSQT[fIdx]
				for ob := 0; ob < outB; ob++ {
					psqtSum[ob] += int32(pf[ob])
				}
			}
			if nnueUseAVX2 {
				if hidden == 1024 {
					nnueAccAdd1024AVX2(dst, &GlobalNNUE.W1[fIdx][0])
				} else if hidden == 768 {
					nnueAccAdd768AVX2(dst, &GlobalNNUE.W1[fIdx][0])
				} else if hidden == 512 {
					nnueAccAdd512AVX2(dst, &GlobalNNUE.W1[fIdx][0])
				} else {
					nnueAccAddAVX2(dst, &GlobalNNUE.W1[fIdx][0])
				}
			} else {
				w := &GlobalNNUE.W1[fIdx]
				for i := 0; i < hidden; i++ {
					acc.Val[persp][i] += w[i]
				}
			}
		}
	}
	acc.PSQT[persp] = psqtSum
}

// RefreshPerspectiveFinny refreshes one perspective using the per-worker Finny king-bucket cache.
func RefreshPerspectiveFinny(pos *Position, acc *Accumulator, persp int, ft *FinnyTable) {
	if ft.gen != GlobalNNUE.Gen {
		*ft = FinnyTable{gen: GlobalNNUE.Gen}
	}
	ko := KingOrientTable[persp][pos.KingSq[persp]]
	entry := &ft.entries[persp][ko.Bucket][ko.Mirror]
	if !entry.valid {
		RefreshPerspective(pos, acc, persp)
		entry.val = acc.Val[persp]
		entry.psqt = acc.PSQT[persp]
		entry.board = pos.Board
		entry.valid = true
		return
	}

	hidden := GlobalNNUE.Hidden
	outB := GlobalNNUE.OutBuckets
	table := &NNUEFeatIdxTable[persp][ko.Bucket][ko.Mirror]
	var addList [90]uint16
	var subList [90]uint16
	nAdd, nSub := 0, 0
	psqtSum := entry.psqt

	for sq := 0; sq < 90; sq++ {
		oldP := entry.board[sq]
		newP := pos.Board[sq]
		if oldP == newP {
			continue
		}
		if oldP != EmptyPiece {
			fIdx := table[oldP][sq]
			subList[nSub] = fIdx
			nSub++
			if outB == 8 {
				pf := &GlobalNNUE.PSQT[fIdx]
				psqtSum[0] -= int32(pf[0])
				psqtSum[1] -= int32(pf[1])
				psqtSum[2] -= int32(pf[2])
				psqtSum[3] -= int32(pf[3])
				psqtSum[4] -= int32(pf[4])
				psqtSum[5] -= int32(pf[5])
				psqtSum[6] -= int32(pf[6])
				psqtSum[7] -= int32(pf[7])
			} else {
				pf := &GlobalNNUE.PSQT[fIdx]
				for ob := 0; ob < outB; ob++ {
					psqtSum[ob] -= int32(pf[ob])
				}
			}
		}
		if newP != EmptyPiece {
			fIdx := table[newP][sq]
			addList[nAdd] = fIdx
			nAdd++
			if outB == 8 {
				pf := &GlobalNNUE.PSQT[fIdx]
				psqtSum[0] += int32(pf[0])
				psqtSum[1] += int32(pf[1])
				psqtSum[2] += int32(pf[2])
				psqtSum[3] += int32(pf[3])
				psqtSum[4] += int32(pf[4])
				psqtSum[5] += int32(pf[5])
				psqtSum[6] += int32(pf[6])
				psqtSum[7] += int32(pf[7])
			} else {
				pf := &GlobalNNUE.PSQT[fIdx]
				for ob := 0; ob < outB; ob++ {
					psqtSum[ob] += int32(pf[ob])
				}
			}
		}
		entry.board[sq] = newP
	}

	if nAdd > 0 || nSub > 0 {
		if nnueUseAVX2 && ((NNUEMaxHidden == 512 && hidden == 512) || (NNUEMaxHidden == 768 && hidden == 768)) {
			var addPtr, subPtr *uint16
			if nAdd > 0 {
				addPtr = &addList[0]
			}
			if nSub > 0 {
				subPtr = &subList[0]
			}
			if NNUEMaxHidden == 768 {
				nnueAccApplyDiff768AVX2(&entry.val[0], &GlobalNNUE.W1[0][0], addPtr, nAdd, subPtr, nSub)
			} else {
				nnueAccApplyDiff512AVX2(&entry.val[0], &GlobalNNUE.W1[0][0], addPtr, nAdd, subPtr, nSub)
			}
		} else {
			for i := 0; i < nAdd; i++ {
				w := &GlobalNNUE.W1[addList[i]]
				for h := 0; h < hidden; h++ {
					entry.val[h] += w[h]
				}
			}
			for i := 0; i < nSub; i++ {
				w := &GlobalNNUE.W1[subList[i]]
				for h := 0; h < hidden; h++ {
					entry.val[h] -= w[h]
				}
			}
		}
		entry.psqt = psqtSum
	}

	acc.Bucket[persp] = ko.Bucket
	acc.Mirror[persp] = ko.Mirror
	acc.Val[persp] = entry.val
	acc.PSQT[persp] = entry.psqt
}

func RefreshAccumulatorFinny(pos *Position, acc *Accumulator, ft *FinnyTable) {
	RefreshPerspectiveFinny(pos, acc, ColorRed, ft)
	RefreshPerspectiveFinny(pos, acc, ColorBlack, ft)
}

func RefreshAccumulator(pos *Position, acc *Accumulator) {
	RefreshPerspective(pos, acc, ColorRed)
	RefreshPerspective(pos, acc, ColorBlack)
}

// UpdateAccumulatorDeltaPersp updates a single perspective of dst from src without Position access.
func UpdateAccumulatorDeltaPersp(dst, src *Accumulator, persp int, movedPiece uint8, from, to int, captured uint8) {
	b := src.Bucket[persp]
	m := src.Mirror[persp]
	dst.Bucket[persp] = b
	dst.Mirror[persp] = m
	hidden := GlobalNNUE.Hidden
	outB := GlobalNNUE.OutBuckets

	table := &NNUEFeatIdxTable[persp][b][m]
	addIdx := table[movedPiece][to]
	subIdx := table[movedPiece][from]

	if captured == EmptyPiece {
		if outB == 1 {
			dst.PSQT[persp][0] = src.PSQT[persp][0] + int32(GlobalNNUE.PSQT[addIdx][0]) - int32(GlobalNNUE.PSQT[subIdx][0])
		} else if outB == 8 {
			dp := &dst.PSQT[persp]
			sp := &src.PSQT[persp]
			pa := &GlobalNNUE.PSQT[addIdx]
			ps := &GlobalNNUE.PSQT[subIdx]
			dp[0] = sp[0] + int32(pa[0]) - int32(ps[0])
			dp[1] = sp[1] + int32(pa[1]) - int32(ps[1])
			dp[2] = sp[2] + int32(pa[2]) - int32(ps[2])
			dp[3] = sp[3] + int32(pa[3]) - int32(ps[3])
			dp[4] = sp[4] + int32(pa[4]) - int32(ps[4])
			dp[5] = sp[5] + int32(pa[5]) - int32(ps[5])
			dp[6] = sp[6] + int32(pa[6]) - int32(ps[6])
			dp[7] = sp[7] + int32(pa[7]) - int32(ps[7])
		} else {
			pa := &GlobalNNUE.PSQT[addIdx]
			ps := &GlobalNNUE.PSQT[subIdx]
			for ob := 0; ob < outB; ob++ {
				dst.PSQT[persp][ob] = src.PSQT[persp][ob] + int32(pa[ob]) - int32(ps[ob])
			}
		}
		if nnueUseAVX2 {
			if hidden == 1024 {
				nnueAccAddSub1024AVX2(&dst.Val[persp][0], &src.Val[persp][0], &GlobalNNUE.W1[addIdx][0], &GlobalNNUE.W1[subIdx][0])
			} else if hidden == 768 {
				nnueAccAddSub768AVX2(&dst.Val[persp][0], &src.Val[persp][0], &GlobalNNUE.W1[addIdx][0], &GlobalNNUE.W1[subIdx][0])
			} else if hidden == 512 {
				nnueAccAddSub512AVX2(&dst.Val[persp][0], &src.Val[persp][0], &GlobalNNUE.W1[addIdx][0], &GlobalNNUE.W1[subIdx][0])
			} else {
				nnueAccAddSubAVX2(&dst.Val[persp][0], &src.Val[persp][0], &GlobalNNUE.W1[addIdx][0], &GlobalNNUE.W1[subIdx][0])
			}
		} else {
			wAdd := &GlobalNNUE.W1[addIdx]
			wSub := &GlobalNNUE.W1[subIdx]
			for i := 0; i < hidden; i++ {
				dst.Val[persp][i] = src.Val[persp][i] + wAdd[i] - wSub[i]
			}
		}
	} else {
		capIdx := table[captured][to]
		if outB == 1 {
			dst.PSQT[persp][0] = src.PSQT[persp][0] + int32(GlobalNNUE.PSQT[addIdx][0]) - int32(GlobalNNUE.PSQT[subIdx][0]) - int32(GlobalNNUE.PSQT[capIdx][0])
		} else if outB == 8 {
			dp := &dst.PSQT[persp]
			sp := &src.PSQT[persp]
			pa := &GlobalNNUE.PSQT[addIdx]
			ps := &GlobalNNUE.PSQT[subIdx]
			pc := &GlobalNNUE.PSQT[capIdx]
			dp[0] = sp[0] + int32(pa[0]) - int32(ps[0]) - int32(pc[0])
			dp[1] = sp[1] + int32(pa[1]) - int32(ps[1]) - int32(pc[1])
			dp[2] = sp[2] + int32(pa[2]) - int32(ps[2]) - int32(pc[2])
			dp[3] = sp[3] + int32(pa[3]) - int32(ps[3]) - int32(pc[3])
			dp[4] = sp[4] + int32(pa[4]) - int32(ps[4]) - int32(pc[4])
			dp[5] = sp[5] + int32(pa[5]) - int32(ps[5]) - int32(pc[5])
			dp[6] = sp[6] + int32(pa[6]) - int32(ps[6]) - int32(pc[6])
			dp[7] = sp[7] + int32(pa[7]) - int32(ps[7]) - int32(pc[7])
		} else {
			pa := &GlobalNNUE.PSQT[addIdx]
			ps := &GlobalNNUE.PSQT[subIdx]
			pc := &GlobalNNUE.PSQT[capIdx]
			for ob := 0; ob < outB; ob++ {
				dst.PSQT[persp][ob] = src.PSQT[persp][ob] + int32(pa[ob]) - int32(ps[ob]) - int32(pc[ob])
			}
		}
		if nnueUseAVX2 {
			if hidden == 1024 {
				nnueAccAddSub21024AVX2(
					&dst.Val[persp][0],
					&src.Val[persp][0],
					&GlobalNNUE.W1[addIdx][0],
					&GlobalNNUE.W1[subIdx][0],
					&GlobalNNUE.W1[capIdx][0],
				)
			} else if hidden == 768 {
				nnueAccAddSub2768AVX2(
					&dst.Val[persp][0],
					&src.Val[persp][0],
					&GlobalNNUE.W1[addIdx][0],
					&GlobalNNUE.W1[subIdx][0],
					&GlobalNNUE.W1[capIdx][0],
				)
			} else if hidden == 512 {
				nnueAccAddSub2512AVX2(
					&dst.Val[persp][0],
					&src.Val[persp][0],
					&GlobalNNUE.W1[addIdx][0],
					&GlobalNNUE.W1[subIdx][0],
					&GlobalNNUE.W1[capIdx][0],
				)
			} else {
				nnueAccAddSub2AVX2(
					&dst.Val[persp][0],
					&src.Val[persp][0],
					&GlobalNNUE.W1[addIdx][0],
					&GlobalNNUE.W1[subIdx][0],
					&GlobalNNUE.W1[capIdx][0],
				)
			}
		} else {
			wAdd := &GlobalNNUE.W1[addIdx]
			wSub1 := &GlobalNNUE.W1[subIdx]
			wSub2 := &GlobalNNUE.W1[capIdx]
			for i := 0; i < hidden; i++ {
				dst.Val[persp][i] = src.Val[persp][i] + wAdd[i] - wSub1[i] - wSub2[i]
			}
		}
	}
}

// UpdateAccumulatorDelta updates both perspectives without requiring Position access.
func UpdateAccumulatorDelta(dst, src *Accumulator, movedPiece uint8, from, to int, captured uint8) {
	UpdateAccumulatorDeltaPersp(dst, src, 0, movedPiece, from, to, captured)
	UpdateAccumulatorDeltaPersp(dst, src, 1, movedPiece, from, to, captured)
}

// UpdateAccumulatorMove incrementally updates dst from src after (piece: from->to, optional captured at to).
func UpdateAccumulatorMove(posAfter *Position, dst, src *Accumulator, movedPiece uint8, from, to int, captured uint8) {
	moverColor := PieceColor(movedPiece)
	isKing := PieceTypeOf(movedPiece) == PtKing

	for persp := 0; persp < 2; persp++ {
		if isKing && moverColor == persp {
			ko := KingOrientTable[persp][to]
			if ko.Bucket != src.Bucket[persp] || ko.Mirror != src.Mirror[persp] {
				RefreshPerspective(posAfter, dst, persp)
				continue
			}
		}
		UpdateAccumulatorDeltaPersp(dst, src, persp, movedPiece, from, to, captured)
	}
}

func evaluateYJN3Scalar(acc *Accumulator, stm int, outBucket int) int {
	nstm := stm ^ 1
	var ftU8 [NNUEMaxHidden]uint8
	for i := 0; i < 256; i++ {
		a := int32(acc.Val[stm][i])
		if a < 0 {
			a = 0
		} else if a > NNUEYJN3QA {
			a = NNUEYJN3QA
		}
		b := int32(acc.Val[stm][i+256])
		if b < 0 {
			b = 0
		} else if b > NNUEYJN3QA {
			b = NNUEYJN3QA
		}
		ftU8[i] = uint8((a * b) >> 7)

		an := int32(acc.Val[nstm][i])
		if an < 0 {
			an = 0
		} else if an > NNUEYJN3QA {
			an = NNUEYJN3QA
		}
		bn := int32(acc.Val[nstm][i+256])
		if bn < 0 {
			bn = 0
		} else if bn > NNUEYJN3QA {
			bn = NNUEYJN3QA
		}
		ftU8[256+i] = uint8((an * bn) >> 7)
	}

	var h1U8 [NNUEYJN3L2Out]uint8
	l1W := &GlobalNNUE.L1W[outBucket]
	l1B := &GlobalNNUE.L1B[outBucket]
	for j := 0; j < NNUEYJN3L1Out; j++ {
		sum := l1B[j]
		wj := &l1W[j]
		for k := 0; k < NNUEYJN3Hidden; k++ {
			sum += int32(ftU8[k]) * int32(wj[k])
		}
		v := sum >> 6
		if v < 0 {
			v = 0
		} else if v > NNUEYJN3QA {
			v = NNUEYJN3QA
		}
		h1U8[j] = uint8(v)
		h1U8[j+NNUEYJN3L1Out] = uint8((v * v) >> 7)
	}

	var h2U8 [NNUEYJN3L2Out]uint8
	l2W := &GlobalNNUE.L2W[outBucket]
	l2B := &GlobalNNUE.L2B[outBucket]
	for j := 0; j < NNUEYJN3L2Out; j++ {
		sum := l2B[j]
		wj := &l2W[j]
		for k := 0; k < NNUEYJN3L2Out; k++ {
			sum += int32(h1U8[k]) * int32(wj[k])
		}
		v := sum >> 6
		if v < 0 {
			v = 0
		} else if v > NNUEYJN3QA {
			v = NNUEYJN3QA
		}
		h2U8[j] = uint8(v)
	}

	sum := GlobalNNUE.L3B[outBucket]
	l3W := &GlobalNNUE.L3W[outBucket]
	for k := 0; k < NNUEYJN3L2Out; k++ {
		sum += int32(h2U8[k]) * int32(l3W[k])
	}
	nnueCP := int((int64(sum) * int64(NNUEScale)) / NNUEYJN3Denom)
	psqtCP := int((acc.PSQT[stm][outBucket] - acc.PSQT[nstm][outBucket]) / 2)
	return psqtCP + nnueCP
}

func evaluateYJN3AVX2(acc *Accumulator, stm int, outBucket int) int {
	nstm := stm ^ 1
	var ftU8 [NNUEMaxHidden]uint8
	nnuePairwise512AVX2(&acc.Val[stm][0], &acc.Val[nstm][0], &ftU8[0], &GlobalNNUE.QA3Vec[0])

	var l1Out [NNUEYJN3L1Out]int32
	nnueYJN3L1AVX2(&ftU8[0], &GlobalNNUE.L1W[outBucket][0][0], &GlobalNNUE.L1B[outBucket][0], &l1Out[0], &GlobalNNUE.Ones16Vec[0])

	var h1U8 [NNUEYJN3L2Out]uint8
	for j := 0; j < NNUEYJN3L1Out; j++ {
		v := l1Out[j] >> 6
		if v < 0 {
			v = 0
		} else if v > NNUEYJN3QA {
			v = NNUEYJN3QA
		}
		h1U8[j] = uint8(v)
		h1U8[j+NNUEYJN3L1Out] = uint8((v * v) >> 7)
	}

	var l2Out [NNUEYJN3L2Out]int32
	nnueYJN3L2AVX2(&h1U8[0], &GlobalNNUE.L2W[outBucket][0][0], &GlobalNNUE.L2B[outBucket][0], &l2Out[0], &GlobalNNUE.Ones16Vec[0])

	var h2U8 [NNUEYJN3L2Out]uint8
	for j := 0; j < NNUEYJN3L2Out; j++ {
		v := l2Out[j] >> 6
		if v < 0 {
			v = 0
		} else if v > NNUEYJN3QA {
			v = NNUEYJN3QA
		}
		h2U8[j] = uint8(v)
	}

	sum := nnueDot32U8I8AVX2(&h2U8[0], &GlobalNNUE.L3W[outBucket][0], &GlobalNNUE.Ones16Vec[0]) + GlobalNNUE.L3B[outBucket]
	nnueCP := int((int64(sum) * int64(NNUEScale)) / NNUEYJN3Denom)
	psqtCP := int((acc.PSQT[stm][outBucket] - acc.PSQT[nstm][outBucket]) / 2)
	return psqtCP + nnueCP
}

func EvaluateNNUEScalarBucket(acc *Accumulator, stm int, outBucket int) int {
	if GlobalNNUE.Format == 3 {
		return evaluateYJN3Scalar(acc, stm, outBucket)
	}
	nstm := stm ^ 1
	hidden := GlobalNNUE.Hidden
	wSTM := &GlobalNNUE.W2STM[outBucket]
	wNSTM := &GlobalNNUE.W2NSTM[outBucket]
	var sum32 int32
	for i := 0; i < hidden; i++ {
		v := int32(acc.Val[stm][i])
		if v < 0 {
			v = 0
		} else if v > NNUEQA {
			v = NNUEQA
		}
		sum32 += (v * v) * int32(wSTM[i])

		vn := int32(acc.Val[nstm][i])
		if vn < 0 {
			vn = 0
		} else if vn > NNUEQA {
			vn = NNUEQA
		}
		sum32 += (vn * vn) * int32(wNSTM[i])
	}
	num := (int64(sum32) + int64(GlobalNNUE.B2[outBucket])*int64(NNUEQA)) * int64(NNUEScale)
	nnueCP := int(num / NNUEDenom)
	psqtCP := int((acc.PSQT[stm][outBucket] - acc.PSQT[nstm][outBucket]) / 2)
	return psqtCP + nnueCP
}

func EvaluateNNUEScalar(acc *Accumulator, stm int) int {
	return EvaluateNNUEScalarBucket(acc, stm, 0)
}

func EvaluateNNUEBucket(acc *Accumulator, stm int, outBucket int) int {
	nstm := stm ^ 1
	psqtCP := int((acc.PSQT[stm][outBucket] - acc.PSQT[nstm][outBucket]) / 2)
	if !GlobalNNUE.Loaded {
		return psqtCP
	}
	if GlobalNNUE.Format == 3 {
		if nnueUseAVX2 {
			return evaluateYJN3AVX2(acc, stm, outBucket)
		}
		return evaluateYJN3Scalar(acc, stm, outBucket)
	}
	var sum32 int32
	if nnueUseAVX2 {
		if GlobalNNUE.Hidden == 1024 {
			sum32 = nnueForward1024AVX2(
				&acc.Val[stm][0],
				&acc.Val[nstm][0],
				&GlobalNNUE.W2STM[outBucket][0],
				&GlobalNNUE.W2NSTM[outBucket][0],
				&GlobalNNUE.QAVec[0],
			)
		} else if GlobalNNUE.Hidden == 768 {
			sum32 = nnueForward768AVX2(
				&acc.Val[stm][0],
				&acc.Val[nstm][0],
				&GlobalNNUE.W2STM[outBucket][0],
				&GlobalNNUE.W2NSTM[outBucket][0],
				&GlobalNNUE.QAVec[0],
			)
		} else if GlobalNNUE.Hidden == 512 {
			sum32 = nnueForward512AVX2(
				&acc.Val[stm][0],
				&acc.Val[nstm][0],
				&GlobalNNUE.W2STM[outBucket][0],
				&GlobalNNUE.W2NSTM[outBucket][0],
				&GlobalNNUE.QAVec[0],
			)
		} else {
			sum32 = nnueForwardAVX2(
				&acc.Val[stm][0],
				&acc.Val[nstm][0],
				&GlobalNNUE.W2STM[outBucket][0],
				&GlobalNNUE.W2NSTM[outBucket][0],
				&GlobalNNUE.QAVec[0],
			)
		}
	} else {
		return EvaluateNNUEScalarBucket(acc, stm, outBucket)
	}
	num := (int64(sum32) + int64(GlobalNNUE.B2[outBucket])*int64(NNUEQA)) * int64(NNUEScale)
	nnueCP := int(num / NNUEDenom)
	return psqtCP + nnueCP
}

func EvaluateNNUE(acc *Accumulator, stm int) int {
	return EvaluateNNUEBucket(acc, stm, 0)
}

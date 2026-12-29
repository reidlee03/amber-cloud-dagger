package main

import (
	"bytes"
	"math/rand"
	"strings"
	"testing"
)

func TestPerftStartPosition(t *testing.T) {
	var pos Position
	if err := pos.ParseFEN(StartFEN); err != nil {
		t.Fatalf("ParseFEN failed: %v", err)
	}
	cases := []struct {
		depth int
		want  uint64
	}{
		{1, 44},
		{2, 1920},
		{3, 79666},
		{4, 3290240},
	}
	for _, tc := range cases {
		got := pos.Perft(tc.depth)
		if got != tc.want {
			t.Fatalf("Perft(%d) = %d, want %d", tc.depth, got, tc.want)
		}
	}
}

func TestXiangqiRulesEdgeCases(t *testing.T) {
	// 1. Flying general restriction: rook on e1 cannot leave file e
	var pos Position
	if err := pos.ParseFEN("4k4/9/9/9/9/9/9/9/4R4/4K4 w - - 0 1"); err != nil {
		t.Fatal(err)
	}
	moves := pos.GenLegalMoves()
	for _, m := range moves {
		if m.String() == "e1d1" || m.String() == "e1f1" {
			t.Fatalf("illegal flying-general move generated: %s", m.String())
		}
	}

	// 2. Checkmate: 0 legal moves & in check
	if err := pos.ParseFEN("R3k4/R8/9/9/9/9/9/9/9/3K5 b - - 0 1"); err != nil {
		t.Fatal(err)
	}
	if len(pos.GenLegalMoves()) != 0 || !pos.InCheck(ColorBlack) {
		t.Fatalf("expected checkmate")
	}

	// 3. Stalemate (困毙): 0 legal moves & NOT in check -> still loss in Xiangqi!
	if err := pos.ParseFEN("4k4/3P1P3/9/9/9/9/9/9/9/3K5 b - - 0 1"); err != nil {
		t.Fatal(err)
	}
	if len(pos.GenLegalMoves()) != 0 || pos.InCheck(ColorBlack) {
		t.Fatalf("expected stalemate")
	}
}

func TestAVX2ParityAndIncrementalAccumulator(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	// Populate synthetic random quantized NNUE weights to stress-test full int16/int32 range
	savedNNUE := GlobalNNUE
	defer func() { GlobalNNUE = savedNNUE }()

	for _, cfg := range []struct {
		name       string
		format     int
		hidden     int
		outBuckets int
	}{
		{"YJN1_256x1", 1, NNUEHidden, 1},
		{"YJN2_512x8", 2, 512, NNUEMaxOutBuckets},
		{"YJN3_512x8_MLP", 3, NNUEYJN3Hidden, NNUEMaxOutBuckets},
		{"YJN2_1024x8", 2, 1024, NNUEMaxOutBuckets},
	} {
		t.Run(cfg.name, func(t *testing.T) {
			if cfg.hidden > NNUEMaxHidden {
				t.Skipf("hidden=%d exceeds compile-time NNUEMaxHidden=%d", cfg.hidden, NNUEMaxHidden)
			}
			GlobalNNUE.Format = cfg.format
			GlobalNNUE.Hidden = cfg.hidden
			GlobalNNUE.OutBuckets = cfg.outBuckets
			for f := 0; f < NNUEFeatures; f++ {
				for h := 0; h < cfg.hidden; h++ {
					GlobalNNUE.W1[f][h] = int16(rng.Intn(81) - 40)
				}
				for ob := 0; ob < cfg.outBuckets; ob++ {
					GlobalNNUE.PSQT[f][ob] = int16(rng.Intn(801) - 400)
				}
			}
			for h := 0; h < cfg.hidden; h++ {
				GlobalNNUE.B1[h] = int16(rng.Intn(121) - 20)
				for ob := 0; ob < cfg.outBuckets; ob++ {
					GlobalNNUE.W2STM[ob][h] = int16(rng.Intn(255) - 127)
					GlobalNNUE.W2NSTM[ob][h] = int16(rng.Intn(255) - 127)
				}
			}
			for ob := 0; ob < cfg.outBuckets; ob++ {
				GlobalNNUE.B2[ob] = int32(rng.Intn(4001) - 2000)
				for j := 0; j < NNUEYJN3L1Out; j++ {
					for k := 0; k < NNUEYJN3Hidden; k++ {
						GlobalNNUE.L1W[ob][j][k] = int8(rng.Intn(255) - 127)
					}
					GlobalNNUE.L1B[ob][j] = int32(rng.Intn(16001) - 8000)
				}
				for j := 0; j < NNUEYJN3L2Out; j++ {
					for k := 0; k < NNUEYJN3L2Out; k++ {
						GlobalNNUE.L2W[ob][j][k] = int8(rng.Intn(255) - 127)
					}
					GlobalNNUE.L2B[ob][j] = int32(rng.Intn(16001) - 8000)
					GlobalNNUE.L3W[ob][j] = int8(rng.Intn(255) - 127)
				}
				GlobalNNUE.L3B[ob] = int32(rng.Intn(16001) - 8000)
			}
			GlobalNNUE.Loaded = true

			var pos Position
			if err := pos.ParseFEN(StartFEN); err != nil {
				t.Fatal(err)
			}

			var accInc, accRef Accumulator
			RefreshAccumulator(&pos, &accInc)

			for step := 0; step < 80; step++ {
				RefreshAccumulator(&pos, &accRef)
				if accInc.Val != accRef.Val || accInc.PSQT != accRef.PSQT {
					t.Fatalf("step %d: incremental accumulator diverged from full refresh", step)
				}
				ob := pos.OutputBucket()
				avxEval := EvaluateNNUEBucket(&accInc, pos.Side, ob)
				scalarEval := EvaluateNNUEScalarBucket(&accInc, pos.Side, ob)
				if avxEval != scalarEval {
					t.Fatalf("step %d (ob=%d): AVX2 eval %d != scalar eval %d", step, ob, avxEval, scalarEval)
				}

				legal := pos.GenLegalMoves()
				if len(legal) == 0 {
					break
				}
				m := legal[rng.Intn(len(legal))]
				moved := pos.Board[m.From()]
				capP := pos.Board[m.To()]
				if !pos.MakeMove(m) {
					t.Fatalf("legal move rejected: %s", m.String())
				}
				var nextAcc Accumulator
				UpdateAccumulatorMove(&pos, &nextAcc, &accInc, moved, m.From(), m.To(), capP)
				accInc = nextAcc
			}
		})
	}
}

func TestSearchTacticsAndMultiCoreLazySMP(t *testing.T) {
	// b7b9 is the only checking mate. a8f8 and b7f7 also win by stalemate.
	var pos Position
	if err := pos.ParseFEN("4k4/R8/1R7/9/9/9/9/9/9/3K5 w - - 0 1"); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	se := NewSearchEngine(&out)
	se.SetThreads(4)
	res := se.Search(&pos, SearchLimits{Depth: 5, MultiPV: 2})
	if res.BestMove.String() != "b7b9" {
		t.Fatalf("expected unique mate-in-1 move b7b9, got %s (score=%d)\nlog:\n%s", res.BestMove.String(), res.Score, out.String())
	}
	if res.Score < ScoreMateMax {
		t.Fatalf("expected mate score, got %d", res.Score)
	}
	if len(res.Lines) < 2 {
		t.Fatalf("expected MultiPV=2 lines, got %d", len(res.Lines))
	}
}

func TestUCIProtocolRoundtrip(t *testing.T) {
	input := strings.Join([]string{
		"uci",
		"setoption name Threads value 4",
		"setoption name Hash value 32",
		"setoption name MultiPV value 3",
		"isready",
		"ucinewgame",
		"position startpos moves h2e2",
		"go movetime 150",
		"quit",
	}, "\n") + "\n"

	var out bytes.Buffer
	srv := NewUCIServer(strings.NewReader(input), &out)
	srv.Run()
	text := out.String()
	if !strings.Contains(text, "uciok") {
		t.Fatalf("missing uciok:\n%s", text)
	}
	if !strings.Contains(text, "readyok") {
		t.Fatalf("missing readyok:\n%s", text)
	}
	if !strings.Contains(text, "multipv 3") {
		t.Fatalf("missing multipv 3:\n%s", text)
	}
	if !strings.Contains(text, "bestmove ") {
		t.Fatalf("missing bestmove:\n%s", text)
	}
}

func TestTrainedNNUEBitExactParity(t *testing.T) {
	LoadEmbeddedOrDefaultNNUE(defaultNetwork)
	if !GlobalNNUE.Loaded {
		t.Fatalf("expected trained NNUE to load, got source=%s", GlobalNNUE.Source)
	}
	if GlobalNNUE.Hidden != networkWidth || GlobalNNUE.OutBuckets != 8 {
		t.Fatalf("expected YJN2 %dx8 network, got hidden=%d outBuckets=%d (source=%s)", networkWidth, GlobalNNUE.Hidden, GlobalNNUE.OutBuckets, GlobalNNUE.Source)
	}
	refs := []struct {
		name string
		fen  string
		want int
	}{
		{"start_red", "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1", 100},
		{"start_black", "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR b - - 0 1", 100},
		// 6.0.0 Stage2b default network anchors (5.5.0 R7 values were 129, 129, -90, -674, 1399).
		{"red_central_cannon", "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR b - - 1 1", -107},
		{"red_missing_rook", "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/1NBAKABNR w - - 0 1", -892},
		{"black_missing_rook", "1nbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1", 1508},
	}
	proScores := [...]int{139, 139, -131, -795, 1076}
	for i, tc := range refs {
		if networkWidth == 1024 {
			tc.want = proScores[i]
		}
		var pos Position
		if err := pos.ParseFEN(tc.fen); err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		var acc Accumulator
		RefreshAccumulator(&pos, &acc)
		ob := pos.OutputBucket()
		gotAVX := EvaluateNNUEBucket(&acc, pos.Side, ob)
		gotScalar := EvaluateNNUEScalarBucket(&acc, pos.Side, ob)
		if gotAVX != tc.want || gotScalar != tc.want {
			t.Fatalf("%s (ob=%d): AVX=%d Scalar=%d, want %d", tc.name, ob, gotAVX, gotScalar, tc.want)
		}
	}
}

func TestFinnyBitExactParity(t *testing.T) {
	if err := LoadNNUEFile("../engine/yijing-tianshu.nnue"); err != nil {
		LoadEmbeddedOrDefaultNNUE(defaultNetwork)
	}
	fens := []string{
		StartFEN,
		"rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR b - - 1 1",
		"3ak4/4a4/4b4/p3p3p/2p6/2P1P4/P7P/2N1C1N2/4A4/3K1AB2 w - - 0 25",
		"3ak4/4a4/4b4/p3p3p/2p6/2P1P4/P7P/2N1C1N2/4K4/5AB2 b - - 1 25",
		"4k4/4a4/4b4/p3p3p/2p6/2P1P4/P7P/2N1C1N2/4K4/5AB2 w - - 2 26",
		"5k3/4a4/4b4/p3p3p/2p6/2P1P4/P7P/2N1C1N2/5K3/5AB2 b - - 3 26",
		"4k4/4a4/4b4/p3p3p/2p6/2P1P4/P7P/2N1C1N2/3K5/5AB2 w - - 4 27",
		"3ak1b2/4a4/4b4/4R4/p7p/6P2/P7P/4B4/4A4/3K1AB2 b - - 0 28",
	}
	var ft FinnyTable
	for i, fen := range fens {
		var pos Position
		if err := pos.ParseFEN(fen); err != nil {
			t.Fatalf("fen[%d]: %v", i, err)
		}
		var accRef, accFin Accumulator
		RefreshAccumulator(&pos, &accRef)
		RefreshAccumulatorFinny(&pos, &accFin, &ft)
		for p := 0; p < 2; p++ {
			if accRef.Bucket[p] != accFin.Bucket[p] || accRef.Mirror[p] != accFin.Mirror[p] {
				t.Fatalf("fen[%d] persp %d orientation mismatch", i, p)
			}
			for h := 0; h < GlobalNNUE.Hidden; h++ {
				if accRef.Val[p][h] != accFin.Val[p][h] {
					t.Fatalf("fen[%d] persp %d val[%d]: fin=%d ref=%d", i, p, h, accFin.Val[p][h], accRef.Val[p][h])
				}
			}
			for ob := 0; ob < GlobalNNUE.OutBuckets; ob++ {
				if accRef.PSQT[p][ob] != accFin.PSQT[p][ob] {
					t.Fatalf("fen[%d] persp %d psqt[%d]: fin=%d ref=%d", i, p, ob, accFin.PSQT[p][ob], accRef.PSQT[p][ob])
				}
			}
		}
		ob := pos.OutputBucket()
		evAVX := EvaluateNNUEBucket(&accFin, pos.Side, ob)
		evScalar := EvaluateNNUEScalarBucket(&accRef, pos.Side, ob)
		if evAVX != evScalar {
			t.Fatalf("fen[%d] eval mismatch: avx=%d scalar=%d", i, evAVX, evScalar)
		}
	}
}

func TestMajorBBIncrementalParity(t *testing.T) {
	rng := rand.New(rand.NewSource(20261229))
	var pos Position
	if err := pos.ParseFEN(StartFEN); err != nil {
		t.Fatal(err)
	}
	checkMajor := func(step int) {
		var want [2][2]uint64
		var wantPiece [16][2]uint64
		for sq := 0; sq < 90; sq++ {
			p := pos.Board[sq]
			if p == EmptyPiece {
				continue
			}
			wantPiece[p][sq>>6] |= uint64(1) << (sq & 63)
			pt := PieceTypeOf(p)
			if pt == PtChariot || pt == PtHorse || pt == PtCannon {
				c := PieceColor(p)
				want[c][sq>>6] |= uint64(1) << (sq & 63)
			}
		}
		if pos.MajorBB != want {
			t.Fatalf("step %d: MajorBB mismatch got=%v want=%v", step, pos.MajorBB, want)
		}
		if pos.PieceBB != wantPiece {
			t.Fatalf("step %d: PieceBB mismatch got=%v want=%v", step, pos.PieceBB, wantPiece)
		}
	}
	checkMajor(0)
	var history []Move
	var pbuf [MaxMoves]Move
	for step := 1; step <= 80; step++ {
		np := pos.GenPseudoMoves(&pbuf, false)
		for i := 0; i < np; i++ {
			pm := pbuf[i]
			if !pos.MakeMove(pm) {
				checkMajor(step)
			} else {
				pos.UnmakeMove(pm)
				checkMajor(step)
				break
			}
		}
		legal := pos.GenLegalMoves()
		if len(legal) == 0 {
			break
		}
		m := legal[rng.Intn(len(legal))]
		if !pos.MakeMove(m) {
			t.Fatalf("step %d: legal move rejected %s", step, m.String())
		}
		history = append(history, m)
		checkMajor(step)
	}
	for i := len(history) - 1; i >= 0; i-- {
		pos.UnmakeMove(history[i])
		checkMajor(100 + i)
	}
}

func TestThr64STMAndAVX2Parity(t *testing.T) {
	saved := GlobalThr64
	defer func() { GlobalThr64 = saved }()
	initDummyT64Bench()
	GlobalThr64.BenchSink = false

	fens := []string{
		StartFEN,
		"r1bakab1r/9/1cn2n1c1/p1p1p1p1p/9/2P6/P3P1P1P/1CN1C1N2/9/R1BAKAB1R w - - 0 5",
		"2baka2R/5R3/2n1b4/p3p4/6p2/2prP4/P8/3C1A1C1/3K4c/2B3r2 b - - 7 32",
		"3ak1b2/4a4/4b4/4R4/p7p/6P2/P7P/4B4/4A4/3K1AB2 b - - 0 28",
		"2bR5/6R2/4ka2P/p8/2p6/4P3C/P1P6/2c1K4/1r7/c2A1AB2 w - - 9 43",
	}
	checkPos := func(label string, pos *Position) {
		var mirror [2]uint8
		mirror[0] = KingOrientTable[0][pos.KingSq[0]].Mirror
		mirror[1] = KingOrientTable[1][pos.KingSq[1]].Mirror

		var fullIdx [2][MaxThrActive]uint16
		var fullCnt [2]int
		ExtractThreats(pos, mirror, &fullIdx, &fullCnt)

		var stmIdx [MaxThrActive]uint16
		stmCnt := ExtractThreatsSTM(pos, mirror[pos.Side], &stmIdx)
		if stmCnt != fullCnt[pos.Side] {
			t.Fatalf("%s: stmCnt=%d fullCnt=%d", label, stmCnt, fullCnt[pos.Side])
		}
		mFull := map[uint16]int{}
		mSTM := map[uint16]int{}
		for j := 0; j < stmCnt; j++ {
			mFull[fullIdx[pos.Side][j]]++
			mSTM[stmIdx[j]]++
		}
		if len(mFull) != len(mSTM) {
			t.Fatalf("%s: key count mismatch", label)
		}
		for k, v := range mFull {
			if mSTM[k] != v {
				t.Fatalf("%s: idx %d count stm=%d full=%d", label, k, mSTM[k], v)
			}
		}

		ob := pos.OutputBucket()
		gotAVX := EvaluateThr64(pos, mirror[pos.Side], ob)
		gotScalar := EvaluateThr64Scalar(pos, mirror[pos.Side], ob)
		if gotAVX != gotScalar {
			t.Fatalf("%s: Thr64 AVX2=%d Scalar=%d", label, gotAVX, gotScalar)
		}
	}

	for _, fen := range fens {
		var pos Position
		if err := pos.ParseFEN(fen); err != nil {
			t.Fatal(err)
		}
		checkPos(fen, &pos)
	}
	rng := rand.New(rand.NewSource(20261230))
	checked := 0
	for g := 0; g < 6 && checked < 220; g++ {
		var pos Position
		if err := pos.ParseFEN(fens[g%len(fens)]); err != nil {
			t.Fatal(err)
		}
		for step := 0; step < 50 && checked < 220; step++ {
			checkPos("walk", &pos)
			checked++
			legal := pos.GenLegalMoves()
			if len(legal) == 0 {
				break
			}
			if !pos.MakeMove(legal[rng.Intn(len(legal))]) {
				t.Fatalf("walk: legal move rejected")
			}
		}
	}
	if checked < 200 {
		t.Fatalf("expected >=200 checked positions, got %d", checked)
	}

	// Verify default YJT1 loader works cleanly on non-pro builds
	GlobalThr64 = Thr64Net{}
	LoadEmbeddedOrDefaultYJT1(defaultThrNetwork)
	if defaultThrNetwork != "" && !GlobalThr64.Enabled {
		t.Fatalf("expected default YJT1 %s to load", defaultThrNetwork)
	}
}

package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

var BenchFENs = []string{
	StartFEN,
	"r1bakab1r/9/1cn2n1c1/p1p1p1p1p/9/2P6/P3P1P1P/1CN1C1N2/9/R1BAKAB1R w - - 0 5",
	"2bakab2/9/2n1c1n2/p1p1p1p1p/9/2P3P2/P3P3P/1CN1C1N2/4A4/R1B1K1B1R b - - 0 9",
	"1rbakab1r/9/1cn4c1/p1p1p3p/6p2/2P3P2/P1N1P2RP/1C2C4/4A4/R1B1KAB2 w - - 0 12",
	"2bak4/4a4/4b4/p3p3p/2pn2p2/2P1P4/P7P/2N1C1N2/4A4/1RBAK2R1 w - - 0 18",
	"3ak1b2/4a4/4b4/4R4/p7p/6P2/P7P/4B4/4A4/3K1AB2 b - - 0 28",
	"2b1kab2/4a4/4c4/p3p3p/9/2P3P2/P3P3P/2N1C4/4A4/1RB1K1BR1 w - - 0 22",
	"4kab2/4a4/4b4/3R5/9/9/9/4B4/4A4/4K4 w - - 0 35",
}

type UCIServer struct {
	engine     *SearchEngine
	pos        Position
	in         io.Reader
	out        io.Writer
	evalFile   string
	searchDone chan struct{}
	mu         sync.Mutex
}

func NewUCIServer(in io.Reader, out io.Writer) *UCIServer {
	s := &UCIServer{
		engine:   NewSearchEngine(out),
		in:       in,
		out:      out,
		evalFile: defaultNetwork,
	}
	_ = s.pos.ParseFEN(StartFEN)
	return s
}

func (s *UCIServer) println(line string) {
	s.engine.emitLine(line)
}

func (s *UCIServer) waitSearch() {
	s.mu.Lock()
	ch := s.searchDone
	s.mu.Unlock()
	if ch != nil {
		<-ch
	}
}

func (s *UCIServer) stopAndWait() {
	s.engine.Stop()
	s.waitSearch()
}

func (s *UCIServer) Run() {
	scanner := bufio.NewScanner(s.in)
	buf := make([]byte, 0, 64*1024)
	scanner.Buffer(buf, 1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		if !s.handleCommand(line) {
			break
		}
	}
	s.stopAndWait()
}

func (s *UCIServer) handleCommand(line string) bool {
	fields := strings.Fields(line)
	if len(fields) == 0 {
		return true
	}

	switch fields[0] {
	case "uci":
		maxThreads := 64
		if cpu := runtime.NumCPU(); cpu > maxThreads {
			maxThreads = cpu
		}
		s.println(fmt.Sprintf("id name %s", EngineName))
		s.println(fmt.Sprintf("id author %s", EngineAuthor))
		s.println(fmt.Sprintf("option name Threads type spin default 1 min 1 max %d", maxThreads))
		s.println("option name Hash type spin default 64 min 1 max 4096")
		s.println("option name MultiPV type spin default 1 min 1 max 10")
		s.println("option name OwnBook type check default true")
		s.println("option name EvalFile type string default " + defaultNetwork)
		s.println("option name ThrFile type string default " + defaultThrNetwork)
		s.println("option name EvalCalNum type spin default 11 min 1 max 500")
		s.println("option name EvalCalDen type spin default 10 min 1 max 500")
		s.println(fmt.Sprintf("option name EvalCalTempo type spin default %d min -500 max 500", defaultEvalCalTempo))
		thrSrc := "none"
		if GlobalThr64.Enabled {
			thrSrc = GlobalThr64.Source
		}
		s.println(fmt.Sprintf("info string %s AVX2=%v NNUE=%s YJT1=%s CPUs=%d", EngineName, nnueUseAVX2, GlobalNNUE.Source, thrSrc, runtime.NumCPU()))
		s.println("uciok")

	case "isready":
		s.println("readyok")

	case "ucinewgame":
		s.stopAndWait()
		s.engine.ClearState()
		_ = s.pos.ParseFEN(StartFEN)

	case "setoption":
		s.stopAndWait()
		s.handleSetOption(fields[1:])

	case "position":
		s.stopAndWait()
		s.handlePosition(fields[1:])

	case "go":
		s.stopAndWait()
		s.handleGo(fields[1:])

	case "stop":
		s.engine.Stop()

	case "bench":
		s.stopAndWait()
		depth := 9
		threads := s.engine.Threads
		if len(fields) >= 2 {
			if d, err := strconv.Atoi(fields[1]); err == nil && d >= 1 && d <= 30 {
				depth = d
			}
		}
		if len(fields) >= 3 {
			if t, err := strconv.Atoi(fields[2]); err == nil && t >= 1 && t <= 64 {
				threads = t
			}
		}
		RunBenchmark(s.out, depth, threads, 128)

	case "thrdump":
		s.stopAndWait()
		var mirror [2]uint8
		mirror[0] = KingOrientTable[0][s.pos.KingSq[0]].Mirror
		mirror[1] = KingOrientTable[1][s.pos.KingSq[1]].Mirror
		var thrIdx [2][MaxThrActive]uint16
		var thrCnt [2]int
		ExtractThreats(&s.pos, mirror, &thrIdx, &thrCnt)
		s.println(fmt.Sprintf("info string thr0 %s | thr1 %s | m=%d,%d",
			formatThrList(&thrIdx[0], thrCnt[0]), formatThrList(&thrIdx[1], thrCnt[1]), mirror[0], mirror[1]))

	case "t64bench":
		initDummyT64Bench()
		s.println("info string t64 bench sink enabled")

	case "t64eval":
		s.stopAndWait()
		var acc Accumulator
		RefreshAccumulator(&s.pos, &acc)
		ob := s.pos.OutputBucket()
		raw := EvaluateNNUEBucket(&acc, s.pos.Side, ob)
		thr := 0
		if GlobalThr64.Enabled {
			thr = EvaluateThr64(&s.pos, acc.Mirror[s.pos.Side], ob)
		}
		s.println(fmt.Sprintf("info string t64eval raw=%d thr=%d total=%d ob=%d", raw, thr, raw+thr, ob))

	case "d", "eval":
		s.stopAndWait()
		var acc Accumulator
		RefreshAccumulator(&s.pos, &acc)
		ob := s.pos.OutputBucket()
		raw := EvaluateNNUEBucket(&acc, s.pos.Side, ob)
		if GlobalThr64.Enabled {
			thr := EvaluateThr64(&s.pos, acc.Mirror[s.pos.Side], ob)
			s.println(fmt.Sprintf("info string static eval %d cp (raw=%d thr=%d side=%d nnue=%s yjt1=%s)", raw+thr, raw, thr, s.pos.Side, GlobalNNUE.Source, GlobalThr64.Source))
		} else {
			s.println(fmt.Sprintf("info string static eval %d cp (side=%d nnue=%s)", raw, s.pos.Side, GlobalNNUE.Source))
		}

	case "perft":
		s.stopAndWait()
		d := 4
		if len(fields) >= 2 {
			if v, err := strconv.Atoi(fields[1]); err == nil && v >= 1 && v <= 7 {
				d = v
			}
		}
		t0 := time.Now()
		nodes := s.pos.Perft(d)
		ms := time.Since(t0).Milliseconds()
		if ms < 1 {
			ms = 1
		}
		s.println(fmt.Sprintf("Nodes searched: %d (%d ms, %d nps)", nodes, ms, (nodes*1000)/uint64(ms)))

	case "quit":
		s.stopAndWait()
		return false
	}
	return true
}

func (s *UCIServer) handleSetOption(tokens []string) {
	// setoption name <Name> [value <Value>]
	nameIdx := -1
	valIdx := -1
	for i, tok := range tokens {
		low := strings.ToLower(tok)
		if low == "name" && nameIdx == -1 {
			nameIdx = i + 1
		} else if low == "value" && valIdx == -1 {
			valIdx = i + 1
		}
	}
	if nameIdx < 0 || nameIdx >= len(tokens) {
		return
	}
	nameEnd := len(tokens)
	if valIdx > nameIdx {
		nameEnd = valIdx - 1
	}
	optName := strings.ToLower(strings.Join(tokens[nameIdx:nameEnd], " "))
	optVal := ""
	if valIdx >= 0 && valIdx <= len(tokens) {
		optVal = strings.Join(tokens[valIdx:], " ")
	}

	switch optName {
	case "threads":
		if n, err := strconv.Atoi(optVal); err == nil {
			s.engine.SetThreads(n)
		}
	case "hash":
		if mb, err := strconv.Atoi(optVal); err == nil {
			s.engine.SetHash(mb)
		}
	case "multipv":
		if mpv, err := strconv.Atoi(optVal); err == nil {
			if mpv < 1 {
				mpv = 1
			} else if mpv > 10 {
				mpv = 10
			}
			s.engine.MultiPV = mpv
		}
	case "clear hash":
		s.engine.TT.Clear(s.engine.Threads)
	case "ownbook":
		s.engine.disableBook = strings.EqualFold(optVal, "false") || optVal == "0"
	case "evalfile":
		if optVal != "" {
			s.evalFile = optVal
			if err := LoadNNUEFile(optVal); err == nil {
				s.engine.ClearState()
				s.println(fmt.Sprintf("info string NNUE loaded from %s", optVal))
			} else {
				s.println(fmt.Sprintf("info string NNUE unchanged: %v", err))
			}
		}
	case "thrfile":
		low := strings.ToLower(strings.TrimSpace(optVal))
		if low == "" || low == "none" || low == "off" {
			GlobalThr64.Enabled = false
			GlobalThr64.BenchSink = false
			GlobalThr64.Source = ""
			s.engine.ClearState()
			s.println("info string YJT1 disabled")
		} else if err := LoadYJT1File(optVal); err == nil {
			s.engine.ClearState()
			s.println(fmt.Sprintf("info string YJT1 loaded from %s", optVal))
		} else {
			s.println(fmt.Sprintf("info string YJT1 unchanged: %v", err))
		}
	case "evalcalnum":
		if v, err := strconv.Atoi(optVal); err == nil && v > 0 {
			evalCalScaleNum = v
			s.engine.ClearState()
		}
	case "evalcalden":
		if v, err := strconv.Atoi(optVal); err == nil && v > 0 {
			evalCalScaleDen = v
			s.engine.ClearState()
		}
	case "evalcaltempo":
		if v, err := strconv.Atoi(optVal); err == nil {
			evalCalTempo = v
			s.engine.ClearState()
		}
	}
}

func (s *UCIServer) handlePosition(tokens []string) {
	if len(tokens) == 0 {
		return
	}
	movesIdx := -1
	for i, tok := range tokens {
		if tok == "moves" {
			movesIdx = i
			break
		}
	}

	var fen string
	if tokens[0] == "startpos" {
		fen = StartFEN
	} else if tokens[0] == "fen" {
		end := len(tokens)
		if movesIdx >= 0 {
			end = movesIdx
		}
		if end > 1 {
			fen = strings.Join(tokens[1:end], " ")
		}
	}
	if fen == "" {
		return
	}
	if err := s.pos.ParseFEN(fen); err != nil {
		return
	}

	if movesIdx >= 0 {
		for _, mvStr := range tokens[movesIdx+1:] {
			m := ParseUCIMove(mvStr)
			if m == NoMove {
				break
			}
			// Compact history if game exceeds buffer safety window
			if s.pos.GamePly >= MaxGamePly-140 {
				shift := 256
				copy(s.pos.HistoryHash[:], s.pos.HistoryHash[shift:s.pos.GamePly+1])
				copy(s.pos.HistoryCheck[:], s.pos.HistoryCheck[shift:s.pos.GamePly+1])
				copy(s.pos.UndoStack[:], s.pos.UndoStack[shift:s.pos.GamePly+1])
				s.pos.GamePly -= shift
			}
			if !s.pos.MakeMove(m) {
				break
			}
		}
	}
}

func (s *UCIServer) handleGo(tokens []string) {
	var lim SearchLimits
	lim.MultiPV = s.engine.MultiPV

	for i := 0; i < len(tokens); i++ {
		switch tokens[i] {
		case "depth":
			if i+1 < len(tokens) {
				lim.Depth, _ = strconv.Atoi(tokens[i+1])
				i++
			}
		case "movetime":
			if i+1 < len(tokens) {
				lim.MoveTime, _ = strconv.Atoi(tokens[i+1])
				i++
			}
		case "nodes":
			if i+1 < len(tokens) {
				v, _ := strconv.ParseUint(tokens[i+1], 10, 64)
				lim.Nodes = v
				i++
			}
		case "wtime":
			if i+1 < len(tokens) {
				lim.WTime, _ = strconv.Atoi(tokens[i+1])
				i++
			}
		case "btime":
			if i+1 < len(tokens) {
				lim.BTime, _ = strconv.Atoi(tokens[i+1])
				i++
			}
		case "winc":
			if i+1 < len(tokens) {
				lim.WInc, _ = strconv.Atoi(tokens[i+1])
				i++
			}
		case "binc":
			if i+1 < len(tokens) {
				lim.BInc, _ = strconv.Atoi(tokens[i+1])
				i++
			}
		case "movestogo":
			if i+1 < len(tokens) {
				lim.MovesToGo, _ = strconv.Atoi(tokens[i+1])
				i++
			}
		case "infinite":
			lim.Infinite = true
		}
	}
	if lim.Depth == 0 && lim.MoveTime == 0 && lim.Nodes == 0 && lim.WTime == 0 && lim.BTime == 0 && !lim.Infinite {
		lim.Depth = 10
	}

	posCopy := s.pos
	done := make(chan struct{})
	s.mu.Lock()
	s.searchDone = done
	s.mu.Unlock()

	// Reset before returning to the command loop, so an immediate stop is never lost.
	s.engine.stopFlag.Store(false)
	go func() {
		defer close(done)
		s.engine.searchPrepared(&posCopy, lim)
	}()
}

func RunBenchmark(out io.Writer, depth int, threads int, hashMB int) (totalNodes uint64, elapsedMs int64, nps uint64) {
	se := NewSearchEngine(io.Discard)
	se.SetHash(hashMB)
	se.SetThreads(threads)

	t0 := time.Now()
	for _, fen := range BenchFENs {
		var p Position
		if err := p.ParseFEN(fen); err != nil {
			continue
		}
		res := se.Search(&p, SearchLimits{Depth: depth, MultiPV: 1})
		totalNodes += res.Nodes
	}
	elapsedMs = time.Since(t0).Milliseconds()
	if elapsedMs < 1 {
		elapsedMs = 1
	}
	nps = (totalNodes * 1000) / uint64(elapsedMs)
	if out != nil {
		fmt.Fprintf(out, "===========================\n")
		fmt.Fprintf(out, "Engine     : %s\n", EngineName)
		fmt.Fprintf(out, "Threads    : %d / %d logical CPUs\n", threads, runtime.NumCPU())
		fmt.Fprintf(out, "Total time : %d ms\n", elapsedMs)
		fmt.Fprintf(out, "Nodes      : %d\n", totalNodes)
		fmt.Fprintf(out, "NPS        : %d\n", nps)
		fmt.Fprintf(out, "===========================\n")
	}
	return totalNodes, elapsedMs, nps
}

func RunMain() {
	LoadEmbeddedOrDefaultNNUE(defaultNetwork)
	LoadEmbeddedOrDefaultYJT1(defaultThrNetwork)

	if len(os.Args) > 1 && os.Args[1] == "bench" {
		depth := 10
		threads := runtime.NumCPU()
		if len(os.Args) >= 3 {
			if d, err := strconv.Atoi(os.Args[2]); err == nil && d >= 1 && d <= 30 {
				depth = d
			}
		}
		if len(os.Args) >= 4 {
			if t, err := strconv.Atoi(os.Args[3]); err == nil && t >= 1 && t <= 64 {
				threads = t
			}
		}
		RunBenchmark(os.Stdout, depth, threads, 256)
		return
	}

	server := NewUCIServer(os.Stdin, os.Stdout)
	server.Run()
}

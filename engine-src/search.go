package main

import (
	"fmt"
	"io"
	"math"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

var lmrTable [MaxPly][MaxMoves]int // Fixed-point 1024-scale reduction table

func init() {
	for d := 1; d < MaxPly; d++ {
		for m := 1; m < MaxMoves; m++ {
			r := 0.95 + math.Log(float64(d))*math.Log(float64(m))/1.70
			lmrTable[d][m] = int(r * 1024.0)
		}
	}
}

type SearchLimits struct {
	Depth     int
	MoveTime  int // ms, 0 if unset
	Nodes     uint64
	Infinite  bool
	MultiPV   int
	WTime     int
	BTime     int
	WInc      int
	BInc      int
	MovesToGo int
}

type RootLine struct {
	Move     Move
	Score    int
	Depth    int
	SelDepth int
	PV       []Move
}

type SearchResult struct {
	BestMove Move
	Ponder   Move
	Score    int
	Depth    int
	SelDepth int
	Nodes    uint64
	TimeMs   int64
	NPS      uint64
	Lines    []RootLine
}

type dirtyAccMove struct {
	movedPiece uint8
	capPiece   uint8
	from       uint8
	to         uint8
	isNull     bool
	kingMask   uint8 // bit 0: Red king bucket/mirror changed; bit 1: Black king bucket/mirror changed
}

type Worker struct {
	id         int
	engine     *SearchEngine
	pos        Position
	repPos     Position
	acc        [MaxPly + 4]Accumulator
	finny      FinnyTable
	accDirty   [MaxPly + 4]bool
	accMove    [MaxPly + 4]dirtyAccMove
	moveBuf    [MaxPly + 4][MaxMoves]Move
	scoreBuf   [MaxPly + 4][MaxMoves]int32
	pvTable    [MaxPly + 4][MaxPly + 4]Move
	pvLen      [MaxPly + 4]int
	evalStack  [MaxPly + 4]int
	moveStack  [MaxPly + 4]Move
	doubleExt  [MaxPly + 4]int
	cutoffCnt  [MaxPly + 4]int
	killers    [MaxPly + 4][2]Move
	counters   [90][90]Move
	history    [2][90][90]int32
	order      moveHistory
	verifyPly  int
	_          [64]byte
	localNodes uint64
	pubNodes   atomic.Uint64
	_          [64]byte
	selDepth   int
	y5Sink     int
	aborted    bool

	rootMoves    []Move
	excludedRoot [MaxMoves]Move
	excludedCnt  int

	// Partial root iteration progress (preserves improved move if aborted mid-iteration)
	partialValid bool
	partialMove  Move
	partialScore int
	partialPV    []Move

	// Best completed iteration result (for Lazy SMP best-thread voting)
	completedDepth int
	completedScore int
	completedLine  RootLine
}

type SearchEngine struct {
	TT      *TranspositionTable
	Threads int
	MultiPV int
	Out     io.Writer
	outMu   sync.Mutex

	workers     []*Worker
	_           [64]byte
	stopFlag    atomic.Bool
	_           [64]byte
	startTime   time.Time
	softLimitNs int64
	hardLimitNs int64
	isMoveTime  bool
	nodeLimit   uint64
	rootRisk    map[Move]int
	disableBook bool
}

func NewSearchEngine(out io.Writer) *SearchEngine {
	se := &SearchEngine{
		TT:      NewTranspositionTable(64),
		Threads: 1,
		MultiPV: 1,
		Out:     out,
	}
	se.SetThreads(1)
	return se
}

func (se *SearchEngine) SetThreads(n int) {
	if n < 1 {
		n = 1
	}
	if n > 64 {
		n = 64
	}
	se.Threads = n
	if maxP := runtime.NumCPU(); n > maxP {
		runtime.GOMAXPROCS(n)
	} else {
		runtime.GOMAXPROCS(maxP)
	}
	for len(se.workers) < n {
		id := len(se.workers)
		se.workers = append(se.workers, &Worker{
			id:     id,
			engine: se,
		})
	}
}

func (se *SearchEngine) SetHash(mb int) {
	se.TT.Resize(mb)
}

func (se *SearchEngine) ClearState() {
	se.TT.Clear(se.Threads)
	for _, w := range se.workers {
		w.killers = [MaxPly + 4][2]Move{}
		w.counters = [90][90]Move{}
		w.history = [2][90][90]int32{}
		w.order = moveHistory{}
	}
}

func (se *SearchEngine) Stop() {
	se.stopFlag.Store(true)
}

func (se *SearchEngine) TotalNodes() uint64 {
	var sum uint64
	n := se.Threads
	if n > len(se.workers) {
		n = len(se.workers)
	}
	for i := 0; i < n; i++ {
		sum += se.workers[i].pubNodes.Load()
	}
	return sum
}

func (se *SearchEngine) emitLine(line string) {
	if se.Out == nil {
		return
	}
	se.outMu.Lock()
	fmt.Fprintln(se.Out, line)
	se.outMu.Unlock()
}

// markAccChild records a deferred (lazy) accumulator transition from ply to ply+1.
func (w *Worker) markAccChild(ply int, movedPiece uint8, from, to int, capPiece uint8) {
	var km uint8
	if PieceTypeOf(movedPiece) == PtKing {
		c := PieceColor(movedPiece)
		koFrom := KingOrientTable[c][from]
		koTo := KingOrientTable[c][to]
		if koFrom.Bucket != koTo.Bucket || koFrom.Mirror != koTo.Mirror {
			km = 1 << c
		}
	}
	w.accDirty[ply+1] = true
	w.accMove[ply+1] = dirtyAccMove{
		movedPiece: movedPiece,
		capPiece:   capPiece,
		from:       uint8(from),
		to:         uint8(to),
		isNull:     false,
		kingMask:   km,
	}
}

func (w *Worker) markAccNull(ply int) {
	w.accDirty[ply+1] = true
	w.accMove[ply+1] = dirtyAccMove{isNull: true}
}

// ensureAcc materializes w.acc[ply] from the closest computed ancestor, refreshing
// only the perspective(s) whose king bucket/mirror changed (or both if chain >= 14).
func (w *Worker) ensureAcc(ply int) {
	if !w.accDirty[ply] {
		return
	}
	k := ply
	var km uint8
	for k > 0 && w.accDirty[k] {
		km |= w.accMove[k].kingMask
		if ply-k >= 14 {
			km = 3
			break
		}
		k--
	}
	if w.accDirty[k] {
		km = 3
	}
	if km == 3 {
		RefreshAccumulatorFinny(&w.pos, &w.acc[ply], &w.finny)
		w.accDirty[ply] = false
		return
	}
	if km == 0 {
		for j := k + 1; j <= ply; j++ {
			dm := w.accMove[j]
			if dm.isNull {
				w.acc[j] = w.acc[j-1]
			} else {
				UpdateAccumulatorDelta(&w.acc[j], &w.acc[j-1], dm.movedPiece, int(dm.from), int(dm.to), dm.capPiece)
			}
			w.accDirty[j] = false
		}
		return
	}
	// Only one perspective's king changed: refresh that perspective at ply and incrementally update the other in-place!
	for persp := 0; persp < 2; persp++ {
		if (km & (1 << persp)) != 0 {
			RefreshPerspectiveFinny(&w.pos, &w.acc[ply], persp, &w.finny)
		} else {
			for j := k + 1; j <= ply; j++ {
				dm := w.accMove[j]
				if dm.isNull {
					w.acc[j].Val[persp] = w.acc[j-1].Val[persp]
					w.acc[j].PSQT[persp] = w.acc[j-1].PSQT[persp]
					w.acc[j].Bucket[persp] = w.acc[j-1].Bucket[persp]
					w.acc[j].Mirror[persp] = w.acc[j-1].Mirror[persp]
				} else {
					UpdateAccumulatorDeltaPersp(&w.acc[j], &w.acc[j-1], persp, dm.movedPiece, int(dm.from), int(dm.to), dm.capPiece)
				}
			}
		}
	}
	w.accDirty[ply] = false
}

func computeTimeBudgets(lim SearchLimits, side int) (softNs, hardNs int64) {
	if lim.Infinite {
		return 0, 0
	}
	if lim.MoveTime > 0 {
		// Reserve a tiny safety margin so OS pipe flush finishes cleanly within MoveTime.
		hardMs := lim.MoveTime - min(10, max(2, lim.MoveTime/50))
		if hardMs < 5 {
			hardMs = lim.MoveTime
		}
		if hardMs < 1 {
			hardMs = 1
		}
		// For fixed movetime, use the full time budget (partial-iteration improvements are preserved).
		return int64(hardMs) * 1e6, int64(hardMs) * 1e6
	}
	rem := lim.WTime
	inc := lim.WInc
	if side == ColorBlack {
		rem = lim.BTime
		inc = lim.BInc
	}
	if rem > 0 {
		mtg := lim.MovesToGo
		if mtg <= 0 || mtg > 40 {
			mtg = 28
		}
		optMs := rem/mtg + (inc*3)/4 - 15
		maxMs := rem/4 - 15
		if optMs < 10 {
			optMs = 10
		}
		if maxMs < optMs {
			maxMs = optMs
		}
		if maxMs > rem-15 && rem > 20 {
			maxMs = rem - 15
		}
		return int64(optMs) * 1e6, int64(maxMs) * 1e6
	}
	return 0, 0
}

func scoreToUCI(score int) string {
	// A rule win/loss is decisive but is not a checkmate.  Keep the UCI score
	// in cp territory instead of printing a misleading "mate 1".
	if score == ScoreRuleWin {
		return fmt.Sprintf("cp %d", ScoreMate)
	}
	if score == -ScoreRuleWin {
		return fmt.Sprintf("cp %d", -ScoreMate)
	}
	if score >= ScoreMateMax {
		plies := ScoreMate - score
		moves := (plies + 1) / 2
		if moves < 1 {
			moves = 1
		}
		return fmt.Sprintf("mate %d", moves)
	}
	if score <= -ScoreMateMax {
		plies := ScoreMate + score
		moves := (plies + 1) / 2
		if moves < 1 {
			moves = 1
		}
		return fmt.Sprintf("mate -%d", moves)
	}
	return fmt.Sprintf("cp %d", score)
}

func scoreToWDL(score int) (int, int, int) {
	if score >= ScoreMateMax {
		return 1000, 0, 0
	}
	if score <= -ScoreMateMax {
		return 0, 0, 1000
	}
	winProb := 1.0 / (1.0 + math.Exp(-float64(score)/260.0))
	lossProb := 1.0 / (1.0 + math.Exp(float64(score)/260.0))
	drawFactor := math.Exp(-math.Pow(float64(score)/340.0, 2)) * 0.28
	w := int(math.Round(winProb * (1.0 - drawFactor) * 1000.0))
	l := int(math.Round(lossProb * (1.0 - drawFactor) * 1000.0))
	if w < 0 {
		w = 0
	}
	if l < 0 {
		l = 0
	}
	if w+l > 1000 {
		scale := 1000.0 / float64(w+l)
		w = int(float64(w) * scale)
		l = 1000 - w
	}
	d := 1000 - w - l
	return w, d, l
}

func formatPV(pv []Move) string {
	if len(pv) == 0 {
		return ""
	}
	var sb strings.Builder
	for i, m := range pv {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(m.String())
	}
	return sb.String()
}

func (se *SearchEngine) Search(rootPos *Position, lim SearchLimits) SearchResult {
	se.stopFlag.Store(false)
	return se.searchPrepared(rootPos, lim)
}

func (se *SearchEngine) searchPrepared(rootPos *Position, lim SearchLimits) SearchResult {
	se.startTime = time.Now()
	se.TT.NewSearch()

	maxDepth := lim.Depth
	if maxDepth <= 0 || maxDepth > MaxPly-4 {
		maxDepth = MaxPly - 4
	}
	se.softLimitNs, se.hardLimitNs = computeTimeBudgets(lim, rootPos.Side)
	se.isMoveTime = !lim.Infinite && lim.MoveTime > 0
	se.nodeLimit = lim.Nodes

	legal := rootPos.GenLegalMoves()
	if len(legal) == 0 {
		se.emitLine("info depth 0 score mate 0 nodes 0 nps 0 time 0")
		se.emitLine("bestmove (none)")
		return SearchResult{Score: -ScoreMate}
	}
	if ended, score := rootPos.ruleEndRoot(); ended {
		se.emitLine(fmt.Sprintf("info depth 0 score %s nodes 0 nps 0 time 0", scoreToUCI(score)))
		se.emitLine("bestmove (none)")
		return SearchResult{Score: score}
	}
	multiPV := lim.MultiPV
	if multiPV < 1 {
		multiPV = se.MultiPV
	}
	multiPV = min(len(legal), 10, max(1, multiPV))
	se.rootRisk = nil
	guide := NoMove
	if multiPV == 1 && !se.disableBook {
		guide = rootPos.openingMove(legal)
		if guide != NoMove {
			for i, m := range legal {
				if m == guide {
					legal[0], legal[i] = m, legal[0]
					break
				}
			}
		}
	}
	inCheck := rootPos.HistoryCheck[rootPos.GamePly]
	baseRisk := 0
	if !inCheck {
		baseRisk = -rootPos.SafetyCorrection()
	}
	// A direct mate and a stalemate are equally decisive. Keep root-only
	// preferences separate from transposition scores and terminal values.
	for i, move := range legal {
		rootPos.MakeMove(move)
		mate := rootPos.HistoryCheck[rootPos.GamePly] && !rootPos.HasLegalMove()
		if !inCheck {
			risk := rootPos.blockadeRisk(move)
			if !rootPos.HistoryCheck[rootPos.GamePly] {
				// The post-move perspective belongs to the opponent. Penalize
				// new danger without counting an existing trapped rook twice.
				risk = max(risk, min(40, (rootPos.SafetyCorrection()-baseRisk)/2))
			}
			if guide != NoMove && move != guide {
				risk += 60
			}
			if risk > 0 {
				if se.rootRisk == nil {
					se.rootRisk = make(map[Move]int)
				}
				se.rootRisk[move] = min(risk, 100)
			}
		}
		rootPos.UnmakeMove(move)
		if mate {
			legal[0], legal[i] = legal[i], legal[0]
			break
		}
	}

	numWorkers := se.Threads
	if numWorkers < 1 {
		numWorkers = 1
	}
	for i := 0; i < numWorkers; i++ {
		w := se.workers[i]
		w.pos = *rootPos
		RefreshAccumulator(&w.pos, &w.acc[0])
		w.accDirty[0] = false
		w.evalStack[0] = calibrateSearchEval(w.searchEval(0)) + w.evalCorrection(0)
		if w.pos.HistoryCheck[w.pos.GamePly] {
			w.evalStack[0] = ScoreNone
		}
		w.localNodes = 0
		w.pubNodes.Store(0)
		w.selDepth = 0
		w.aborted = false
		w.verifyPly = 0
		w.excludedCnt = 0
		w.doubleExt[0] = 0
		w.cutoffCnt[0] = 0
		w.cutoffCnt[1] = 0
		w.killers = [MaxPly + 4][2]Move{}
		w.order.lowPlyHist = [lowPlyMax][90][90]int16{}
		w.partialValid = false
		w.completedDepth = 0
		w.completedScore = -ScoreInfinite
		w.rootMoves = make([]Move, len(legal))
		copy(w.rootMoves, legal)
		// Age main history slightly so cross-move knowledge persists without stale overflow.
		for c := 0; c < 2; c++ {
			for f := 0; f < 90; f++ {
				for t := 0; t < 90; t++ {
					w.history[c][f][t] >>= 2
				}
			}
		}
	}

	var wg sync.WaitGroup
	// Launch Lazy SMP helper workers without OS-thread pinning so Go's runtime/GC never contends
	// with 12 pinned goroutines on a 12-logical-CPU machine.
	for i := 1; i < numWorkers; i++ {
		worker := se.workers[i]
		wg.Add(1)
		go func(w *Worker) {
			defer wg.Done()
			w.runHelper(maxDepth)
			w.flushNodes()
		}(worker)
	}

	// Main worker (id=0) drives iterative deepening, MultiPV, time management, and UCI info output.
	mainW := se.workers[0]
	res := mainW.runMain(maxDepth, multiPV)
	mainW.flushNodes()
	se.stopFlag.Store(true)

	wg.Wait()

	// Lazy SMP best-thread selection (single-PV only): Stockfish-style weighted consensus voting
	// across all workers, preventing a single noisy staggered helper from overriding main with a blunder.
	if multiPV == 1 && numWorkers > 1 {
		type candidate struct {
			w     *Worker
			move  Move
			depth int
			score int
		}
		cands := make([]candidate, 0, numWorkers)
		cands = append(cands, candidate{w: mainW, move: res.BestMove, depth: res.Depth, score: res.Score})
		minScore := res.Score
		for i := 1; i < numWorkers; i++ {
			hw := se.workers[i]
			if hw.completedDepth <= 0 || hw.completedLine.Move == NoMove {
				continue
			}
			cands = append(cands, candidate{
				w:     hw,
				move:  hw.completedLine.Move,
				depth: hw.completedDepth,
				score: hw.completedScore,
			})
			if hw.completedScore < minScore {
				minScore = hw.completedScore
			}
		}

		bestW := mainW
		bestDepth := res.Depth
		bestScore := res.Score
		if len(cands) > 1 {
			// Check for forced winning mate first
			mateFound := false
			for _, c := range cands {
				if c.score >= ScoreMateMax {
					if !mateFound || c.score > bestScore {
						mateFound = true
						bestW = c.w
						bestDepth = c.depth
						bestScore = c.score
					}
				}
			}
			if !mateFound {
				votes := make(map[Move]int64, len(cands))
				for _, c := range cands {
					diff := int64(c.score - minScore + 14)
					if diff < 1 {
						diff = 1
					}
					votes[c.move] += diff * int64(c.depth)
				}
				bestVote := votes[res.BestMove]
				for _, c := range cands[1:] {
					if c.score <= -ScoreMateMax && bestScore > -ScoreMateMax {
						continue
					}
					v := votes[c.move]
					if v > bestVote || (v == bestVote && c.depth > bestDepth && c.score >= bestScore) {
						bestVote = v
						bestW = c.w
						bestDepth = c.depth
						bestScore = c.score
					}
				}
			}
		}
		if bestW != mainW {
			ln := bestW.completedLine
			res.BestMove = ln.Move
			res.Score = ln.Score
			res.Depth = ln.Depth
			res.SelDepth = ln.SelDepth
			res.Lines = []RootLine{ln}
			if len(ln.PV) >= 2 {
				res.Ponder = ln.PV[1]
			} else {
				res.Ponder = NoMove
			}
		}
	}

	totalNodes := se.TotalNodes()
	elapsedMs := time.Since(se.startTime).Milliseconds()
	if elapsedMs < 1 {
		elapsedMs = 1
	}
	nps := (totalNodes * 1000) / uint64(elapsedMs)
	res.Nodes = totalNodes
	res.TimeMs = elapsedMs
	res.NPS = nps

	// 最终信息行：使用整次搜索的总节点/总用时，避免短时限下界面只看到上一次完整迭代的旧统计。
	finalHashfull := se.TT.Hashfull()
	for idx, ln := range res.Lines {
		if idx >= multiPV {
			break
		}
		winW, drawW, lossW := scoreToWDL(ln.Score)
		se.emitLine(fmt.Sprintf(
			"info depth %d seldepth %d multipv %d score %s wdl %d %d %d nodes %d nps %d hashfull %d time %d pv %s",
			ln.Depth, ln.SelDepth, idx+1, scoreToUCI(ln.Score),
			winW, drawW, lossW, totalNodes, nps, finalHashfull, elapsedMs, formatPV(ln.PV),
		))
	}

	if res.Ponder != NoMove {
		se.emitLine(fmt.Sprintf("bestmove %s ponder %s", res.BestMove.String(), res.Ponder.String()))
	} else {
		se.emitLine(fmt.Sprintf("bestmove %s", res.BestMove.String()))
	}
	return res
}

func (w *Worker) flushNodes() {
	w.pubNodes.Store(w.localNodes)
}

func (w *Worker) tickNode(allowAbort bool) bool {
	w.localNodes++
	if (w.localNodes & 2047) == 0 {
		w.pubNodes.Store(w.localNodes)
		if !allowAbort {
			return false
		}
		if w.engine.stopFlag.Load() {
			w.aborted = true
			return true
		}
		if w.id == 0 {
			if w.engine.nodeLimit > 0 && w.engine.TotalNodes() >= w.engine.nodeLimit {
				w.engine.stopFlag.Store(true)
				w.aborted = true
				return true
			}
			if w.engine.hardLimitNs > 0 && time.Since(w.engine.startTime).Nanoseconds() >= w.engine.hardLimitNs {
				w.engine.stopFlag.Store(true)
				w.aborted = true
				return true
			}
		}
	}
	return false
}

func (w *Worker) isRootExcluded(m Move) bool {
	for i := 0; i < w.excludedCnt; i++ {
		if w.excludedRoot[i] == m {
			return true
		}
	}
	return false
}

// runHelper runs Lazy SMP helper search with staggered depth progression for TT diversity.
func (w *Worker) runHelper(maxDepth int) {
	depth := 1 + (w.id % 3)
	if depth > maxDepth {
		depth = 1
	}
	prevScore := 0
	for depth <= maxDepth {
		if w.engine.stopFlag.Load() {
			break
		}
		w.aborted = false
		w.selDepth = 0
		score := w.aspirationRoot(depth, prevScore, true)
		if w.aborted || w.engine.stopFlag.Load() {
			break
		}
		prevScore = score
		if w.pvLen[0] > 0 {
			pv := make([]Move, w.pvLen[0])
			copy(pv, w.pvTable[0][:w.pvLen[0]])
			sd := max(depth, w.selDepth)
			w.completedDepth = depth
			w.completedScore = score
			w.completedLine = RootLine{
				Move:     pv[0],
				Score:    score,
				Depth:    depth,
				SelDepth: sd,
				PV:       pv,
			}
			for i, m := range w.rootMoves {
				if m == pv[0] {
					w.rootMoves[i], w.rootMoves[0] = w.rootMoves[0], m
					break
				}
			}
		}
		// Stagger depth increments across helper threads to reduce redundant search overlap.
		step := 1
		if depth >= 4 && ((depth+w.id)%3 == 0) && (w.id&1) == 1 {
			step = 2
		}
		depth += step
	}
}

func (w *Worker) runMain(maxDepth int, multiPV int) SearchResult {
	bestLines := make([]RootLine, 0, multiPV)
	bestLines = append(bestLines, RootLine{
		Move:  w.rootMoves[0],
		Score: 0,
		Depth: 1,
		PV:    []Move{w.rootMoves[0]},
	})

	prevScores := make([]int, multiPV)
	var stableMove Move
	stableCount := 0

	for depth := 1; depth <= maxDepth; depth++ {
		allowAbort := depth > 1
		if allowAbort && w.engine.stopFlag.Load() {
			break
		}

		w.excludedCnt = 0
		w.partialValid = false
		curLines := make([]RootLine, 0, multiPV)
		lastScore := bestLines[0].Score

		for pvIdx := 0; pvIdx < multiPV; pvIdx++ {
			w.selDepth = 0
			w.aborted = false
			score := w.aspirationRoot(depth, prevScores[pvIdx], allowAbort)
			if w.aborted {
				break
			}
			pvLen := w.pvLen[0]
			var pv []Move
			if pvLen > 0 {
				pv = make([]Move, pvLen)
				copy(pv, w.pvTable[0][:pvLen])
			} else {
				for _, rm := range w.rootMoves {
					if !w.isRootExcluded(rm) {
						pv = []Move{rm}
						break
					}
				}
			}
			if len(pv) == 0 {
				break
			}
			chosen := pv[0]
			prevScores[pvIdx] = score
			sd := max(depth, w.selDepth)
			curLines = append(curLines, RootLine{
				Move:     chosen,
				Score:    score,
				Depth:    depth,
				SelDepth: sd,
				PV:       pv,
			})
			w.excludedRoot[w.excludedCnt] = chosen
			w.excludedCnt++
		}

		if len(curLines) > 0 && (!w.aborted || len(curLines) == multiPV) {
			sort.SliceStable(curLines, func(i, j int) bool {
				return curLines[i].Score > curLines[j].Score
			})
			bestLines = curLines
			w.completedDepth = depth
			w.completedScore = bestLines[0].Score
			w.completedLine = bestLines[0]

			// Reorder rootMoves so PV moves are searched first at depth+1.
			newOrder := make([]Move, 0, len(w.rootMoves))
			for _, ln := range bestLines {
				newOrder = append(newOrder, ln.Move)
			}
			for _, rm := range w.rootMoves {
				seen := false
				for _, ln := range bestLines {
					if ln.Move == rm {
						seen = true
						break
					}
				}
				if !seen {
					newOrder = append(newOrder, rm)
				}
			}
			w.rootMoves = newOrder

			// Emit UCI info lines
			w.flushNodes()
			nodes := w.engine.TotalNodes()
			elapsedMs := time.Since(w.engine.startTime).Milliseconds()
			nps := nodes * 1000
			if elapsedMs > 0 {
				nps = (nodes * 1000) / uint64(elapsedMs)
			}
			hf := w.engine.TT.Hashfull()

			for idx, ln := range bestLines {
				winW, drawW, lossW := scoreToWDL(ln.Score)
				w.engine.emitLine(fmt.Sprintf(
					"info depth %d seldepth %d multipv %d score %s wdl %d %d %d nodes %d nps %d hashfull %d time %d pv %s",
					ln.Depth, ln.SelDepth, idx+1, scoreToUCI(ln.Score),
					winW, drawW, lossW, nodes, nps, hf, elapsedMs, formatPV(ln.PV),
				))
			}

			if bestLines[0].Move == stableMove {
				stableCount++
			} else {
				stableMove = bestLines[0].Move
				stableCount = 1
			}
		} else if w.aborted && multiPV == 1 && w.partialValid && w.partialMove != NoMove && w.partialMove != bestLines[0].Move {
			// If we completed move 0 and found a strictly better exact root move before time ran out, adopt it!
			sd := max(depth, w.selDepth)
			pv := w.partialPV
			if len(pv) == 0 {
				pv = []Move{w.partialMove}
			}
			bestLines[0] = RootLine{
				Move:     w.partialMove,
				Score:    w.partialScore,
				Depth:    depth,
				SelDepth: sd,
				PV:       pv,
			}
			w.flushNodes()
			nodes := w.engine.TotalNodes()
			elapsedMs := time.Since(w.engine.startTime).Milliseconds()
			nps := nodes * 1000
			if elapsedMs > 0 {
				nps = (nodes * 1000) / uint64(elapsedMs)
			}
			winW, drawW, lossW := scoreToWDL(w.partialScore)
			w.engine.emitLine(fmt.Sprintf(
				"info depth %d seldepth %d multipv 1 score %s wdl %d %d %d nodes %d nps %d hashfull %d time %d pv %s",
				depth, sd, scoreToUCI(w.partialScore),
				winW, drawW, lossW, nodes, nps, w.engine.TT.Hashfull(), elapsedMs, formatPV(pv),
			))
		}

		if w.aborted || w.engine.stopFlag.Load() {
			break
		}

		// Forced single legal move: exit early after depth 6 when timed.
		if len(w.rootMoves) == 1 && w.engine.softLimitNs > 0 && depth >= 6 {
			break
		}

		// Soft time bound check after completing a full iteration.
		if w.engine.softLimitNs > 0 {
			elapsedNs := time.Since(w.engine.startTime).Nanoseconds()
			if w.engine.isMoveTime {
				// Under fixed movetime, only stop early if we've used >= 96% of hard budget.
				if elapsedNs >= (w.engine.hardLimitNs*96)/100 {
					break
				}
			} else {
				softTarget := w.engine.softLimitNs
				if depth >= 5 && multiPV == 1 && lastScore-bestLines[0].Score >= 50 {
					softTarget = min(w.engine.hardLimitNs, softTarget*3/2)
				} else if stableCount >= 5 && multiPV == 1 {
					softTarget = (softTarget * 85) / 100
				} else if depth >= 5 && stableCount == 1 && multiPV == 1 {
					softTarget = min(w.engine.hardLimitNs, softTarget*6/5)
				}
				if elapsedNs >= softTarget {
					break
				}
			}
		}
	}

	top := bestLines[0]
	var ponder Move
	if len(top.PV) >= 2 {
		ponder = top.PV[1]
	}
	return SearchResult{
		BestMove: top.Move,
		Ponder:   ponder,
		Score:    top.Score,
		Depth:    top.Depth,
		SelDepth: top.SelDepth,
		Lines:    bestLines,
	}
}

func (w *Worker) aspirationRoot(depth int, prevScore int, allowAbort bool) int {
	if depth < 5 || prevScore >= ScoreMateMax || prevScore <= -ScoreMateMax {
		return w.searchRoot(depth, -ScoreInfinite, ScoreInfinite, allowAbort)
	}
	delta := 20 + (w.id%3)*5
	alpha := max(-ScoreInfinite, prevScore-delta)
	beta := min(ScoreInfinite, prevScore+delta)

	for {
		score := w.searchRoot(depth, alpha, beta, allowAbort)
		if w.aborted {
			return score
		}
		if score <= alpha {
			beta = (alpha + beta) / 2
			alpha = max(-ScoreInfinite, score-delta)
		} else if score >= beta {
			beta = min(ScoreInfinite, score+delta)
		} else {
			return score
		}
		delta += delta/2 + 16
		if delta > 800 {
			alpha = -ScoreInfinite
			beta = ScoreInfinite
		}
	}
}

func pickMove(moves *[MaxMoves]Move, scores *[MaxMoves]int32, start, count int) Move {
	if start+1 >= count {
		return moves[start]
	}
	s := scores[start:count]
	bestOff := 0
	bestScore := s[0]
	for i := 1; i < len(s); i++ {
		if sc := s[i]; sc > bestScore {
			bestScore = sc
			bestOff = i
		}
	}
	if bestOff != 0 {
		bestIdx := start + bestOff
		moves[start], moves[bestIdx] = moves[bestIdx], moves[start]
		scores[start], scores[bestIdx] = bestScore, s[0]
	}
	return moves[start]
}

func (w *Worker) updateHistory(side int, m Move, bonus int32) {
	f := m.From()
	t := m.To()
	cur := w.history[side][f][t]
	absB := bonus
	if absB < 0 {
		absB = -absB
	}
	if absB > 16384 {
		absB = 16384
		bonus = max(-16384, min(16384, bonus))
	}
	cur += bonus - (cur*absB)/16384
	w.history[side][f][t] = cur
}

func (w *Worker) searchRoot(depth int, alpha, beta int, allowAbort bool) int {
	w.pvLen[0] = 0
	inCheck := w.pos.HistoryCheck[w.pos.GamePly]
	_, ttMove, _, _, _, _ := w.engine.TT.Probe(w.pos.Hash, 0)

	n := 0
	for _, rm := range w.rootMoves {
		if w.isRootExcluded(rm) {
			continue
		}
		w.moveBuf[0][n] = rm
		if w.excludedCnt == 0 && n == 0 {
			w.scoreBuf[0][n] = 2_000_000_000
		} else if rm == ttMove {
			w.scoreBuf[0][n] = 1_900_000_000
		} else {
			capP := w.pos.Board[rm.To()]
			if capP != EmptyPiece {
				w.scoreBuf[0][n] = w.captureScore(rm)
			} else {
				noise := int32(0)
				if w.id > 0 {
					noise = int32(((int(rm)*37 + w.id*131) & 127) - 64)
				}
				w.scoreBuf[0][n] = w.history[w.pos.Side][rm.From()][rm.To()] + noise
			}
		}
		n++
	}
	if n == 0 {
		return -ScoreMate
	}

	bestScore := -ScoreInfinite
	bestMove := w.moveBuf[0][0]
	origAlpha := alpha
	completedFirst := false

	for i := 0; i < n; i++ {
		m := pickMove(&w.moveBuf[0], &w.scoreBuf[0], i, n)
		movedPiece := w.pos.Board[m.From()]
		capPiece := w.pos.Board[m.To()]
		if !w.pos.MakeMove(m) {
			continue
		}
		w.engine.TT.Prefetch(w.pos.Hash)
		if w.tickNode(allowAbort) {
			w.pos.UnmakeMove(m)
			return bestScore
		}

		w.markAccChild(0, movedPiece, m.From(), m.To(), capPiece)
		w.moveStack[0] = m
		w.order.stack[0] = moveIndex(movedPiece, m.To())
		w.doubleExt[1] = 0

		givesCheck := w.pos.HistoryCheck[w.pos.GamePly]
		ext := 0
		if inCheck || (givesCheck && depth <= 6) {
			ext = 1
		}
		newDepth := depth - 1 + ext

		a, b, risk := alpha, beta, 0
		if w.engine.rootRisk != nil {
			risk = w.engine.rootRisk[m]
			if a > -ScoreRiskMax && a < ScoreRiskMax {
				a = min(ScoreRiskMax-1, a+risk)
			}
			if b > -ScoreRiskMax && b < ScoreRiskMax {
				b = min(ScoreRiskMax, b+risk)
			}
		}
		var score int
		if i == 0 {
			score = -w.negamax(newDepth, 1, -b, -a, true, false, NoMove, allowAbort)
		} else {
			red := 0
			if depth >= 3 && i >= 3 && capPiece == EmptyPiece && !inCheck && !givesCheck {
				red = (lmrTable[min(depth, MaxPly-1)][min(i+1, MaxMoves-1)] - 1024) >> 10
				if red < 0 {
					red = 0
				}
				if red > newDepth-1 {
					red = max(0, newDepth-1)
				}
			}
			dSearch := max(0, newDepth-red)
			score = -w.negamax(dSearch, 1, -a-1, -a, false, true, NoMove, allowAbort)
			if !w.aborted && score > a && red > 0 {
				score = -w.negamax(newDepth, 1, -a-1, -a, false, true, NoMove, allowAbort)
			}
			if !w.aborted && score > a && score < b {
				score = -w.negamax(newDepth, 1, -b, -a, true, false, NoMove, allowAbort)
			}
		}

		w.pos.UnmakeMove(m)
		if risk != 0 && score > -ScoreRiskMax && score < ScoreRiskMax {
			score = max(-ScoreRiskMax+1, score-risk)
		}
		if w.aborted {
			return bestScore
		}
		if i == 0 {
			completedFirst = true
		}

		if score > bestScore {
			bestScore = score
			bestMove = m
			if score > alpha {
				alpha = score
				w.pvTable[0][0] = m
				childLen := w.pvLen[1]
				copy(w.pvTable[0][1:1+childLen], w.pvTable[1][:childLen])
				w.pvLen[0] = 1 + childLen

				if completedFirst && w.excludedCnt == 0 && score < beta {
					w.partialValid = true
					w.partialMove = m
					w.partialScore = score
					w.partialPV = make([]Move, w.pvLen[0])
					copy(w.partialPV, w.pvTable[0][:w.pvLen[0]])
				}

				if score >= beta {
					if capPiece == EmptyPiece {
						bonus := min(int32(2200), int32(190*depth-140))
						w.updateHistory(w.pos.Side, m, bonus)
						w.order.lowPlyUpdate(0, m, bonus)
					}
					break
				}
			}
		}
	}

	bound := BoundExact
	if bestScore <= origAlpha {
		bound = BoundUpper
	} else if bestScore >= beta {
		bound = BoundLower
	}
	if w.excludedCnt == 0 && w.pos.cacheable(depth, bestScore) && len(w.engine.rootRisk) == 0 {
		w.engine.TT.StoreFull(w.pos.Hash, bestMove, bestScore, ScoreNone, depth, bound, true, 0)
	}
	return bestScore
}

// The board hash omits the reversible-move clock and repetition history.
// Keep rule wins and scores close to the draw boundary out of the shared TT.
func (pos *Position) cacheable(depth, score int) bool {
	return int(pos.Halfmove)+max(depth, 1) < 120 && score != ScoreRuleWin && score != -ScoreRuleWin
}

// Adjudicate a position with history before consulting board-only caches.
// At the 120-ply boundary the app checks for mate or stalemate before a draw.
func (pos *Position) ruleEndRoot() (bool, int) {
	if pos.Halfmove >= 120 && !pos.HasLegalMove() {
		return true, -ScoreMate
	}
	if rep, score := pos.RepetitionScore(0); rep {
		return true, score
	}
	return pos.Halfmove >= 120, 0
}

func (w *Worker) ruleEnd(ply int) (bool, int) {
	if w.pos.Halfmove >= 120 && !w.pos.HasLegalMove() {
		return true, -ScoreMate + ply
	}
	if rep, score := w.pos.RepetitionScoreWithScratch(ply, &w.repPos); rep {
		return true, score
	}
	return w.pos.Halfmove >= 120, 0
}

func (w *Worker) negamax(depth int, ply int, alpha, beta int, pvNode bool, cutNode bool, excludedMove Move, allowAbort bool) int {
	w.pvLen[ply] = 0
	if ply > w.selDepth {
		w.selDepth = ply
	}
	if excludedMove == NoMove {
		if ended, score := w.ruleEnd(ply); ended {
			return score
		}
	}
	if ply >= MaxPly-2 {
		if !w.pos.HasLegalMove() {
			return -ScoreMate + ply
		}
		return calibrateSearchEval(w.searchEval(ply)) + w.evalCorrection(ply)
	}

	// 2. Mate distance pruning
	if mAlpha := -ScoreMate + ply; alpha < mAlpha {
		alpha = mAlpha
	}
	if mBeta := ScoreMate - ply - 1; beta > mBeta {
		beta = mBeta
	}
	if alpha >= beta {
		return alpha
	}

	// 3. Leaf -> Quiescence search
	inCheck := w.pos.HistoryCheck[w.pos.GamePly]
	if depth <= 0 && !inCheck {
		return w.qsearch(ply, alpha, beta, 0, allowAbort, pvNode)
	}
	if depth < 0 {
		depth = 0
	}

	// 4. Lockless 4-way Transposition Table probe
	var ttHit bool
	var ttMove Move
	var ttScore, ttEval, ttDepth int
	var ttBound uint8
	var ttPV bool
	if excludedMove == NoMove {
		ttHit, ttMove, ttScore, ttEval, ttDepth, ttBound, ttPV = w.engine.TT.ProbeFull(w.pos.Hash, ply)
		if !pvNode && w.verifyPly != ply && ttHit && ttDepth >= depth && int(w.pos.Halfmove)+depth < 120 {
			if ttBound == BoundExact ||
				(ttBound == BoundLower && ttScore >= beta) ||
				(ttBound == BoundUpper && ttScore <= alpha) {
				return ttScore
			}
		}
	}
	ttPV = ttPV || pvNode

	// 5. Static NNUE Evaluation + Evaluation Correction History + TT-Score Refinement
	var rawStaticEval, staticEval, eval int
	improving := false
	if inCheck {
		rawStaticEval = ScoreNone
		staticEval = ScoreNone
		eval = ScoreNone
		w.evalStack[ply] = ScoreNone
	} else {
		if ttHit && ttEval != ScoreNone {
			rawStaticEval = ttEval
		} else {
			rawStaticEval = calibrateSearchEval(w.searchEval(ply))
		}
		staticEval = rawStaticEval + w.evalCorrection(ply)
		if staticEval >= ScoreMateMax {
			staticEval = ScoreMateMax - 1
		} else if staticEval <= -ScoreMateMax {
			staticEval = -ScoreMateMax + 1
		}
		w.evalStack[ply] = staticEval
		if ply >= 2 && w.evalStack[ply-2] != ScoreNone {
			improving = staticEval > w.evalStack[ply-2]
		} else if ply >= 4 && w.evalStack[ply-4] != ScoreNone {
			improving = staticEval > w.evalStack[ply-4]
		}
		eval = staticEval
		if ttHit && ttScore != ScoreNone && ttScore > -ScoreMateMax && ttScore < ScoreMateMax {
			if ttBound == BoundExact ||
				(ttBound == BoundLower && ttScore > eval) ||
				(ttBound == BoundUpper && ttScore < eval) {
				eval = ttScore
			}
		}
	}

	// 6. Forward Pruning (only on non-PV, non-check, non-excluded, non-mate-window nodes)
	if !pvNode && !inCheck && excludedMove == NoMove && w.verifyPly != ply && beta < ScoreMateMax && alpha > -ScoreMateMax && int(w.pos.Halfmove)+depth < 120 {
		// 6a. Reverse Futility Pruning (Static Null Move Pruning)
		if depth <= 7 {
			margin := 92 * depth
			if improving {
				margin -= 35
			}
			if eval-margin >= beta {
				if !w.pos.HasLegalMove() {
					return -ScoreMate + ply
				}
				return (eval + beta) / 2
			}
		}

		// 6b. Razoring
		if depth <= 3 && eval+260*depth+100 <= alpha {
			q := w.qsearch(ply, alpha, beta, 0, allowAbort, false)
			if w.aborted || q <= alpha {
				return q
			}
		}

		// 6c. Null Move Pruning (only if STM has major attacking pieces: Chariot/Horse/Cannon)
		majors := w.pos.MajorCount[w.pos.Side]
		if w.verifyPly == 0 && depth >= 3 && eval >= beta && (majors > 1 || majors == 1 && depth >= 6) && w.moveStack[ply-1] != NoMove {
			R := 3 + depth/3
			if (eval-beta)/180 > 0 {
				R += min(3, (eval-beta)/180)
			}
			nDepth := max(0, depth-R)
			w.pos.MakeNullMove()
			w.engine.TT.Prefetch(w.pos.Hash)
			w.markAccNull(ply)
			w.moveStack[ply] = NoMove
			w.order.stack[ply] = 0
			w.doubleExt[ply+1] = w.doubleExt[ply]
			nullScore := -w.negamax(nDepth, ply+1, -beta, -beta+1, false, !cutNode, NoMove, allowAbort)
			w.pos.UnmakeNullMove()
			if w.aborted {
				return 0
			}
			if nullScore >= beta {
				if !w.pos.HasLegalMove() {
					return -ScoreMate + ply
				}
				if depth >= 12 || majors == 1 {
					w.verifyPly = ply
					verified := w.negamax(max(1, nDepth), ply, beta-1, beta, false, false, NoMove, allowAbort)
					w.verifyPly = 0
					if w.aborted {
						return 0
					}
					if verified >= beta {
						if verified >= ScoreMateMax {
							return beta
						}
						return verified
					}
				} else {
					if nullScore >= ScoreMateMax {
						return beta
					}
					return nullScore
				}
			}
		}

		// 6d. ProbCut: if a tactical capture already beats beta+margin at reduced depth, cut off!
		// Reuses w.moveBuf[ply] / w.scoreBuf[ply] before MovePicker initializes (zero stack zeroing).
		if depth >= 5 && (!ttHit || ttDepth < depth-3 || ttScore >= beta+180) {
			pcBeta := beta + 195
			if improving {
				pcBeta -= 30
			}
			if pcBeta < ScoreMateMax {
				pcBuf := &w.moveBuf[ply]
				pcSc := &w.scoreBuf[ply]
				pcN := w.pos.GenPseudoMoves(pcBuf, true)
				seeThresh := max(0, pcBeta-staticEval)
				for i := 0; i < pcN; i++ {
					pcSc[i] = w.captureScore(pcBuf[i])
				}
				for i := 0; i < pcN; i++ {
					pm := pickMove(pcBuf, pcSc, i, pcN)
					if pcSc[i] < 0 {
						break
					}
					pFrom, pTo := pm.From(), pm.To()
					pMoved, pCap := w.pos.Board[pFrom], w.pos.Board[pTo]
					if PieceValue[PieceTypeOf(pCap)] < seeThresh {
						continue
					}
					if seeThresh > 0 && !w.pos.SeeGEFast(pm, seeThresh) {
						continue
					}
					if !w.pos.MakeMove(pm) {
						continue
					}
					w.engine.TT.Prefetch(w.pos.Hash)
					if w.tickNode(allowAbort) {
						w.pos.UnmakeMove(pm)
						return 0
					}
					w.markAccChild(ply, pMoved, pFrom, pTo, pCap)
					w.moveStack[ply] = pm
					w.order.stack[ply] = moveIndex(pMoved, pTo)
					w.doubleExt[ply+1] = w.doubleExt[ply]

					sc := -w.qsearch(ply+1, -pcBeta, -pcBeta+1, 0, allowAbort, false)
					if !w.aborted && sc >= pcBeta {
						sc = -w.negamax(depth-4, ply+1, -pcBeta, -pcBeta+1, false, !cutNode, NoMove, allowAbort)
					}
					w.pos.UnmakeMove(pm)
					if w.aborted {
						return 0
					}
					if sc >= pcBeta {
						if w.pos.cacheable(depth-3, sc) {
							w.engine.TT.StoreFull(w.pos.Hash, pm, sc, rawStaticEval, depth-3, BoundLower, ttPV, ply)
						}
						return sc
					}
				}
			}
		}
	}

	// 6e. Internal Iterative Reduction (IIR)
	if depth >= 3 && ttMove == NoMove && !inCheck && excludedMove == NoMove && w.verifyPly != ply {
		depth--
		if cutNode && depth >= 7 {
			depth--
		}
	}

	// 7. Staged Move Picker (TT -> Good Captures -> Killers/Counter -> Quiets -> Bad Captures)
	w.killers[ply+1][0] = NoMove
	w.killers[ply+1][1] = NoMove
	w.cutoffCnt[ply+1] = 0
	prevMove := NoMove
	if ply > 0 {
		prevMove = w.moveStack[ply-1]
	}
	ttCapture := ttMove != NoMove && w.pos.Board[ttMove.To()] != EmptyPiece
	var mp MovePicker
	mp.init(w, ply, ttMove, prevMove)

	bestScore := -ScoreInfinite
	bestMove := NoMove
	origAlpha := alpha
	legalSearched := 0
	var quietsTried [64]Move
	var capturesTried [32]Move
	captureCnt := 0
	quietCnt := 0

	for {
		m, stage, moveScore := mp.next()
		if m == NoMove {
			break
		}
		if m == excludedMove {
			continue
		}
		from := m.From()
		to := m.To()
		movedPiece := w.pos.Board[from]
		capPiece := w.pos.Board[to]
		isQuiet := capPiece == EmptyPiece
		isGoodCap := !isQuiet && (stage == mpStageGoodCap || (stage == mpStageTT && (PieceValue[PieceTypeOf(movedPiece)] <= PieceValue[PieceTypeOf(capPiece)] || w.pos.SeeGEFast(m, 0))))

		// Pre-MakeMove forward pruning (LMP, Futility, History, SEE).
		// When the opponent has major pieces and the move cannot possibly give check (MayGiveCheck == false),
		// prune BEFORE MakeMove/HasLegalMove/UnmakeMove to eliminate ~90% of wasted MakeMove overhead!
		var pruneCand bool
		if !pvNode && !inCheck && legalSearched > 0 && bestScore > -ScoreMateMax && w.pos.Halfmove < 120 {
			if isQuiet {
				lmpLimit := 4 + depth*depth
				if !improving {
					lmpLimit = (4 + depth*depth) / 2
				}
				late := depth <= 6 && legalSearched >= lmpLimit
				if late && stage == mpStageQuiets {
					mp.unsortedQuiets = true
				}
				lmrEst := lmrTable[min(depth, MaxPly-1)][min(legalSearched, MaxMoves-1)] >> 10
				lmrDepth := max(0, depth-lmrEst)
				futile := lmrDepth <= 7 && eval+135+95*lmrDepth <= alpha && stage == mpStageQuiets
				if futile && eval+135+95*depth <= alpha {
					mp.unsortedQuiets = true
				}
				histPrune := depth <= 5 && stage == mpStageQuiets && moveScore < int32(-2400*depth)
				pruneCand = late || futile || histPrune
				if !pruneCand && depth <= 6 && stage == mpStageQuiets && lmrDepth <= 4 {
					thresh := 70 * lmrDepth * lmrDepth
					if thresh < 40 {
						thresh = 40
					}
					if PieceValue[PieceTypeOf(movedPiece)] > thresh && !w.pos.SeeGEFast(m, -thresh) {
						pruneCand = true
					}
				}
			} else if !isGoodCap && depth <= 6 {
				thresh := 105 * depth
				if PieceValue[PieceTypeOf(movedPiece)]-PieceValue[PieceTypeOf(capPiece)] > thresh && !w.pos.SeeGEFast(m, -thresh) {
					pruneCand = true
				}
			}
			if pruneCand && w.pos.MajorCount[w.pos.Side^1] > 0 && !w.pos.MayGiveCheck(m) {
				continue
			}
		}

		// Singular Extensions (only on ttMove at stageTT before generating other moves)
		ext := 0
		if ply > 0 && depth >= 7 && m == ttMove && excludedMove == NoMove &&
			ttHit && ttDepth >= depth-3 && (ttBound == BoundLower || ttBound == BoundExact) &&
			ttScore > -ScoreMateMax && ttScore < ScoreMateMax && int(w.pos.Halfmove)+depth < 120 {
			sBeta := max(-ScoreMateMax+1, ttScore-3*depth)
			sDepth := (depth - 1) / 2
			savedEval := w.evalStack[ply]
			savedPvLen := w.pvLen[ply]
			sScore := w.negamax(sDepth, ply, sBeta-1, sBeta, false, cutNode, m, allowAbort)
			w.evalStack[ply] = savedEval
			w.pvLen[ply] = savedPvLen
			if w.aborted {
				return 0
			}
			if sScore < sBeta {
				ext = 1
				if !pvNode && sScore < sBeta-75 && w.doubleExt[ply] < 6 {
					ext = 2
				}
			} else if sBeta >= beta {
				// Multi-Cut: another move besides ttMove already beats beta!
				return sBeta
			} else if ttScore >= beta {
				if !pvNode && cutNode {
					ext = -2
				} else {
					ext = -1
				}
			}
		}

		if !w.pos.MakeMove(m) {
			continue
		}
		givesCheck := w.pos.HistoryCheck[w.pos.GamePly]

		// Fallback post-MakeMove check for pruned candidates that might have given check or stalemated.
		if pruneCand && !givesCheck && w.pos.HasLegalMove() {
			w.pos.UnmakeMove(m)
			continue
		}

		w.engine.TT.Prefetch(w.pos.Hash)
		legalSearched++
		if w.tickNode(allowAbort) {
			w.pos.UnmakeMove(m)
			return 0
		}

		w.markAccChild(ply, movedPiece, from, to, capPiece)
		w.moveStack[ply] = m
		w.order.stack[ply] = moveIndex(movedPiece, to)
		if ext >= 2 {
			w.doubleExt[ply+1] = w.doubleExt[ply] + 1
		} else {
			w.doubleExt[ply+1] = w.doubleExt[ply]
		}

		if ext == 0 && givesCheck && (inCheck || isGoodCap || pvNode) {
			ext = 1
		}
		newDepth := max(0, depth-1+ext)

		var score int
		if legalSearched == 1 {
			score = -w.negamax(newDepth, ply+1, -beta, -alpha, pvNode, false, NoMove, allowAbort)
		} else {
			// Fixed-point 1024-scale Late Move Reductions (LMR) for quiet moves, bad captures, and late good captures
			red := 0
			if depth >= 2 && legalSearched >= 2 {
				dIdx := min(depth, MaxPly-1)
				mIdx := min(legalSearched, MaxMoves-1)
				if isQuiet || !isGoodCap {
					r := lmrTable[dIdx][mIdx]
					if pvNode {
						r -= 1024
					}
					if ttPV {
						r -= 1024
						if ttHit && ttScore <= alpha {
							r += 1024
						}
					}
					if cutNode && !pvNode {
						r += 1536
						if !ttPV {
							r += 512
						}
					}
					if ttCapture {
						r += 1024
					}
					if givesCheck || inCheck {
						r -= 1024
					}
					if !improving {
						r += 1024
					}
					if w.cutoffCnt[ply+1] > 3 {
						r += 1024
					}
					if isQuiet {
						if stage >= mpStageKiller1 && stage <= mpStageCounter {
							r -= 1024
						} else {
							statAdj := max(-2048, min(2048, int(moveScore)/6))
							r -= statAdj
						}
					} else {
						capH := int(w.order.capture[w.pos.Side^1][PieceTypeOf(movedPiece)][to][PieceTypeOf(capPiece)])
						r -= max(-1024, min(1024, capH/4))
					}
					red = r >> 10
				} else if !pvNode && depth >= 3 && legalSearched >= 4 && !givesCheck && !inCheck {
					// Light LMR on late non-checking good captures
					r := lmrTable[dIdx][mIdx] / 2
					if !improving {
						r += 512
					}
					capH := int(w.order.capture[w.pos.Side^1][PieceTypeOf(movedPiece)][to][PieceTypeOf(capPiece)])
					r -= max(-1024, min(1024, capH/4))
					red = min(2, r>>10)
				}
				if red < 0 {
					red = 0
				}
				if red > newDepth-1 {
					red = max(0, newDepth-1)
				}
			}

			dSearch := newDepth - red
			score = -w.negamax(dSearch, ply+1, -alpha-1, -alpha, false, true, NoMove, allowAbort)
			if !w.aborted && score > alpha && red > 0 {
				reDepth := newDepth
				if score > bestScore+60+2*newDepth {
					reDepth = newDepth + 1
				} else if score < bestScore+newDepth && newDepth > 1 {
					reDepth = newDepth - 1
				}
				score = -w.negamax(reDepth, ply+1, -alpha-1, -alpha, false, !cutNode, NoMove, allowAbort)
			}
			if !w.aborted && pvNode && score > alpha && score < beta {
				score = -w.negamax(newDepth, ply+1, -beta, -alpha, true, false, NoMove, allowAbort)
			}
		}

		w.pos.UnmakeMove(m)
		if w.aborted {
			return 0
		}

		if isQuiet && quietCnt < len(quietsTried) {
			quietsTried[quietCnt] = m
			quietCnt++
		} else if !isQuiet && captureCnt < len(capturesTried) {
			capturesTried[captureCnt] = m
			captureCnt++
		}

		if score > bestScore {
			bestScore = score
			bestMove = m
			if score > alpha {
				alpha = score
				if pvNode {
					w.pvTable[ply][0] = m
					cLen := w.pvLen[ply+1]
					copy(w.pvTable[ply][1:1+cLen], w.pvTable[ply+1][:cLen])
					w.pvLen[ply] = 1 + cLen
				}
				if score >= beta {
					w.cutoffCnt[ply]++
					bonus := min(int32(2200), int32(190*depth-140))
					if bonus < 64 {
						bonus = 64
					}
					if isQuiet {
						if w.killers[ply][0] != m {
							w.killers[ply][1] = w.killers[ply][0]
							w.killers[ply][0] = m
						}
						if prevMove != NoMove {
							w.counters[prevMove.From()][prevMove.To()] = m
						}
						side := w.pos.Side
						w.updateHistory(side, m, bonus)
						w.order.contUpdate(side, ply, w.order.stack[ply], bonus)
						w.order.lowPlyUpdate(ply, m, bonus)
						for _, tried := range quietsTried[:quietCnt] {
							if tried == m {
								continue
							}
							w.updateHistory(side, tried, -bonus)
							w.order.contUpdate(side, ply, moveIndex(w.pos.Board[tried.From()], tried.To()), -bonus)
							w.order.lowPlyUpdate(ply, tried, -bonus)
						}
					} else {
						w.updateCapture(m, bonus)
						for _, tried := range capturesTried[:captureCnt] {
							if tried != m {
								w.updateCapture(tried, -bonus)
							}
						}
					}
					break
				}
			}
		}
	}

	// In Xiangqi, BOTH checkmate and stalemate (困毙) are immediate losses!
	if legalSearched == 0 {
		if excludedMove != NoMove {
			return alpha
		}
		return -ScoreMate + ply
	}

	bound := BoundExact
	if bestScore <= origAlpha {
		bound = BoundUpper
	} else if bestScore >= beta {
		bound = BoundLower
	}

	if excludedMove == NoMove {
		if w.pos.cacheable(depth, bestScore) {
			w.engine.TT.StoreFull(w.pos.Hash, bestMove, bestScore, rawStaticEval, depth, bound, ttPV, ply)
		}
		// Update evaluation correction history on quiet / non-check informative bounds.
		if !inCheck && bestScore > -ScoreMateMax && bestScore < ScoreMateMax &&
			(bestMove == NoMove || w.pos.Board[bestMove.To()] == EmptyPiece) {
			if bound == BoundExact ||
				(bound == BoundLower && bestScore > staticEval) ||
				(bound == BoundUpper && bestScore < staticEval) {
				w.updateEvalCorrection(ply, depth, bestScore-rawStaticEval)
			}
		}
	}
	return bestScore
}

func (w *Worker) qsearch(ply int, alpha, beta int, qply int, allowAbort, tryChecks bool) int {
	w.pvLen[ply] = 0
	if ply > w.selDepth {
		w.selDepth = ply
	}
	if qply > 0 {
		if ended, score := w.ruleEnd(ply); ended {
			return score
		}
	}

	inCheck := w.pos.HistoryCheck[w.pos.GamePly]
	if ply >= MaxPly-2 {
		if !w.pos.HasLegalMove() {
			return -ScoreMate + ply
		}
		return calibrateSearchEval(w.searchEval(ply)) + w.evalCorrection(ply)
	}
	origAlpha := alpha
	bestScore := -ScoreInfinite
	bestMove := NoMove

	// Lockless 4-way TT probe in QSearch (distinguish checks-enabled depth=0 from captures-only depth=-1)
	ttDepthReq := -1
	if inCheck || tryChecks {
		ttDepthReq = 0
	}
	ttHit, ttMove, ttScore, ttEval, ttDepth, ttBound, ttPV := w.engine.TT.ProbeFull(w.pos.Hash, ply)
	if ttHit && ttDepth >= ttDepthReq && w.pos.Halfmove < 119 {
		if ttBound == BoundExact ||
			(ttBound == BoundLower && ttScore >= beta) ||
			(ttBound == BoundUpper && ttScore <= alpha) {
			return ttScore
		}
	}

	var rawStaticEval, staticEval int
	rawStaticEval = ScoreNone
	if !inCheck {
		if ttHit && ttEval != ScoreNone {
			rawStaticEval = ttEval
		} else {
			rawStaticEval = calibrateSearchEval(w.searchEval(ply))
		}
		staticEval = rawStaticEval + w.evalCorrection(ply)
		if staticEval >= ScoreMateMax {
			staticEval = ScoreMateMax - 1
		} else if staticEval <= -ScoreMateMax {
			staticEval = -ScoreMateMax + 1
		}
		bestScore = staticEval
		if bestScore >= beta {
			// Standing pat in a stalemate would turn an immediate loss into a material score.
			// Check only when we are about to cut; otherwise the search loop below proves
			// move availability for free by succeeding at a MakeMove.
			if !w.pos.HasLegalMove() {
				return -ScoreMate + ply
			}
			return bestScore
		}
		if bestScore > alpha {
			alpha = bestScore
		}
	}

	// At every depth a legal reply may be a quiet king move, interposition, or leg block.
	// Quiet checks are limited to the first PV leaf. Evasions are never restricted.
	capturesOnly := !inCheck && !tryChecks
	n := w.pos.GenPseudoMoves(&w.moveBuf[ply], capturesOnly)
	for i := 0; i < n; i++ {
		m := w.moveBuf[ply][i]
		if m == ttMove {
			w.scoreBuf[ply][i] = 2_000_000_000
		} else {
			capP := w.pos.Board[m.To()]
			if capP != EmptyPiece {
				// Fast MVV-LVA + capture history ordering; defer expensive SeeGE until the move is actually picked!
				pt, victim := PieceTypeOf(w.pos.Board[m.From()]), PieceTypeOf(capP)
				w.scoreBuf[ply][i] = 1_000_000_000 + int32(PieceValue[victim]*16-PieceValue[pt]) + int32(w.order.capture[w.pos.Side][pt][m.To()][victim])
			} else {
				w.scoreBuf[ply][i] = w.history[w.pos.Side][m.From()][m.To()]
			}
		}
	}

	legalSearched := 0
	hasLegalMove := false
	for i := 0; i < n; i++ {
		m := pickMove(&w.moveBuf[ply], &w.scoreBuf[ply], i, n)
		from := m.From()
		to := m.To()
		capP := w.pos.Board[to]
		movedP := w.pos.Board[from]

		// Lazy QSearch SEE pruning: always keep checking sacrifices (e.g. Rook/Cannon taking guarded Advisor for mate!)
		badSeeCap := false
		if !inCheck && capP != EmptyPiece && m != ttMove &&
			PieceValue[PieceTypeOf(movedP)] > PieceValue[PieceTypeOf(capP)] &&
			!w.pos.SeeGEFast(m, 0) {
			badSeeCap = true
		}

		if !w.pos.MakeMove(m) {
			continue
		}
		hasLegalMove = true
		givesCheck := w.pos.HistoryCheck[w.pos.GamePly]
		if !inCheck && capP == EmptyPiece && !givesCheck {
			w.pos.UnmakeMove(m)
			continue
		}
		if badSeeCap && (!givesCheck || qply > 2) {
			w.pos.UnmakeMove(m)
			continue
		}
		if !inCheck && !givesCheck && capP != EmptyPiece &&
			staticEval+PieceValue[PieceTypeOf(capP)]+180 < alpha && w.pos.HasLegalMove() {
			w.pos.UnmakeMove(m)
			continue
		}
		w.engine.TT.Prefetch(w.pos.Hash)
		legalSearched++
		if w.tickNode(allowAbort) {
			w.pos.UnmakeMove(m)
			return 0
		}

		w.markAccChild(ply, movedP, from, to, capP)
		w.moveStack[ply] = m
		w.order.stack[ply] = moveIndex(movedP, to)

		score := -w.qsearch(ply+1, -beta, -alpha, qply+1, allowAbort, false)
		w.pos.UnmakeMove(m)
		if w.aborted {
			return 0
		}

		if score > bestScore {
			bestScore = score
			bestMove = m
			if score > alpha {
				alpha = score
				if score >= beta {
					break
				}
			}
		}
	}

	if inCheck && legalSearched == 0 {
		return -ScoreMate + ply
	}
	if !inCheck && !hasLegalMove && !w.pos.HasLegalMove() {
		// No capture and no quiet evasion was made, and the position is actually stalemate.
		return -ScoreMate + ply
	}

	if w.pos.cacheable(0, bestScore) {
		bound := BoundExact
		if bestScore <= origAlpha {
			bound = BoundUpper
		} else if bestScore >= beta {
			bound = BoundLower
		}
		w.engine.TT.StoreFull(w.pos.Hash, bestMove, bestScore, rawStaticEval, ttDepthReq, bound, ttPV, ply)
	}
	return bestScore
}

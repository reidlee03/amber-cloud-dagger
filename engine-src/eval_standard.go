package main

// Search-side evaluation calibration.
//
// A linear fit of the raw NNUE evaluation against fresh depth-12 Pikafish
// (PawnValueNormalized) labels showed a slope of 0.814 and an intercept of
// about +48 cp.  The network under-estimates sharp positions on average and
// misses a small side-to-move tempo.  Applying a mild ×1.10 + 50 cp mapping
// inside search aligns the evaluation with the fixed pruning/aspiration
// margins without retraining or changing the stored weights or the raw UCI
// "eval" diagnostic.  The UCI move scores now use this calibrated scale.
var (
	evalCalScaleNum = 11
	evalCalScaleDen = 10
	evalCalTempo    = defaultEvalCalTempo
)

func calibrateSearchEval(raw int) int {
	return raw*evalCalScaleNum/evalCalScaleDen + evalCalTempo
}

// searchEval ensures the lazy NNUE accumulator at ply is up-to-date and evaluates it
// using the material-phase output bucket of the current board.
func (w *Worker) searchEval(ply int) int {
	w.ensureAcc(ply)
	ob := w.pos.OutputBucket()
	ev := EvaluateNNUEBucket(&w.acc[ply], w.pos.Side, ob)
	if GlobalThr64.Enabled {
		thrCP := EvaluateThr64(&w.pos, w.acc[ply].Mirror[w.pos.Side], ob)
		if GlobalThr64.BenchSink {
			w.y5Sink ^= thrCP
			return ev
		}
		return ev + thrCP
	}
	return ev
}

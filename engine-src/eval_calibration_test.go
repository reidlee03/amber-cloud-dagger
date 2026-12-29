package main

import "testing"

func TestSearchEvalCalibration(t *testing.T) {
	cases := []int{0, 100, -100, 76, -822}
	for _, raw := range cases {
		want := raw*11/10 + defaultEvalCalTempo
		if got := calibrateSearchEval(raw); got != want {
			t.Errorf("calibrateSearchEval(%d) = %d, want %d", raw, got, want)
		}
	}
}

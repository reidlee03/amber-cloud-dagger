package main

import "testing"

func TestSearchEvalCalibration(t *testing.T) {
	cases := map[int]int{
		0:    50,
		100:  160,
		-100: -60,
		76:   133,
		-822: -854,
	}
	for raw, want := range cases {
		if got := calibrateSearchEval(raw); got != want {
			t.Errorf("calibrateSearchEval(%d) = %d, want %d", raw, got, want)
		}
	}
}

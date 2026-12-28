package main

import (
	"runtime"
	"sync"
	"unsafe"
)

const (
	BoundNone  uint8 = 0
	BoundUpper uint8 = 1
	BoundLower uint8 = 2
	BoundExact uint8 = 3
)

// Lockless 16-byte TT entry using Hyatt XOR key verification.
type ttSlot struct {
	keyXor uint64
	data   uint64
}

// 64-byte 4-way associative bucket = 1 exact x86-64 L1 cache line.
type ttBucket struct {
	slots [4]ttSlot
}

type TranspositionTable struct {
	buckets []ttBucket
	mask    uint64
	sizeMB  int
	gen     uint8
}

func NewTranspositionTable(sizeMB int) *TranspositionTable {
	tt := &TranspositionTable{}
	tt.Resize(sizeMB)
	return tt
}

func (tt *TranspositionTable) Resize(sizeMB int) {
	if sizeMB < 1 {
		sizeMB = 1
	}
	if sizeMB > 4096 {
		sizeMB = 4096
	}
	if tt.sizeMB == sizeMB && len(tt.buckets) > 0 {
		return
	}
	targetBytes := uint64(sizeMB) * 1024 * 1024
	rawBuckets := targetBytes / 64
	pow2 := uint64(1)
	for (pow2 << 1) <= rawBuckets {
		pow2 <<= 1
	}
	if pow2 < 1024 {
		pow2 = 1024
	}
	tt.buckets = nil
	runtime.GC()
	tt.buckets = make([]ttBucket, pow2)
	tt.mask = pow2 - 1
	tt.sizeMB = sizeMB
	tt.gen = 1
}

func (tt *TranspositionTable) Clear(workers int) {
	if len(tt.buckets) == 0 {
		return
	}
	if workers < 1 {
		workers = 1
	}
	n := len(tt.buckets)
	if workers == 1 || n < 32768 {
		clear(tt.buckets)
	} else {
		var wg sync.WaitGroup
		chunk := (n + workers - 1) / workers
		for w := 0; w < workers; w++ {
			start := w * chunk
			if start >= n {
				break
			}
			end := start + chunk
			if end > n {
				end = n
			}
			wg.Add(1)
			go func(s, e int) {
				defer wg.Done()
				clear(tt.buckets[s:e])
			}(start, end)
		}
		wg.Wait()
	}
	tt.gen = 1
}

func (tt *TranspositionTable) NewSearch() {
	tt.gen = (tt.gen + 1) & 0x1F
}

func (tt *TranspositionTable) Prefetch(hash uint64) {
	prefetchT0(unsafe.Pointer(&tt.buckets[hash&tt.mask]))
}

// fg byte layout: bits 0..1 = bound (0..3), bit 2 = ttPV (0..1), bits 3..7 = gen (0..31).
func packTTData(move Move, score int16, staticEval int16, depth int8, bound uint8, pv bool, gen uint8) uint64 {
	pvBit := uint8(0)
	if pv {
		pvBit = 4
	}
	fg := uint64(((gen & 0x1F) << 3) | pvBit | (bound & 0x3))
	return uint64(move) |
		(uint64(uint16(score)) << 16) |
		(uint64(uint16(staticEval)) << 32) |
		(uint64(uint8(depth)) << 48) |
		(fg << 56)
}

func unpackTTData(d uint64) (move Move, score int16, staticEval int16, depth int8, bound uint8, pv bool, gen uint8) {
	move = Move(d & 0xFFFF)
	score = int16(uint16((d >> 16) & 0xFFFF))
	staticEval = int16(uint16((d >> 32) & 0xFFFF))
	depth = int8(uint8((d >> 48) & 0xFF))
	fg := uint8((d >> 56) & 0xFF)
	bound = fg & 0x3
	pv = (fg & 0x4) != 0
	gen = fg >> 3
	return
}

func scoreToTT(score int, ply int) int16 {
	if score >= ScoreMateMax {
		return int16(score + ply)
	}
	if score <= -ScoreMateMax {
		return int16(score - ply)
	}
	return int16(score)
}

func scoreFromTT(score int16, ply int) int {
	s := int(score)
	if s >= ScoreMateMax {
		return s - ply
	}
	if s <= -ScoreMateMax {
		return s + ply
	}
	return s
}

func (tt *TranspositionTable) Probe(hash uint64, ply int) (hit bool, move Move, score int, staticEval int, depth int, bound uint8) {
	hit, move, score, staticEval, depth, bound, _ = tt.ProbeFull(hash, ply)
	return
}

func (tt *TranspositionTable) ProbeFull(hash uint64, ply int) (hit bool, move Move, score int, staticEval int, depth int, bound uint8, pv bool) {
	b := &tt.buckets[hash&tt.mask]
	for i := 0; i < 4; i++ {
		d := ttLoadU64(&b.slots[i].data)
		k := ttLoadU64(&b.slots[i].keyXor)
		if (k^d) == hash && d != 0 {
			m, sc, ev, dp, bd, isPV, _ := unpackTTData(d)
			return true, m, scoreFromTT(sc, ply), int(ev), int(dp), bd, isPV
		}
	}
	return false, NoMove, ScoreNone, ScoreNone, -2, BoundNone, false
}

func (tt *TranspositionTable) Store(hash uint64, move Move, score int, staticEval int, depth int, bound uint8, ply int) {
	tt.StoreFull(hash, move, score, staticEval, depth, bound, false, ply)
}

func (tt *TranspositionTable) StoreFull(hash uint64, move Move, score int, staticEval int, depth int, bound uint8, pv bool, ply int) {
	b := &tt.buckets[hash&tt.mask]
	curGen := tt.gen

	replaceIdx := 0
	worstVal := 1 << 30

	for i := 0; i < 4; i++ {
		d := ttLoadU64(&b.slots[i].data)
		k := ttLoadU64(&b.slots[i].keyXor)
		if d == 0 {
			replaceIdx = i
			break
		}
		if (k ^ d) == hash {
			oldMove, _, oldEval, oldDepth, oldBound, oldPV, oldGen := unpackTTData(d)
			if move == NoMove {
				move = oldMove
			}
			if staticEval == ScoreNone {
				staticEval = int(oldEval)
			}
			if oldGen == curGen {
				pv = pv || oldPV
			}
			// Do not clobber a much deeper same-gen entry unless we have an exact bound or new generation.
			if bound != BoundExact && oldGen == curGen && int(oldDepth) > depth+3 && (oldBound == BoundExact || depth < 0) {
				return
			}
			replaceIdx = i
			break
		}
		_, _, _, oldDepth, oldBound, oldPV, oldGen := unpackTTData(d)
		age := int((curGen - oldGen) & 0x1F)
		val := int(oldDepth) - age*4
		if oldPV {
			val += 2
		}
		if oldBound == BoundExact {
			val += 1
		}
		if val < worstVal {
			worstVal = val
			replaceIdx = i
		}
	}

	if depth < -1 {
		depth = -1
	} else if depth > 125 {
		depth = 125
	}
	ev16 := int16(ScoreNone)
	if staticEval != ScoreNone {
		ev16 = int16(staticEval)
	}
	sc16 := scoreToTT(score, ply)
	newData := packTTData(move, sc16, ev16, int8(depth), bound, pv, curGen)
	ttStoreU64(&b.slots[replaceIdx].data, newData)
	ttStoreU64(&b.slots[replaceIdx].keyXor, hash^newData)
}

func (tt *TranspositionTable) Hashfull() int {
	if len(tt.buckets) < 250 {
		return 0
	}
	used := 0
	curGen := tt.gen
	for i := 0; i < 250; i++ {
		for s := 0; s < 4; s++ {
			d := ttLoadU64(&tt.buckets[i].slots[s].data)
			if d != 0 {
				_, _, _, _, _, _, g := unpackTTData(d)
				if g == curGen {
					used++
				}
			}
		}
	}
	return used // out of 1000 slots = permille
}

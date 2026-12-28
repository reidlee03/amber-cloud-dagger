//go:build race || !amd64

package main

import "sync/atomic"

func ttLoadU64(p *uint64) uint64 {
	return atomic.LoadUint64(p)
}

func ttStoreU64(p *uint64, v uint64) {
	atomic.StoreUint64(p, v)
}

//go:build !race && amd64

package main

// On x86-64, aligned 64-bit loads/stores are architecturally atomic without LOCK/XCHG barriers.
// Hyatt XOR verification (keyXor ^ data == hash) catches any concurrent slot tearing.
func ttLoadU64(p *uint64) uint64 {
	return *p
}

func ttStoreU64(p *uint64, v uint64) {
	*p = v
}

//go:build amd64

package main

import "unsafe"

//go:noescape
func nnueAccAddAVX2(dst, addW *int16)

//go:noescape
func nnueAccAddSubAVX2(dst, src, addW, subW *int16)

//go:noescape
func nnueAccAddSub2AVX2(dst, src, addW, subW1, subW2 *int16)

//go:noescape
func nnueForwardAVX2(accSTM, accNSTM, wSTM, wNSTM *int16, qaVec *int16) int32

//go:noescape
func nnueAccAdd512AVX2(dst, addW *int16)

//go:noescape
func nnueAccAddSub512AVX2(dst, src, addW, subW *int16)

//go:noescape
func nnueAccAddSub2512AVX2(dst, src, addW, subW1, subW2 *int16)

//go:noescape
func nnueAccApplyDiff512AVX2(dst, w1Base *int16, addIdx *uint16, nAdd int, subIdx *uint16, nSub int)

//go:noescape
func yjn5ThrForward64AVX2(wBase, bThr, wOut *int16, idxs *uint16, n int, qaVec *int16) int32

//go:noescape
func nnueForward512AVX2(accSTM, accNSTM, wSTM, wNSTM *int16, qaVec *int16) int32

// 1024-wide YJN2 uses two 512-wide AVX2 passes over the same 16-entry QA vector.
// This keeps the proven assembly kernels unchanged while supporting wider YJN2 nets.
func nnueAccAdd1024AVX2(dst, addW *int16) {
	const off = 512 * 2
	nnueAccAdd512AVX2(dst, addW)
	nnueAccAdd512AVX2((*int16)(unsafe.Add(unsafe.Pointer(dst), off)), (*int16)(unsafe.Add(unsafe.Pointer(addW), off)))
}

func nnueAccAddSub1024AVX2(dst, src, addW, subW *int16) {
	const off = 512 * 2
	nnueAccAddSub512AVX2(dst, src, addW, subW)
	nnueAccAddSub512AVX2(
		(*int16)(unsafe.Add(unsafe.Pointer(dst), off)),
		(*int16)(unsafe.Add(unsafe.Pointer(src), off)),
		(*int16)(unsafe.Add(unsafe.Pointer(addW), off)),
		(*int16)(unsafe.Add(unsafe.Pointer(subW), off)),
	)
}

func nnueAccAddSub21024AVX2(dst, src, addW, subW1, subW2 *int16) {
	const off = 512 * 2
	nnueAccAddSub2512AVX2(dst, src, addW, subW1, subW2)
	nnueAccAddSub2512AVX2(
		(*int16)(unsafe.Add(unsafe.Pointer(dst), off)),
		(*int16)(unsafe.Add(unsafe.Pointer(src), off)),
		(*int16)(unsafe.Add(unsafe.Pointer(addW), off)),
		(*int16)(unsafe.Add(unsafe.Pointer(subW1), off)),
		(*int16)(unsafe.Add(unsafe.Pointer(subW2), off)),
	)
}

func nnueForward1024AVX2(accSTM, accNSTM, wSTM, wNSTM *int16, qaVec *int16) int32 {
	const off = 512 * 2
	return nnueForward512AVX2(accSTM, accNSTM, wSTM, wNSTM, qaVec) +
		nnueForward512AVX2(
			(*int16)(unsafe.Add(unsafe.Pointer(accSTM), off)),
			(*int16)(unsafe.Add(unsafe.Pointer(accNSTM), off)),
			(*int16)(unsafe.Add(unsafe.Pointer(wSTM), off)),
			(*int16)(unsafe.Add(unsafe.Pointer(wNSTM), off)),
			qaVec,
		)
}

// 768-wide YJN2 dedicated single-call AVX2 assembly kernels.
//go:noescape
func nnueAccAddSub768AVX2(dst, src, addW, subW *int16)

//go:noescape
func nnueAccAddSub2768AVX2(dst, src, addW, subW1, subW2 *int16)

//go:noescape
func nnueAccApplyDiff768AVX2(dst, w1Base *int16, addIdx *uint16, nAdd int, subIdx *uint16, nSub int)

//go:noescape
func nnueForward768AVX2(accSTM, accNSTM, wSTM, wNSTM *int16, qaVec *int16) int32

func nnueAccAdd768AVX2(dst, addW *int16) {
	const off = 512 * 2
	nnueAccAdd512AVX2(dst, addW)
	nnueAccAddAVX2((*int16)(unsafe.Add(unsafe.Pointer(dst), off)), (*int16)(unsafe.Add(unsafe.Pointer(addW), off)))
}

//go:noescape
func nnuePairwise512AVX2(accSTM, accNSTM *int16, dstU8 *uint8, maxVec *int16)

//go:noescape
func nnueYJN3L1AVX2(ftU8 *uint8, l1W *int8, l1B *int32, outI32 *int32, onesVec *int16)

//go:noescape
func nnueYJN3L2AVX2(h1U8 *uint8, l2W *int8, l2B *int32, outI32 *int32, onesVec *int16)

//go:noescape
func nnueDot32U8I8AVX2(inU8 *uint8, wI8 *int8, onesVec *int16) int32

//go:noescape
func prefetchT0(addr unsafe.Pointer)

const nnueUseAVX2 = true

//go:build !amd64

package main

import "unsafe"

func nnueAccAddAVX2(dst, addW *int16)                                  {}
func nnueAccAddSubAVX2(dst, src, addW, subW *int16)                      {}
func nnueAccAddSub2AVX2(dst, src, addW, subW1, subW2 *int16)             {}
func nnueForwardAVX2(accSTM, accNSTM, wSTM, wNSTM, qa *int16) int32      { return 0 }
func nnueAccAdd512AVX2(dst, addW *int16)                               {}
func nnueAccAddSub512AVX2(dst, src, addW, subW *int16)                   {}
func nnueAccAddSub2512AVX2(dst, src, addW, subW1, subW2 *int16)          {}
func nnueAccApplyDiff512AVX2(dst, w1Base *int16, addIdx *uint16, nAdd int, subIdx *uint16, nSub int) {
}
func yjn5ThrForward64AVX2(wBase, bThr, wOut *int16, idxs *uint16, n int, qaVec *int16) int32 {
	return 0
}
func nnueForward512AVX2(accSTM, accNSTM, wSTM, wNSTM, qa *int16) int32              { return 0 }
func nnueAccAdd1024AVX2(dst, addW *int16)                                            {}
func nnueAccAddSub1024AVX2(dst, src, addW, subW *int16)                              {}
func nnueAccAddSub21024AVX2(dst, src, addW, subW1, subW2 *int16)                     {}
func nnueForward1024AVX2(accSTM, accNSTM, wSTM, wNSTM, qa *int16) int32              { return 0 }
func nnueAccAdd768AVX2(dst, addW *int16)                                             {}
func nnueAccAddSub768AVX2(dst, src, addW, subW *int16)                               {}
func nnueAccAddSub2768AVX2(dst, src, addW, subW1, subW2 *int16)                      {}
func nnueAccApplyDiff768AVX2(dst, w1Base *int16, addIdx *uint16, nAdd int, subIdx *uint16, nSub int) {
}
func nnueForward768AVX2(accSTM, accNSTM, wSTM, wNSTM, qa *int16) int32 { return 0 }
func nnuePairwise512AVX2(accSTM, accNSTM *int16, dstU8 *uint8, maxVec *int16)        {}
func nnueYJN3L1AVX2(ftU8 *uint8, l1W *int8, l1B *int32, outI32 *int32, ones *int16)  {}
func nnueYJN3L2AVX2(h1U8 *uint8, l2W *int8, l2B *int32, outI32 *int32, ones *int16)  {}
func nnueDot32U8I8AVX2(inU8 *uint8, wI8 *int8, ones *int16) int32                    { return 0 }
func prefetchT0(addr unsafe.Pointer)                                                 {}

const nnueUseAVX2 = false

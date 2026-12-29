//go:build amd64

#include "textflag.h"

// func nnueAccAddAVX2(dst, addW *int16)
// Adds 256 int16 values (512 bytes = 16 YMM registers) in-place: dst[i] += addW[i].
TEXT ·nnueAccAddAVX2(SB), NOSPLIT, $0-16
	MOVQ dst+0(FP), DI
	MOVQ addW+8(FP), SI
	MOVQ $4, AX

loop_add:
	VMOVDQU 0(DI), Y0
	VMOVDQU 32(DI), Y1
	VMOVDQU 64(DI), Y2
	VMOVDQU 96(DI), Y3

	VPADDW 0(SI), Y0, Y0
	VPADDW 32(SI), Y1, Y1
	VPADDW 64(SI), Y2, Y2
	VPADDW 96(SI), Y3, Y3

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)

	ADDQ $128, DI
	ADDQ $128, SI
	DECQ AX
	JNZ  loop_add

	VZEROUPPER
	RET

// func nnueAccAddSubAVX2(dst, src, addW, subW *int16)
// Quiet move fused update (256 int16): dst[i] = src[i] + addW[i] - subW[i].
TEXT ·nnueAccAddSubAVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ addW+16(FP), DX
	MOVQ subW+24(FP), CX
	MOVQ $4, AX

loop_addsub:
	VMOVDQU 0(SI), Y0
	VMOVDQU 32(SI), Y1
	VMOVDQU 64(SI), Y2
	VMOVDQU 96(SI), Y3

	VPADDW 0(DX), Y0, Y0
	VPADDW 32(DX), Y1, Y1
	VPADDW 64(DX), Y2, Y2
	VPADDW 96(DX), Y3, Y3

	VPSUBW 0(CX), Y0, Y0
	VPSUBW 32(CX), Y1, Y1
	VPSUBW 64(CX), Y2, Y2
	VPSUBW 96(CX), Y3, Y3

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)

	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, DX
	ADDQ $128, CX
	DECQ AX
	JNZ  loop_addsub

	VZEROUPPER
	RET

// func nnueAccAddSub2AVX2(dst, src, addW, subW1, subW2 *int16)
// Capture move fused update (256 int16): dst[i] = src[i] + addW[i] - subW1[i] - subW2[i].
TEXT ·nnueAccAddSub2AVX2(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ addW+16(FP), DX
	MOVQ subW1+24(FP), CX
	MOVQ subW2+32(FP), R8
	MOVQ $4, AX

loop_addsub2:
	VMOVDQU 0(SI), Y0
	VMOVDQU 32(SI), Y1
	VMOVDQU 64(SI), Y2
	VMOVDQU 96(SI), Y3

	VPADDW 0(DX), Y0, Y0
	VPADDW 32(DX), Y1, Y1
	VPADDW 64(DX), Y2, Y2
	VPADDW 96(DX), Y3, Y3

	VPSUBW 0(CX), Y0, Y0
	VPSUBW 32(CX), Y1, Y1
	VPSUBW 64(CX), Y2, Y2
	VPSUBW 96(CX), Y3, Y3

	VPSUBW 0(R8), Y0, Y0
	VPSUBW 32(R8), Y1, Y1
	VPSUBW 64(R8), Y2, Y2
	VPSUBW 96(R8), Y3, Y3

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)

	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, DX
	ADDQ $128, CX
	ADDQ $128, R8
	DECQ AX
	JNZ  loop_addsub2

	VZEROUPPER
	RET

// func nnueForwardAVX2(accSTM, accNSTM, wSTM, wNSTM *int16, qaVec *int16) int32
// Computes sum_{i=0..255} clamp(accSTM[i], 0, 181)^2 * wSTM[i]
//        + sum_{i=0..255} clamp(accNSTM[i], 0, 181)^2 * wNSTM[i]
// using overflow-free AVX2 VPMULLW + VPMADDWD.
TEXT ·nnueForwardAVX2(SB), NOSPLIT, $0-44
	MOVQ accSTM+0(FP), SI
	MOVQ accNSTM+8(FP), DI
	MOVQ wSTM+16(FP), DX
	MOVQ wNSTM+24(FP), CX
	MOVQ qaVec+32(FP), R8

	VPXOR   Y6, Y6, Y6         // Y6 = [0, 0, ..., 0]
	VMOVDQU 0(R8), Y7          // Y7 = [181, 181, ..., 181]
	VPXOR   Y8, Y8, Y8         // int32 sum accumulator 0
	VPXOR   Y9, Y9, Y9         // int32 sum accumulator 1

	MOVQ $8, AX                // 8 * 32 int16s (2 YMM per perspective) = 256 int16s

loop_fwd:
	// STM chunk 0 & 1
	VMOVDQU 0(SI), Y0
	VMOVDQU 32(SI), Y1
	VPMAXSW Y6, Y0, Y0
	VPMAXSW Y6, Y1, Y1
	VPMINSW Y7, Y0, Y0
	VPMINSW Y7, Y1, Y1
	VPMULLW 0(DX), Y0, Y2
	VPMULLW 32(DX), Y1, Y3
	VPMADDWD Y2, Y0, Y0
	VPMADDWD Y3, Y1, Y1
	VPADDD  Y0, Y8, Y8
	VPADDD  Y1, Y9, Y9

	// NSTM chunk 0 & 1
	VMOVDQU 0(DI), Y0
	VMOVDQU 32(DI), Y1
	VPMAXSW Y6, Y0, Y0
	VPMAXSW Y6, Y1, Y1
	VPMINSW Y7, Y0, Y0
	VPMINSW Y7, Y1, Y1
	VPMULLW 0(CX), Y0, Y2
	VPMULLW 32(CX), Y1, Y3
	VPMADDWD Y2, Y0, Y0
	VPMADDWD Y3, Y1, Y1
	VPADDD  Y0, Y8, Y8
	VPADDD  Y1, Y9, Y9

	ADDQ $64, SI
	ADDQ $64, DI
	ADDQ $64, DX
	ADDQ $64, CX
	DECQ AX
	JNZ  loop_fwd

	VPADDD       Y9, Y8, Y8
	VEXTRACTI128 $1, Y8, X0
	VPADDD       X0, X8, X8
	VPSHUFD      $0x4E, X8, X0
	VPADDD       X0, X8, X8
	VPSHUFD      $0xB1, X8, X0
	VPADDD       X0, X8, X8
	VMOVD        X8, AX

	VZEROUPPER
	MOVL AX, ret+40(FP)
	RET

// func prefetchT0(addr unsafe.Pointer)
TEXT ·prefetchT0(SB), NOSPLIT, $0-8
	MOVQ addr+0(FP), AX
	PREFETCHT0 (AX)
	RET

// func yjn5ThrForward64AVX2(wBase, bThr, wOut *int16, idxs *uint16, n int, qaVec *int16) int32
// Single-call fused L2-resident 64-wide threat tower (stride = 128B = idx << 7):
// loads bThr[0..63] into Y0..Y3, adds all n threat rows in registers, runs SCReLU*wOut, returns int32.
TEXT ·yjn5ThrForward64AVX2(SB), NOSPLIT, $0-52
	MOVQ wBase+0(FP), SI
	MOVQ bThr+8(FP), R8
	MOVQ wOut+16(FP), DX
	MOVQ idxs+24(FP), R11
	MOVQ n+32(FP), CX
	MOVQ qaVec+40(FP), R9

	VMOVDQU 0(R8), Y0
	VMOVDQU 32(R8), Y1
	VMOVDQU 64(R8), Y2
	VMOVDQU 96(R8), Y3

	TESTQ CX, CX
	JZ    t64_screlu
t64_add_loop:
	MOVWQZX (R11), R10
	SHLQ    $7, R10
	ADDQ    SI, R10
	VPADDW  0(R10), Y0, Y0
	VPADDW  32(R10), Y1, Y1
	VPADDW  64(R10), Y2, Y2
	VPADDW  96(R10), Y3, Y3
	ADDQ    $2, R11
	DECQ    CX
	JNZ     t64_add_loop

t64_screlu:
	VPXOR    Y6, Y6, Y6
	VMOVDQU  0(R9), Y7
	VPMAXSW  Y6, Y0, Y0
	VPMAXSW  Y6, Y1, Y1
	VPMAXSW  Y6, Y2, Y2
	VPMAXSW  Y6, Y3, Y3
	VPMINSW  Y7, Y0, Y0
	VPMINSW  Y7, Y1, Y1
	VPMINSW  Y7, Y2, Y2
	VPMINSW  Y7, Y3, Y3

	VPMULLW  0(DX), Y0, Y4
	VPMULLW  32(DX), Y1, Y5
	VPMADDWD Y4, Y0, Y0
	VPMADDWD Y5, Y1, Y1
	VPADDD   Y1, Y0, Y8

	VPMULLW  64(DX), Y2, Y4
	VPMULLW  96(DX), Y3, Y5
	VPMADDWD Y4, Y2, Y2
	VPMADDWD Y5, Y3, Y3
	VPADDD   Y3, Y2, Y9

	VPADDD       Y9, Y8, Y8
	VEXTRACTI128 $1, Y8, X0
	VPADDD       X0, X8, X8
	VPSHUFD      $0x4E, X8, X0
	VPADDD       X0, X8, X8
	VPSHUFD      $0xB1, X8, X0
	VPADDD       X0, X8, X8
	VMOVD        X8, AX

	VZEROUPPER
	MOVL AX, ret+48(FP)
	RET

// func nnueAccAdd512AVX2(dst, addW *int16)
// Adds 512 int16 values (1024 bytes = 8 * 128 bytes) in-place: dst[i] += addW[i].
TEXT ·nnueAccAdd512AVX2(SB), NOSPLIT, $0-16
	MOVQ dst+0(FP), DI
	MOVQ addW+8(FP), SI
	MOVQ $8, AX

loop_add512:
	VMOVDQU 0(DI), Y0
	VMOVDQU 32(DI), Y1
	VMOVDQU 64(DI), Y2
	VMOVDQU 96(DI), Y3

	VPADDW 0(SI), Y0, Y0
	VPADDW 32(SI), Y1, Y1
	VPADDW 64(SI), Y2, Y2
	VPADDW 96(SI), Y3, Y3

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)

	ADDQ $128, DI
	ADDQ $128, SI
	DECQ AX
	JNZ  loop_add512

	VZEROUPPER
	RET

// func nnueAccAddSub512AVX2(dst, src, addW, subW *int16)
// Quiet move fused update (512 int16): dst[i] = src[i] + addW[i] - subW[i].
TEXT ·nnueAccAddSub512AVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ addW+16(FP), DX
	MOVQ subW+24(FP), CX
	MOVQ $8, AX

loop_addsub512:
	VMOVDQU 0(SI), Y0
	VMOVDQU 32(SI), Y1
	VMOVDQU 64(SI), Y2
	VMOVDQU 96(SI), Y3

	VPADDW 0(DX), Y0, Y0
	VPADDW 32(DX), Y1, Y1
	VPADDW 64(DX), Y2, Y2
	VPADDW 96(DX), Y3, Y3

	VPSUBW 0(CX), Y0, Y0
	VPSUBW 32(CX), Y1, Y1
	VPSUBW 64(CX), Y2, Y2
	VPSUBW 96(CX), Y3, Y3

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)

	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, DX
	ADDQ $128, CX
	DECQ AX
	JNZ  loop_addsub512

	VZEROUPPER
	RET

// func nnueAccAddSub2512AVX2(dst, src, addW, subW1, subW2 *int16)
// Capture move fused update (512 int16): dst[i] = src[i] + addW[i] - subW1[i] - subW2[i].
TEXT ·nnueAccAddSub2512AVX2(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ addW+16(FP), DX
	MOVQ subW1+24(FP), CX
	MOVQ subW2+32(FP), R8
	MOVQ $8, AX

loop_addsub2512:
	VMOVDQU 0(SI), Y0
	VMOVDQU 32(SI), Y1
	VMOVDQU 64(SI), Y2
	VMOVDQU 96(SI), Y3

	VPADDW 0(DX), Y0, Y0
	VPADDW 32(DX), Y1, Y1
	VPADDW 64(DX), Y2, Y2
	VPADDW 96(DX), Y3, Y3

	VPSUBW 0(CX), Y0, Y0
	VPSUBW 32(CX), Y1, Y1
	VPSUBW 64(CX), Y2, Y2
	VPSUBW 96(CX), Y3, Y3

	VPSUBW 0(R8), Y0, Y0
	VPSUBW 32(R8), Y1, Y1
	VPSUBW 64(R8), Y2, Y2
	VPSUBW 96(R8), Y3, Y3

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)

	ADDQ $128, DI
	ADDQ $128, SI
	ADDQ $128, DX
	ADDQ $128, CX
	ADDQ $128, R8
	DECQ AX
	JNZ  loop_addsub2512

	VZEROUPPER
	RET

// func nnueAccApplyDiff512AVX2(dst, w1Base *int16, addIdx *uint16, nAdd int, subIdx *uint16, nSub int)
// 16-YMM register-tiled 2-pass diff update for NNUEMaxHidden==512 (stride = 1024 bytes = idx << 10).
// Loads dst once per half, applies all additions & subtractions in registers, stores dst once.
TEXT ·nnueAccApplyDiff512AVX2(SB), NOSPLIT, $0-48
	MOVQ dst+0(FP), DI
	MOVQ w1Base+8(FP), SI
	MOVQ addIdx+16(FP), DX
	MOVQ nAdd+24(FP), CX
	MOVQ subIdx+32(FP), R8
	MOVQ nSub+40(FP), R9

	// --- Pass 0: elements 0..255 (bytes 0..511) ---
	VMOVDQU 0(DI), Y0
	VMOVDQU 32(DI), Y1
	VMOVDQU 64(DI), Y2
	VMOVDQU 96(DI), Y3
	VMOVDQU 128(DI), Y4
	VMOVDQU 160(DI), Y5
	VMOVDQU 192(DI), Y6
	VMOVDQU 224(DI), Y7
	VMOVDQU 256(DI), Y8
	VMOVDQU 288(DI), Y9
	VMOVDQU 320(DI), Y10
	VMOVDQU 352(DI), Y11
	VMOVDQU 384(DI), Y12
	VMOVDQU 416(DI), Y13
	VMOVDQU 448(DI), Y14
	VMOVDQU 480(DI), Y15

	TESTQ CX, CX
	JZ    p0_sub_init
	MOVQ  DX, R11
	MOVQ  CX, R12
p0_add_loop:
	MOVWQZX (R11), R10
	SHLQ    $10, R10
	ADDQ    SI, R10
	VPADDW  0(R10), Y0, Y0
	VPADDW  32(R10), Y1, Y1
	VPADDW  64(R10), Y2, Y2
	VPADDW  96(R10), Y3, Y3
	VPADDW  128(R10), Y4, Y4
	VPADDW  160(R10), Y5, Y5
	VPADDW  192(R10), Y6, Y6
	VPADDW  224(R10), Y7, Y7
	VPADDW  256(R10), Y8, Y8
	VPADDW  288(R10), Y9, Y9
	VPADDW  320(R10), Y10, Y10
	VPADDW  352(R10), Y11, Y11
	VPADDW  384(R10), Y12, Y12
	VPADDW  416(R10), Y13, Y13
	VPADDW  448(R10), Y14, Y14
	VPADDW  480(R10), Y15, Y15
	ADDQ    $2, R11
	DECQ    R12
	JNZ     p0_add_loop

p0_sub_init:
	TESTQ R9, R9
	JZ    p0_store
	MOVQ  R8, R11
	MOVQ  R9, R12
p0_sub_loop:
	MOVWQZX (R11), R10
	SHLQ    $10, R10
	ADDQ    SI, R10
	VPSUBW  0(R10), Y0, Y0
	VPSUBW  32(R10), Y1, Y1
	VPSUBW  64(R10), Y2, Y2
	VPSUBW  96(R10), Y3, Y3
	VPSUBW  128(R10), Y4, Y4
	VPSUBW  160(R10), Y5, Y5
	VPSUBW  192(R10), Y6, Y6
	VPSUBW  224(R10), Y7, Y7
	VPSUBW  256(R10), Y8, Y8
	VPSUBW  288(R10), Y9, Y9
	VPSUBW  320(R10), Y10, Y10
	VPSUBW  352(R10), Y11, Y11
	VPSUBW  384(R10), Y12, Y12
	VPSUBW  416(R10), Y13, Y13
	VPSUBW  448(R10), Y14, Y14
	VPSUBW  480(R10), Y15, Y15
	ADDQ    $2, R11
	DECQ    R12
	JNZ     p0_sub_loop

p0_store:
	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)
	VMOVDQU Y4, 128(DI)
	VMOVDQU Y5, 160(DI)
	VMOVDQU Y6, 192(DI)
	VMOVDQU Y7, 224(DI)
	VMOVDQU Y8, 256(DI)
	VMOVDQU Y9, 288(DI)
	VMOVDQU Y10, 320(DI)
	VMOVDQU Y11, 352(DI)
	VMOVDQU Y12, 384(DI)
	VMOVDQU Y13, 416(DI)
	VMOVDQU Y14, 448(DI)
	VMOVDQU Y15, 480(DI)

	// --- Pass 1: elements 256..511 (bytes 512..1023) ---
	ADDQ    $512, DI
	ADDQ    $512, SI
	VMOVDQU 0(DI), Y0
	VMOVDQU 32(DI), Y1
	VMOVDQU 64(DI), Y2
	VMOVDQU 96(DI), Y3
	VMOVDQU 128(DI), Y4
	VMOVDQU 160(DI), Y5
	VMOVDQU 192(DI), Y6
	VMOVDQU 224(DI), Y7
	VMOVDQU 256(DI), Y8
	VMOVDQU 288(DI), Y9
	VMOVDQU 320(DI), Y10
	VMOVDQU 352(DI), Y11
	VMOVDQU 384(DI), Y12
	VMOVDQU 416(DI), Y13
	VMOVDQU 448(DI), Y14
	VMOVDQU 480(DI), Y15

	TESTQ CX, CX
	JZ    p1_sub_init
	MOVQ  DX, R11
	MOVQ  CX, R12
p1_add_loop:
	MOVWQZX (R11), R10
	SHLQ    $10, R10
	ADDQ    SI, R10
	VPADDW  0(R10), Y0, Y0
	VPADDW  32(R10), Y1, Y1
	VPADDW  64(R10), Y2, Y2
	VPADDW  96(R10), Y3, Y3
	VPADDW  128(R10), Y4, Y4
	VPADDW  160(R10), Y5, Y5
	VPADDW  192(R10), Y6, Y6
	VPADDW  224(R10), Y7, Y7
	VPADDW  256(R10), Y8, Y8
	VPADDW  288(R10), Y9, Y9
	VPADDW  320(R10), Y10, Y10
	VPADDW  352(R10), Y11, Y11
	VPADDW  384(R10), Y12, Y12
	VPADDW  416(R10), Y13, Y13
	VPADDW  448(R10), Y14, Y14
	VPADDW  480(R10), Y15, Y15
	ADDQ    $2, R11
	DECQ    R12
	JNZ     p1_add_loop

p1_sub_init:
	TESTQ R9, R9
	JZ    p1_store
	MOVQ  R8, R11
	MOVQ  R9, R12
p1_sub_loop:
	MOVWQZX (R11), R10
	SHLQ    $10, R10
	ADDQ    SI, R10
	VPSUBW  0(R10), Y0, Y0
	VPSUBW  32(R10), Y1, Y1
	VPSUBW  64(R10), Y2, Y2
	VPSUBW  96(R10), Y3, Y3
	VPSUBW  128(R10), Y4, Y4
	VPSUBW  160(R10), Y5, Y5
	VPSUBW  192(R10), Y6, Y6
	VPSUBW  224(R10), Y7, Y7
	VPSUBW  256(R10), Y8, Y8
	VPSUBW  288(R10), Y9, Y9
	VPSUBW  320(R10), Y10, Y10
	VPSUBW  352(R10), Y11, Y11
	VPSUBW  384(R10), Y12, Y12
	VPSUBW  416(R10), Y13, Y13
	VPSUBW  448(R10), Y14, Y14
	VPSUBW  480(R10), Y15, Y15
	ADDQ    $2, R11
	DECQ    R12
	JNZ     p1_sub_loop

p1_store:
	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)
	VMOVDQU Y4, 128(DI)
	VMOVDQU Y5, 160(DI)
	VMOVDQU Y6, 192(DI)
	VMOVDQU Y7, 224(DI)
	VMOVDQU Y8, 256(DI)
	VMOVDQU Y9, 288(DI)
	VMOVDQU Y10, 320(DI)
	VMOVDQU Y11, 352(DI)
	VMOVDQU Y12, 384(DI)
	VMOVDQU Y13, 416(DI)
	VMOVDQU Y14, 448(DI)
	VMOVDQU Y15, 480(DI)

	VZEROUPPER
	RET

// func nnueForward512AVX2(accSTM, accNSTM, wSTM, wNSTM *int16, qaVec *int16) int32
// 4-accumulator unrolled SCReLU dot product: 8 iterations * 64 int16s = 512 int16s per perspective.
TEXT ·nnueForward512AVX2(SB), NOSPLIT, $0-44
	MOVQ accSTM+0(FP), SI
	MOVQ accNSTM+8(FP), DI
	MOVQ wSTM+16(FP), DX
	MOVQ wNSTM+24(FP), CX
	MOVQ qaVec+32(FP), R8

	VPXOR   Y6, Y6, Y6
	VMOVDQU 0(R8), Y7
	VPXOR   Y8, Y8, Y8
	VPXOR   Y9, Y9, Y9
	VPXOR   Y10, Y10, Y10
	VPXOR   Y11, Y11, Y11

	MOVQ $8, AX                // 8 * 64 int16s (128 bytes) = 512 int16s per perspective

loop_fwd512:
	// STM 0..63
	VMOVDQU  0(SI), Y0
	VMOVDQU  32(SI), Y1
	VMOVDQU  64(SI), Y4
	VMOVDQU  96(SI), Y5
	VPMAXSW  Y6, Y0, Y0
	VPMAXSW  Y6, Y1, Y1
	VPMAXSW  Y6, Y4, Y4
	VPMAXSW  Y6, Y5, Y5
	VPMINSW  Y7, Y0, Y0
	VPMINSW  Y7, Y1, Y1
	VPMINSW  Y7, Y4, Y4
	VPMINSW  Y7, Y5, Y5
	VPMULLW  0(DX), Y0, Y2
	VPMULLW  32(DX), Y1, Y3
	VPMADDWD Y2, Y0, Y0
	VPMADDWD Y3, Y1, Y1
	VPADDD   Y0, Y8, Y8
	VPADDD   Y1, Y9, Y9
	VPMULLW  64(DX), Y4, Y2
	VPMULLW  96(DX), Y5, Y3
	VPMADDWD Y2, Y4, Y4
	VPMADDWD Y3, Y5, Y5
	VPADDD   Y4, Y10, Y10
	VPADDD   Y5, Y11, Y11

	// NSTM 0..63
	VMOVDQU  0(DI), Y0
	VMOVDQU  32(DI), Y1
	VMOVDQU  64(DI), Y4
	VMOVDQU  96(DI), Y5
	VPMAXSW  Y6, Y0, Y0
	VPMAXSW  Y6, Y1, Y1
	VPMAXSW  Y6, Y4, Y4
	VPMAXSW  Y6, Y5, Y5
	VPMINSW  Y7, Y0, Y0
	VPMINSW  Y7, Y1, Y1
	VPMINSW  Y7, Y4, Y4
	VPMINSW  Y7, Y5, Y5
	VPMULLW  0(CX), Y0, Y2
	VPMULLW  32(CX), Y1, Y3
	VPMADDWD Y2, Y0, Y0
	VPMADDWD Y3, Y1, Y1
	VPADDD   Y0, Y8, Y8
	VPADDD   Y1, Y9, Y9
	VPMULLW  64(CX), Y4, Y2
	VPMULLW  96(CX), Y5, Y3
	VPMADDWD Y2, Y4, Y4
	VPMADDWD Y3, Y5, Y5
	VPADDD   Y4, Y10, Y10
	VPADDD   Y5, Y11, Y11

	ADDQ $128, SI
	ADDQ $128, DI
	ADDQ $128, DX
	ADDQ $128, CX
	DECQ AX
	JNZ  loop_fwd512

	VPADDD       Y9, Y8, Y8
	VPADDD       Y11, Y10, Y10
	VPADDD       Y10, Y8, Y8
	VEXTRACTI128 $1, Y8, X0
	VPADDD       X0, X8, X8
	VPSHUFD      $0x4E, X8, X0
	VPADDD       X0, X8, X8
	VPSHUFD      $0xB1, X8, X0
	VPADDD       X0, X8, X8
	VMOVD        X8, AX

	VZEROUPPER
	MOVL AX, ret+40(FP)
	RET

// func nnuePairwise512AVX2(accSTM, accNSTM *int16, dstU8 *uint8, maxVec *int16)
// Computes dstU8[0..255]   = (clamp(accSTM[i], 0, 127)  * clamp(accSTM[i+256], 0, 127))  >> 7
//          dstU8[256..511] = (clamp(accNSTM[i], 0, 127) * clamp(accNSTM[i+256], 0, 127)) >> 7
TEXT ·nnuePairwise512AVX2(SB), NOSPLIT, $0-32
	MOVQ accSTM+0(FP), SI
	MOVQ accNSTM+8(FP), R8
	MOVQ dstU8+16(FP), DI
	MOVQ maxVec+24(FP), R9

	VPXOR   Y6, Y6, Y6        // [0, ...]
	VMOVDQU 0(R9), Y7         // [127, ...]

	// Perspective 0 (STM): 8 chunks * 32 outputs = 256 uint8s
	MOVQ $8, AX
loop_pw_stm:
	VMOVDQU 0(SI), Y0
	VMOVDQU 512(SI), Y2
	VMOVDQU 32(SI), Y1
	VMOVDQU 544(SI), Y3

	VPMAXSW Y6, Y0, Y0
	VPMAXSW Y6, Y2, Y2
	VPMAXSW Y6, Y1, Y1
	VPMAXSW Y6, Y3, Y3
	VPMINSW Y7, Y0, Y0
	VPMINSW Y7, Y2, Y2
	VPMINSW Y7, Y1, Y1
	VPMINSW Y7, Y3, Y3

	VPMULLW Y2, Y0, Y0
	VPMULLW Y3, Y1, Y1
	VPSRLW  $7, Y0, Y0
	VPSRLW  $7, Y1, Y1

	VPACKUSWB Y1, Y0, Y0
	VPERMQ    $0xD8, Y0, Y0
	VMOVDQU   Y0, 0(DI)

	ADDQ $64, SI
	ADDQ $32, DI
	DECQ AX
	JNZ  loop_pw_stm

	// Perspective 1 (NSTM): 8 chunks * 32 outputs = 256 uint8s
	MOVQ $8, AX
loop_pw_nstm:
	VMOVDQU 0(R8), Y0
	VMOVDQU 512(R8), Y2
	VMOVDQU 32(R8), Y1
	VMOVDQU 544(R8), Y3

	VPMAXSW Y6, Y0, Y0
	VPMAXSW Y6, Y2, Y2
	VPMAXSW Y6, Y1, Y1
	VPMAXSW Y6, Y3, Y3
	VPMINSW Y7, Y0, Y0
	VPMINSW Y7, Y2, Y2
	VPMINSW Y7, Y1, Y1
	VPMINSW Y7, Y3, Y3

	VPMULLW Y2, Y0, Y0
	VPMULLW Y3, Y1, Y1
	VPSRLW  $7, Y0, Y0
	VPSRLW  $7, Y1, Y1

	VPACKUSWB Y1, Y0, Y0
	VPERMQ    $0xD8, Y0, Y0
	VMOVDQU   Y0, 0(DI)

	ADDQ $64, R8
	ADDQ $32, DI
	DECQ AX
	JNZ  loop_pw_nstm

	VZEROUPPER
	RET

// func nnueYJN3L1AVX2(ftU8 *uint8, l1W *int8, l1B *int32, outI32 *int32, onesVec *int16)
// Computes outI32[j] = dot(ftU8[0..511], l1W[j][0..511]) + l1B[j] for j = 0..15.
TEXT ·nnueYJN3L1AVX2(SB), NOSPLIT, $0-40
	MOVQ ftU8+0(FP), R13
	MOVQ l1W+8(FP), SI
	MOVQ l1B+16(FP), DX
	MOVQ outI32+24(FP), CX
	MOVQ onesVec+32(FP), R8

	VMOVDQU 0(R8), Y1         // [1, 1, ..., 1] int16
	MOVQ    $4, AX            // 4 groups * 4 neurons = 16 neurons

loop_l1_grp:
	MOVQ  R13, DI             // reset ftU8 ptr
	MOVQ  SI, R9
	LEAQ  512(SI), R10
	LEAQ  1024(SI), R11
	LEAQ  1536(SI), R12

	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	VPXOR Y10, Y10, Y10
	VPXOR Y11, Y11, Y11

	MOVQ $16, BX              // 16 * 32 bytes = 512 bytes

loop_l1_k:
	VMOVDQU    0(DI), Y0
	VPMADDUBSW 0(R9), Y0, Y2
	VPMADDWD   Y1, Y2, Y2
	VPADDD     Y2, Y8, Y8

	VPMADDUBSW 0(R10), Y0, Y3
	VPMADDWD   Y1, Y3, Y3
	VPADDD     Y3, Y9, Y9

	VPMADDUBSW 0(R11), Y0, Y4
	VPMADDWD   Y1, Y4, Y4
	VPADDD     Y4, Y10, Y10

	VPMADDUBSW 0(R12), Y0, Y5
	VPMADDWD   Y1, Y5, Y5
	VPADDD     Y5, Y11, Y11

	ADDQ $32, DI
	ADDQ $32, R9
	ADDQ $32, R10
	ADDQ $32, R11
	ADDQ $32, R12
	DECQ BX
	JNZ  loop_l1_k

	VPHADDD      Y9, Y8, Y8
	VPHADDD      Y11, Y10, Y10
	VPHADDD      Y10, Y8, Y8
	VEXTRACTI128 $1, Y8, X2
	VPADDD       X2, X8, X8
	VPADDD       0(DX), X8, X8
	VMOVDQU      X8, 0(CX)

	ADDQ $2048, SI            // 4 * 512 bytes
	ADDQ $16, DX              // 4 * 4 bytes
	ADDQ $16, CX              // 4 * 4 bytes
	DECQ AX
	JNZ  loop_l1_grp

	VZEROUPPER
	RET

// func nnueYJN3L2AVX2(h1U8 *uint8, l2W *int8, l2B *int32, outI32 *int32, onesVec *int16)
// Computes outI32[k] = dot(h1U8[0..31], l2W[k][0..31]) + l2B[k] for k = 0..31.
TEXT ·nnueYJN3L2AVX2(SB), NOSPLIT, $0-40
	MOVQ h1U8+0(FP), DI
	MOVQ l2W+8(FP), SI
	MOVQ l2B+16(FP), DX
	MOVQ outI32+24(FP), CX
	MOVQ onesVec+32(FP), R8

	VMOVDQU 0(DI), Y0         // h1U8[0..31] stays in Y0 for all 32 neurons!
	VMOVDQU 0(R8), Y1         // [1, 1, ..., 1] int16
	MOVQ    $8, AX            // 8 groups * 4 neurons = 32 neurons

loop_l2_grp:
	VPMADDUBSW 0(SI), Y0, Y8
	VPMADDWD   Y1, Y8, Y8
	VPMADDUBSW 32(SI), Y0, Y9
	VPMADDWD   Y1, Y9, Y9
	VPMADDUBSW 64(SI), Y0, Y10
	VPMADDWD   Y1, Y10, Y10
	VPMADDUBSW 96(SI), Y0, Y11
	VPMADDWD   Y1, Y11, Y11

	VPHADDD      Y9, Y8, Y8
	VPHADDD      Y11, Y10, Y10
	VPHADDD      Y10, Y8, Y8
	VEXTRACTI128 $1, Y8, X2
	VPADDD       X2, X8, X8
	VPADDD       0(DX), X8, X8
	VMOVDQU      X8, 0(CX)

	ADDQ $128, SI             // 4 * 32 bytes
	ADDQ $16, DX              // 4 * 4 bytes
	ADDQ $16, CX              // 4 * 4 bytes
	DECQ AX
	JNZ  loop_l2_grp

	VZEROUPPER
	RET

// func nnueDot32U8I8AVX2(inU8 *uint8, wI8 *int8, onesVec *int16) int32
// Computes dot(inU8[0..31], wI8[0..31]).
TEXT ·nnueDot32U8I8AVX2(SB), NOSPLIT, $0-28
	MOVQ inU8+0(FP), DI
	MOVQ wI8+8(FP), SI
	MOVQ onesVec+16(FP), R8

	VMOVDQU      0(DI), Y0
	VMOVDQU      0(R8), Y1
	VPMADDUBSW   0(SI), Y0, Y2
	VPMADDWD     Y1, Y2, Y2
	VEXTRACTI128 $1, Y2, X0
	VPADDD       X0, X2, X2
	VPSHUFD      $0x4E, X2, X0
	VPADDD       X0, X2, X2
	VPSHUFD      $0xB1, X2, X0
	VPADDD       X0, X2, X2
	VMOVD        X2, AX

	VZEROUPPER
	MOVL AX, ret+24(FP)
	RET

//go:build !pro

package main

import _ "embed"

const EngineName = "琥珀"
const defaultNetwork = "yijing-tianshu.nnue"
const defaultThrNetwork = "yijing-tianshu.yjt1"
const defaultEvalCalTempo = 15
const networkWidth = 512

//go:embed embedded_nnue.gz
var embeddedNNUEGz []byte

//go:embed embedded_yjt1.gz
var embeddedYJT1Gz []byte

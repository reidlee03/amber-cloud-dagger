//go:build pro

package main

import _ "embed"

const EngineName = "琥珀pro"
const defaultNetwork = "yijing-pro.nnue"
const defaultThrNetwork = "yijing-pro.yjt1"
const defaultEvalCalTempo = 15
const networkWidth = 768

//go:embed embedded_pro_nnue.gz
var embeddedNNUEGz []byte

//go:embed embedded_pro_yjt1.gz
var embeddedYJT1Gz []byte

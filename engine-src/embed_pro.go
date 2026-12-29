//go:build pro

package main

import _ "embed"

const EngineName = "琥珀pro"
const defaultNetwork = "yijing-pro.nnue"
const defaultThrNetwork = ""
const defaultEvalCalTempo = 50
const networkWidth = 1024

//go:embed embedded_pro_nnue.gz
var embeddedNNUEGz []byte

var embeddedYJT1Gz []byte

//go:build !pro

package main

import _ "embed"

const EngineName = "琥珀"
const defaultNetwork = "yijing-tianshu.nnue"
const networkWidth = 512

//go:embed embedded_nnue.gz
var embeddedNNUEGz []byte

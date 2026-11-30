package nn

import (
	"math/rand"

	"github.com/arifidris1103/autograd_engine/tensor"
)

// CharModel predicts the next character from the previous few.
type CharModel struct {
	Table *tensor.Tensor // embeddings: one row of learned numbers per character
	Net   *Network       // the layers after the embeddings
}

// NewCharModel builds: contextLen characters → embeddings (embedDim each)
// → hidden layers → one score per character.
func NewCharModel(vocabSize, contextLen, embedDim int, hidden []int) *CharModel {
	table := tensor.New(vocabSize, embedDim)
	for i := range table.Data {
		table.Data[i] = rand.Float64()*2 - 1
	}
	sizes := append(append([]int(nil), hidden...), vocabSize)
	return &CharModel{
		Table: table,
		Net:   NewNetwork(contextLen*embedDim, sizes),
	}
}

// Forward returns one row of scores (one per character) for each context.
func (m *CharModel) Forward(contexts [][]int) *tensor.Tensor {
	return m.Net.Forward(tensor.Embed(m.Table, contexts))
}

// Params lists everything the model learns: the embeddings and every layer.
func (m *CharModel) Params() []*tensor.Tensor {
	return append([]*tensor.Tensor{m.Table}, m.Net.Params()...)
}

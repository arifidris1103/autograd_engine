package nn

import (
	"math"
	"math/rand"

	"github.com/arifidris1103/autograd_engine/tensor"
)

// randomGrid makes a rows × cols grid of random numbers between -scale and scale.
func randomGrid(rows, cols int, scale float64) *tensor.Tensor {
	g := tensor.New(rows, cols)
	for i := range g.Data {
		g.Data[i] = (rand.Float64()*2 - 1) * scale
	}
	return g
}

// ---------- one attention head ----------

// Head is one attention head: it learns what to look for (Q), what each
// position offers (K), and what each position passes on (V).
type Head struct {
	Q, K, V *tensor.Tensor // each is dim × headDim
}

func NewHead(dim, headDim int) *Head {
	scale := 1 / math.Sqrt(float64(dim))
	return &Head{
		Q: randomGrid(dim, headDim, scale),
		K: randomGrid(dim, headDim, scale),
		V: randomGrid(dim, headDim, scale),
	}
}

// Forward: every position looks at itself and the positions before it.
// x is positions × dim; the result is positions × headDim.
func (h *Head) Forward(x *tensor.Tensor) *tensor.Tensor {
	q := tensor.MatMul(x, h.Q) // what each position is looking for
	k := tensor.MatMul(x, h.K) // what each position contains
	v := tensor.MatMul(x, h.V) // what each position passes on

	// How well each query matches each key, kept to a sensible size.
	scores := tensor.Scale(tensor.MatMul(q, tensor.Transpose(k)), 1/math.Sqrt(float64(h.Q.Cols)))
	weights := tensor.CausalSoftmax(scores) // no peeking at later positions
	return tensor.MatMul(weights, v)        // a weighted average of values
}

// ---------- one transformer block ----------

// Block is: several heads side by side, then a small feed-forward network,
// each added on top of its input (a "residual connection").
type Block struct {
	Heads    []*Head
	Proj     *Dense // mixes the heads' outputs back to dim
	FF1, FF2 *Dense // feed-forward: dim → 4·dim → dim
}

func NewBlock(dim, heads int) *Block {
	b := &Block{
		Proj: NewDense(dim, dim),
		FF1:  NewDense(dim, 4*dim),
		FF2:  NewDense(4*dim, dim),
	}
	for i := 0; i < heads; i++ {
		b.Heads = append(b.Heads, NewHead(dim, dim/heads))
	}
	return b
}

func (b *Block) Forward(x *tensor.Tensor) *tensor.Tensor {
	outs := make([]*tensor.Tensor, len(b.Heads))
	for i, h := range b.Heads {
		outs[i] = h.Forward(x)
	}
	attention := b.Proj.Forward(tensor.ConcatCols(outs...))
	x = tensor.Add(x, attention) // residual: keep x, add what attention found

	ff := b.FF2.Forward(tensor.ReLU(b.FF1.Forward(x)))
	return tensor.Add(x, ff) // residual again
}

func (b *Block) Params() []*tensor.Tensor {
	var ps []*tensor.Tensor
	for _, h := range b.Heads {
		ps = append(ps, h.Q, h.K, h.V)
	}
	return append(ps, b.Proj.W, b.Proj.B, b.FF1.W, b.FF1.B, b.FF2.W, b.FF2.B)
}

// ---------- the whole model ----------

// Transformer: letter + position embeddings → blocks → one score per letter.
type Transformer struct {
	TokEmb *tensor.Tensor // vocab × dim: what each letter means
	PosEmb *tensor.Tensor // maxLen × dim: where each position is
	Blocks []*Block
	Out    *Dense // dim → vocab scores
}

func NewTransformer(vocab, maxLen, dim, heads, blocks int) *Transformer {
	t := &Transformer{
		TokEmb: randomGrid(vocab, dim, 1),
		PosEmb: randomGrid(maxLen, dim, 1),
		Out:    NewDense(dim, vocab),
	}
	for i := 0; i < blocks; i++ {
		t.Blocks = append(t.Blocks, NewBlock(dim, heads))
	}
	return t
}

// Forward takes one sequence of letter ids and returns positions × vocab
// scores: at every position, a guess for the NEXT letter.
func (t *Transformer) Forward(ids []int) *tensor.Tensor {
	letters := make([][]int, len(ids))
	positions := make([][]int, len(ids))
	for i, id := range ids {
		letters[i] = []int{id}
		positions[i] = []int{i}
	}
	x := tensor.Add(tensor.Embed(t.TokEmb, letters), tensor.Embed(t.PosEmb, positions))
	for _, b := range t.Blocks {
		x = b.Forward(x)
	}
	return t.Out.Forward(x)
}

// Params lists everything the model learns.
func (t *Transformer) Params() []*tensor.Tensor {
	ps := []*tensor.Tensor{t.TokEmb, t.PosEmb}
	for _, b := range t.Blocks {
		ps = append(ps, b.Params()...)
	}
	return append(ps, t.Out.W, t.Out.B)
}

package tensor

import "testing"

func TestGradientCheckAttention(t *testing.T) {
	x := randomGrid(4, 6) // 4 positions, 6 numbers each
	wq, wk, wv := randomGrid(6, 3), randomGrid(6, 3), randomGrid(6, 3)
	wq2, wk2, wv2 := randomGrid(6, 3), randomGrid(6, 3), randomGrid(6, 3)
	wo := randomGrid(6, 5)
	labels := []int{1, 0, 4, 2}

	// One attention head: scores = Q×Kᵀ scaled, weights = CausalSoftmax, output = weights×V.
	head := func(q, k, v *Tensor) *Tensor {
		scores := Scale(MatMul(MatMul(x, q), Transpose(MatMul(x, k))), 0.5)
		return MatMul(CausalSoftmax(scores), MatMul(x, v))
	}
	lossFn := func() *Tensor {
		h := ConcatCols(head(wq, wk, wv), head(wq2, wk2, wv2))    // two heads side by side
		return SoftmaxCrossEntropy(MatMul(Add(h, x), wo), labels) // Add = residual
	}
	checkGradients(t, lossFn, map[string]*Tensor{
		"x": x, "wq": wq, "wk": wk, "wv": wv, "wq2": wq2, "wo": wo,
	})
}

func TestCausalSoftmax(t *testing.T) {
	scores := New(3, 3) // New already fills the grid with zeros

	got := CausalSoftmax(scores)

	want := FromSlice(3, 3, []float64{
		1, 0, 0,
		0.5, 0.5, 0,
		1.0 / 3, 1.0 / 3, 1.0 / 3,
	})
	sameGrid(t, got, want)
}

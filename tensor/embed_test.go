package tensor

import "testing"

func TestEmbedLookup(t *testing.T) {
	table := FromSlice(3, 2, []float64{
		0, 1, // row 0
		10, 11, // row 1
		20, 21, // row 2
	})
	out := Embed(table, [][]int{{2, 0}, {1, 1}})
	sameGrid(t, out, FromSlice(2, 4, []float64{
		20, 21, 0, 1, // rows 2 and 0 side by side
		10, 11, 10, 11, // row 1 twice
	}))
}

func TestEmbedGrad(t *testing.T) {
	table := FromSlice(3, 2, []float64{0, 1, 10, 11, 20, 21})
	y := Sum(Embed(table, [][]int{{2, 0}, {1, 1}}))
	y.Backward()
	// row 0 used once, row 1 used twice, row 2 used once
	sameNumbers(t, "table.Grad", table.Grad, []float64{1, 1, 2, 2, 1, 1})
}

func TestGradientCheckEmbed(t *testing.T) {
	table := randomGrid(5, 3)                  // 5 "letters", 3 numbers each
	w, b := randomGrid(6, 5), randomGrid(1, 5) // 2 letters × 3 numbers = 6 inputs
	ids := [][]int{{0, 1}, {4, 1}, {2, 2}, {3, 0}}
	labels := []int{1, 0, 4, 2}

	lossFn := func() *Tensor {
		return SoftmaxCrossEntropy(AddRow(MatMul(Embed(table, ids), w), b), labels)
	}
	checkGradients(t, lossFn, map[string]*Tensor{"table": table, "w": w, "b": b})
}

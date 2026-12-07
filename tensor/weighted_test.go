package tensor

import (
	"math"
	"testing"
)

// With weights [1, 3], one class-1 example counts as much as three class-0 ones.
func TestWeightedCrossEntropy(t *testing.T) {
	scores := FromSlice(2, 2, []float64{0, 0, 0, 0}) // both rows 50/50
	loss := WeightedSoftmaxCrossEntropy(scores, []int{0, 1}, []float64{1, 3})
	loss.Backward()

	if math.Abs(loss.Data[0]-math.Log(2)) > 1e-12 { // every example is -log(0.5)
		t.Errorf("loss = %v, want log 2", loss.Data[0])
	}
	// Row 0 (weight 1 of total 4): (0.5 - 1) / 4 and 0.5 / 4.
	// Row 1 (weight 3 of total 4): 0.5 × 3/4 and (0.5 - 1) × 3/4.
	want := []float64{-0.125, 0.125, 0.375, -0.375}
	for i := range want {
		if math.Abs(scores.Grad[i]-want[i]) > 1e-12 {
			t.Errorf("grad[%d] = %v, want %v", i, scores.Grad[i], want[i])
		}
	}
}

func TestGradientCheckWeighted(t *testing.T) {
	x := randomGrid(5, 3)
	w, b := randomGrid(3, 2), randomGrid(1, 2)
	labels := []int{0, 1, 0, 0, 1}
	lossFn := func() *Tensor {
		return WeightedSoftmaxCrossEntropy(AddRow(MatMul(x, w), b), labels, []float64{1, 10})
	}
	checkGradients(t, lossFn, map[string]*Tensor{"x": x, "w": w, "b": b})
}

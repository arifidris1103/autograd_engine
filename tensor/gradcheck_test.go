package tensor

import (
	"math"
	"math/rand"
	"testing"
)

func randomGrid(rows, cols int) *Tensor {
	g := New(rows, cols)
	for i := range g.Data {
		g.Data[i] = rand.Float64()*2 - 1
	}
	return g
}

// checkGradients compares autograd with the wiggle method for every number
// in every grid. lossFn must build the network fresh each time it's called.
func checkGradients(t *testing.T, lossFn func() *Tensor, grids map[string]*Tensor) {
	t.Helper()
	lossFn().Backward()

	const h = 1e-5
	for name, g := range grids {
		for i := range g.Data {
			original := g.Data[i]
			g.Data[i] = original + h
			lossUp := lossFn().Data[0]
			g.Data[i] = original - h
			lossDown := lossFn().Data[0]
			g.Data[i] = original

			numeric := (lossUp - lossDown) / (2 * h)
			diff := math.Abs(g.Grad[i] - numeric)
			scale := math.Max(1, math.Abs(g.Grad[i])+math.Abs(numeric))
			if diff/scale > 1e-6 {
				t.Errorf("%s[%d]: autograd %.8f, numeric %.8f", name, i, g.Grad[i], numeric)
			}
		}
	}
}

// twoLayerCheck builds a small random 2-layer network with the given hidden
// activation, and gradient-checks every grid in it.
func twoLayerCheck(t *testing.T, activation func(*Tensor) *Tensor) {
	x := randomGrid(4, 2)
	w1, b1 := randomGrid(2, 4), randomGrid(1, 4)
	w2, b2 := randomGrid(4, 1), randomGrid(1, 1)
	target := randomGrid(4, 1)

	lossFn := func() *Tensor {
		hidden := activation(AddRow(MatMul(x, w1), b1))
		out := AddRow(MatMul(hidden, w2), b2)
		err := Sub(out, target)
		return Sum(Mul(err, err))
	}
	checkGradients(t, lossFn, map[string]*Tensor{
		"x": x, "w1": w1, "b1": b1, "w2": w2, "b2": b2, "target": target,
	})
}

func TestGradientCheck(t *testing.T)     { twoLayerCheck(t, Tanh) }
func TestGradientCheckReLU(t *testing.T) { twoLayerCheck(t, ReLU) }

func TestGradientCheckSoftmaxCrossEntropy(t *testing.T) {
	x := randomGrid(4, 3)                      // 4 examples, 3 inputs
	w, b := randomGrid(3, 5), randomGrid(1, 5) // 5 classes
	labels := []int{0, 3, 4, 1}

	lossFn := func() *Tensor {
		return SoftmaxCrossEntropy(AddRow(MatMul(x, w), b), labels)
	}
	checkGradients(t, lossFn, map[string]*Tensor{"x": x, "w": w, "b": b})
}

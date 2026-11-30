package tensor

import (
	"math"
	"math/rand"
	"testing"
)

// randomGrid makes a grid of random numbers between -1 and 1.
func randomGrid(rows, cols int) *Tensor {
	g := New(rows, cols)
	for i := range g.Data {
		g.Data[i] = rand.Float64()*2 - 1
	}
	return g
}

func TestGradientCheck(t *testing.T) {
	// A small 2-layer network: 4 examples, 2 inputs, 4 hidden neurons, 1 output.
	x := randomGrid(4, 2)
	w1 := randomGrid(2, 4)
	b1 := randomGrid(1, 4)
	w2 := randomGrid(4, 1)
	b2 := randomGrid(1, 1)
	target := randomGrid(4, 1)

	// lossFn builds the whole network fresh and returns the loss.
	lossFn := func() *Tensor {
		hidden := Tanh(AddRow(MatMul(x, w1), b1))
		out := AddRow(MatMul(hidden, w2), b2)
		err := Sub(out, target)
		return Sum(Mul(err, err))
	}

	// Way 1: ask autograd.
	lossFn().Backward()

	// Way 2: wiggle every number in every grid.
	grids := map[string]*Tensor{
		"x": x, "w1": w1, "b1": b1, "w2": w2, "b2": b2, "target": target,
	}
	const h = 1e-5
	for name, g := range grids {
		for i := range g.Data {
			original := g.Data[i]

			g.Data[i] = original + h
			lossUp := lossFn().Data[0]

			g.Data[i] = original - h
			lossDown := lossFn().Data[0]

			g.Data[i] = original // put it back!

			numeric := (lossUp - lossDown) / (2 * h)
			diff := math.Abs(g.Grad[i] - numeric)
			scale := math.Max(1, math.Abs(g.Grad[i])+math.Abs(numeric))
			if diff/scale > 1e-6 {
				t.Errorf("%s[%d]: autograd %.8f, numeric %.8f", name, i, g.Grad[i], numeric)
			}
		}
	}
}

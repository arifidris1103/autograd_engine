package nn

import (
	"math"
	"testing"

	"github.com/arifidris1103/autograd_engine/autograd"
)

// xorLoss runs the model on all four XOR rows and returns the total squared error.
func xorLoss(model *MLP) *autograd.Value {
	inputs := [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	targets := []float64{-1, 1, 1, -1}

	loss := autograd.New(0)
	for i, in := range inputs {
		x := []*autograd.Value{autograd.New(in[0]), autograd.New(in[1])}
		guess := model.Forward(x)[0]
		err := guess.Sub(autograd.New(targets[i]))
		loss = loss.Add(err.Mul(err))
	}
	return loss
}

func TestGradientCheck(t *testing.T) {
	model := NewMLP(2, []int{4, 1})

	// Way 1: ask autograd.
	loss := xorLoss(model)
	loss.Backward()

	// Way 2: wiggle each weight and watch the loss.
	const h = 1e-5
	for i, p := range model.Params() {
		original := p.Data

		p.Data = original + h
		lossUp := xorLoss(model).Data

		p.Data = original - h
		lossDown := xorLoss(model).Data

		p.Data = original // put it back!

		numeric := (lossUp - lossDown) / (2 * h)

		// Compare. The "scale" stops tiny gradients failing on rounding noise.
		diff := math.Abs(p.Grad - numeric)
		scale := math.Max(1, math.Abs(p.Grad)+math.Abs(numeric))
		if diff/scale > 1e-6 {
			t.Errorf("param %d: autograd %.8f, numeric %.8f", i, p.Grad, numeric)
		}
	}
}

package nn

import (
	"math"

	"github.com/arifidris1103/autograd_engine/tensor"
)

// Adam is a smarter version of "nudge each number against its gradient".
// For every number it remembers two running averages:
//   - m: the recent gradients (momentum: keep moving in a consistent direction)
//   - s: the recent squared gradients (how big this number's gradients usually are)
type Adam struct {
	params []*tensor.Tensor
	m, s   [][]float64
	steps  int
}

func NewAdam(params []*tensor.Tensor) *Adam {
	a := &Adam{params: params}
	for _, p := range params {
		a.m = append(a.m, make([]float64, len(p.Data)))
		a.s = append(a.s, make([]float64, len(p.Data)))
	}
	return a
}

// Step nudges every parameter once, using its gradient history.
func (a *Adam) Step(learningRate float64) {
	const (
		keepM = 0.9   // momentum keeps 90% of its old value each step
		keepS = 0.999 // the size average keeps 99.9%
		tiny  = 1e-8  // avoids dividing by zero
	)
	a.steps++
	// Both averages start at 0, so early on they're too small. These undo that.
	fixM := 1 - math.Pow(keepM, float64(a.steps))
	fixS := 1 - math.Pow(keepS, float64(a.steps))

	for i, p := range a.params {
		for j, g := range p.Grad {
			a.m[i][j] = keepM*a.m[i][j] + (1-keepM)*g
			a.s[i][j] = keepS*a.s[i][j] + (1-keepS)*g*g

			direction := a.m[i][j] / fixM            // smoothed gradient
			size := math.Sqrt(a.s[i][j]/fixS) + tiny // typical gradient size
			p.Data[j] -= learningRate * direction / size
		}
	}
}

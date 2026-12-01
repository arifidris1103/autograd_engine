package nn

import (
	"math"
	"testing"

	"github.com/arifidris1103/autograd_engine/tensor"
)

// On the first step, Adam moves every number by the learning rate, against
// the sign of its gradient: however small or large that gradient is.
func TestAdamFirstStep(t *testing.T) {
	p := tensor.FromSlice(1, 2, []float64{2, -3})
	p.Grad[0], p.Grad[1] = 0.5, -100 // a small gradient and a huge one

	NewAdam([]*tensor.Tensor{p}).Step(0.1)

	want := []float64{1.9, -2.9} // both moved by exactly 0.1
	for i := range want {
		if math.Abs(p.Data[i]-want[i]) > 1e-6 {
			t.Errorf("p[%d] = %v, want %v", i, p.Data[i], want[i])
		}
	}
}

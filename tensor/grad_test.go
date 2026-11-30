package tensor

import "testing"

func sameNumbers(t *testing.T, name string, got, want []float64) {
	t.Helper()
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("%s[%d] = %v, want %v", name, i, got[i], want[i])
		}
	}
}

func TestMatMulGrad(t *testing.T) {
	a := FromSlice(1, 2, []float64{1, 2})
	b := FromSlice(2, 1, []float64{3, 4})
	y := Sum(MatMul(a, b)) // 1*3 + 2*4 = 11
	y.Backward()

	if y.Data[0] != 11 {
		t.Errorf("y = %v, want 11", y.Data[0])
	}
	sameNumbers(t, "a.Grad", a.Grad, []float64{3, 4}) // each a gets "the other side"
	sameNumbers(t, "b.Grad", b.Grad, []float64{1, 2})
}

func TestAddRowGrad(t *testing.T) {
	g := FromSlice(2, 2, []float64{1, 2, 3, 4})
	bias := FromSlice(1, 2, []float64{10, 20})
	y := Sum(AddRow(g, bias))
	y.Backward()

	sameNumbers(t, "g.Grad", g.Grad, []float64{1, 1, 1, 1})
	sameNumbers(t, "bias.Grad", bias.Grad, []float64{2, 2}) // used in 2 rows → 2
}

func TestSquaredError(t *testing.T) {
	guess := FromSlice(1, 2, []float64{3, 5})
	target := FromSlice(1, 2, []float64{1, 1})
	err := Sub(guess, target)  // [2, 4]
	loss := Sum(Mul(err, err)) // 4 + 16 = 20
	loss.Backward()

	if loss.Data[0] != 20 {
		t.Errorf("loss = %v, want 20", loss.Data[0])
	}
	sameNumbers(t, "guess.Grad", guess.Grad, []float64{4, 8})     // 2 × error
	sameNumbers(t, "target.Grad", target.Grad, []float64{-4, -8}) // flipped by Sub
}

func TestReLUGrad(t *testing.T) {
	a := FromSlice(1, 4, []float64{-2, -0.5, 0.5, 3})
	y := Sum(ReLU(a)) // 0 + 0 + 0.5 + 3 = 3.5
	y.Backward()

	if y.Data[0] != 3.5 {
		t.Errorf("y = %v, want 3.5", y.Data[0])
	}
	sameNumbers(t, "a.Grad", a.Grad, []float64{0, 0, 1, 1}) // blocked, blocked, through, through
}

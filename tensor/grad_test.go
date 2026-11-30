package tensor

import (
	"math"
	"testing"
)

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

func close(a, b float64) bool { return math.Abs(a-b) < 1e-4 }

func TestSoftmax(t *testing.T) {
	p := Softmax(FromSlice(3, 3, []float64{
		0, 0, 0, // equal scores → equal probabilities
		1, 2, 3,
		1000, 1001, 1002, // huge scores: must not become NaN
	}))
	want := []float64{
		0.3333, 0.3333, 0.3333,
		0.0900, 0.2447, 0.6652,
		0.0900, 0.2447, 0.6652, // same as row 2 — shifting scores changes nothing
	}
	for i := range want {
		if !close(p.Data[i], want[i]) {
			t.Errorf("p[%d] = %v, want about %v", i, p.Data[i], want[i])
		}
	}
}

func TestCrossEntropyUnsure(t *testing.T) {
	scores := FromSlice(1, 2, []float64{0, 0}) // 50/50
	loss := SoftmaxCrossEntropy(scores, []int{0})
	loss.Backward()

	if !close(loss.Data[0], 0.6931) { // -log(0.5)
		t.Errorf("loss = %v, want about 0.6931", loss.Data[0])
	}
	// correct: 0.5 - 1 = -0.5 (push up).  wrong: 0.5 (push down)
	if !close(scores.Grad[0], -0.5) || !close(scores.Grad[1], 0.5) {
		t.Errorf("grad = %v, want about [-0.5 0.5]", scores.Grad)
	}
}

func TestCrossEntropyWrong(t *testing.T) {
	scores := FromSlice(1, 2, []float64{2, 0})    // confident in column 0...
	loss := SoftmaxCrossEntropy(scores, []int{1}) // ...but column 1 is correct
	loss.Backward()

	if !close(loss.Data[0], 2.1269) { // -log(0.1192)
		t.Errorf("loss = %v, want about 2.1269", loss.Data[0])
	}
	// wrong: 0.8808 (push down).  correct: 0.1192 - 1 = -0.8808 (push up)
	if !close(scores.Grad[0], 0.8808) || !close(scores.Grad[1], -0.8808) {
		t.Errorf("grad = %v, want about [0.8808 -0.8808]", scores.Grad)
	}
}

func TestArgmax(t *testing.T) {
	got := Argmax(FromSlice(2, 3, []float64{1, 5, 2, 9, 0, 3}))
	if got[0] != 1 || got[1] != 0 {
		t.Errorf("Argmax = %v, want [1 0]", got)
	}
}

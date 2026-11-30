package autograd

import (
	"math"
	"testing"
)

func TestSimpleExpression(t *testing.T) {
	a := New(2)
	b := New(-3)
	c := New(10)

	y := a.Mul(b).Add(c) // y = a*b + c
	y.Backward()

	if y.Data != 4 {
		t.Errorf("y = %v, want 4", y.Data)
	}
	if a.Grad != -3 {
		t.Errorf("a.Grad = %v, want -3", a.Grad)
	}
	if b.Grad != 2 {
		t.Errorf("b.Grad = %v, want 2", b.Grad)
	}
	if c.Grad != 1 {
		t.Errorf("c.Grad = %v, want 1", c.Grad)
	}
}

func TestTanh(t *testing.T) {
	a := New(0.5)
	y := a.Tanh()
	y.Backward()
	if math.Abs(a.Grad-0.786448) > 1e-6 {
		t.Errorf("a.Grad = %v, want about 0.786448", a.Grad)
	}
}

func TestUsedTwice(t *testing.T) {
	a := New(3)
	y := a.Mul(a) // y = a²
	y.Backward()
	if a.Grad != 6 {
		t.Errorf("a.Grad = %v, want 6", a.Grad)
	}
}

func TestTanhAfterMul(t *testing.T) {
	a := New(0.5)
	b := New(2)
	y := a.Mul(b).Tanh() // y = tanh(a*b) = tanh(1)
	y.Backward()

	// Worked out by hand: 1 - tanh(1)² ≈ 0.419974
	// a.Grad = 0.419974 × b = 0.839949
	// b.Grad = 0.419974 × a = 0.209987
	if math.Abs(a.Grad-0.839949) > 1e-6 {
		t.Errorf("a.Grad = %v, want about 0.839949", a.Grad)
	}
	if math.Abs(b.Grad-0.209987) > 1e-6 {
		t.Errorf("b.Grad = %v, want about 0.209987", b.Grad)
	}
}

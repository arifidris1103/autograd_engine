package autograd

import "math"

// Value is one number that remembers how it was made.
type Value struct {
	Data     float64  // the number itself
	Grad     float64  // how much the final result changes if Data goes up a tiny bit
	children []*Value // the Values this one was made from
	backward func()   // how to pass this Value's gradient back to its children
}

// New makes a starting number that wasn't built from anything.
func New(data float64) *Value {
	return &Value{Data: data, backward: func() {}}
}

// Add makes a new Value: a + b.
func (a *Value) Add(b *Value) *Value {
	out := &Value{Data: a.Data + b.Data, children: []*Value{a, b}}
	out.backward = func() {
		// Addition passes the gradient straight through.
		a.Grad += out.Grad
		b.Grad += out.Grad
	}
	return out
}

// Mul makes a new Value: a * b.
func (a *Value) Mul(b *Value) *Value {
	out := &Value{Data: a.Data * b.Data, children: []*Value{a, b}}
	out.backward = func() {
		// Multiplication: each side gets the gradient times the OTHER side.
		a.Grad += b.Data * out.Grad
		b.Grad += a.Data * out.Grad
	}
	return out
}

// Neg makes a new Value: -a.
func (a *Value) Neg() *Value {
	return a.Mul(New(-1))
}

// Sub makes a new Value: a - b.
func (a *Value) Sub(b *Value) *Value {
	return a.Add(b.Neg())
}

// Backward works out the gradient of every Value that led to v.
func (v *Value) Backward() {
	// 1. List every Value so that each one comes after the ones it was made from.
	var order []*Value
	visited := map[*Value]bool{}
	var visit func(n *Value)
	visit = func(n *Value) {
		if visited[n] {
			return
		}
		visited[n] = true
		for _, child := range n.children {
			visit(child)
		}
		order = append(order, n)
	}
	visit(v)

	// 2. The output's gradient with respect to itself is 1.
	v.Grad = 1

	// 3. Walk the list backwards, from the output to the inputs.
	for i := len(order) - 1; i >= 0; i-- {
		order[i].backward()
	}
}

func (a *Value) Tanh() *Value {
	t := math.Tanh(a.Data)

	out := &Value{
		Data:     t,
		children: []*Value{a}, // the fix: remember that out was made from a
	}

	out.backward = func() {
		a.Grad += (1 - t*t) * out.Grad
	}

	return out
}

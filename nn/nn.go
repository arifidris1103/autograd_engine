package nn

import (
	"math/rand"

	"github.com/arifidris1103/autograd_engine/autograd"
)

// ---------- Neuron ----------

type Neuron struct {
	Weights []*autograd.Value // one weight per input
	Bias    *autograd.Value
}

func NewNeuron(nInputs int) *Neuron {
	n := &Neuron{Bias: autograd.New(0)}
	for i := 0; i < nInputs; i++ {
		// Start each weight at a random number between -1 and 1.
		n.Weights = append(n.Weights, autograd.New(rand.Float64()*2-1))
	}
	return n
}

// Forward: weights × inputs, summed, plus bias, then squashed with tanh.
func (n *Neuron) Forward(x []*autograd.Value) *autograd.Value {
	sum := n.Bias
	for i, w := range n.Weights {
		sum = sum.Add(w.Mul(x[i]))
	}
	return sum.Tanh()
}

// Params lists every number this neuron is allowed to learn.
func (n *Neuron) Params() []*autograd.Value {
	return append([]*autograd.Value{n.Bias}, n.Weights...)
}

// ---------- Layer ----------

type Layer struct {
	Neurons []*Neuron
}

func NewLayer(nInputs, nOutputs int) *Layer {
	l := &Layer{}
	for i := 0; i < nOutputs; i++ {
		l.Neurons = append(l.Neurons, NewNeuron(nInputs))
	}
	return l
}

func (l *Layer) Forward(x []*autograd.Value) []*autograd.Value {
	var out []*autograd.Value
	for _, n := range l.Neurons {
		out = append(out, n.Forward(x))
	}
	return out
}

func (l *Layer) Params() []*autograd.Value {
	var ps []*autograd.Value
	for _, n := range l.Neurons {
		ps = append(ps, n.Params()...)
	}
	return ps
}

// ---------- MLP ----------

type MLP struct {
	Layers []*Layer
}

// NewMLP(2, []int{4, 1}) means: 2 inputs → a layer of 4 neurons → a layer of 1 neuron.
func NewMLP(nInputs int, sizes []int) *MLP {
	m := &MLP{}
	for _, size := range sizes {
		m.Layers = append(m.Layers, NewLayer(nInputs, size))
		nInputs = size // the next layer's inputs are this layer's outputs
	}
	return m
}

func (m *MLP) Forward(x []*autograd.Value) []*autograd.Value {
	for _, l := range m.Layers {
		x = l.Forward(x)
	}
	return x
}

func (m *MLP) Params() []*autograd.Value {
	var ps []*autograd.Value
	for _, l := range m.Layers {
		ps = append(ps, l.Params()...)
	}
	return ps
}

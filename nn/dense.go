package nn

import (
	"math"
	"math/rand"

	"github.com/arifidris1103/autograd_engine/tensor"
)

// Dense is a whole layer stored as two grids.
type Dense struct {
	W *tensor.Tensor // weights: inputs × neurons
	B *tensor.Tensor // biases:  1 × neurons
}

func NewDense(nInputs, nNeurons int) *Dense {
	w := tensor.New(nInputs, nNeurons)
	scale := 1 / math.Sqrt(float64(nInputs)) // more inputs → smaller start
	for i := range w.Data {
		w.Data[i] = (rand.Float64()*2 - 1) * scale
	}
	return &Dense{W: w, B: tensor.New(1, nNeurons)}
}

// Forward runs the layer on every example at once.
// x is examples × inputs; the result is examples × neurons.
func (d *Dense) Forward(x *tensor.Tensor) *tensor.Tensor {
	return tensor.AddRow(tensor.MatMul(x, d.W), d.B)
}

// Network is layers in a chain: ReLU after hidden layers, tanh after the last.
type Network struct {
	Layers []*Dense
}

// NewNetwork(2, []int{4, 1}) means: 2 inputs → 4 neurons → 1 neuron.
func NewNetwork(nInputs int, sizes []int) *Network {
	n := &Network{}
	for _, size := range sizes {
		n.Layers = append(n.Layers, NewDense(nInputs, size))
		nInputs = size
	}
	return n
}

// / Network is layers in a chain: ReLU after hidden layers; the last layer outputs raw scores.
func (n *Network) Forward(x *tensor.Tensor) *tensor.Tensor {
	for i, layer := range n.Layers {
		x = layer.Forward(x)
		if i < len(n.Layers)-1 {
			x = tensor.ReLU(x) // hidden layers only
		}
	}
	return x
}

// Params lists every grid the network is allowed to learn.
func (n *Network) Params() []*tensor.Tensor {
	var ps []*tensor.Tensor
	for _, layer := range n.Layers {
		ps = append(ps, layer.W, layer.B)
	}
	return ps
}

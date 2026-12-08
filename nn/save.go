package nn

import (
	"encoding/json"
	"fmt"
	"io"

	"github.com/arifidris1103/autograd_engine/tensor"
)

// savedNetwork is how a Network looks on disk: plain numbers.
type savedNetwork struct {
	Layers []savedLayer `json:"layers"`
}

type savedLayer struct {
	Inputs  int       `json:"inputs"`
	Neurons int       `json:"neurons"`
	W       []float64 `json:"w"` // inputs × neurons, row by row
	B       []float64 `json:"b"` // one bias per neuron
}

// Save writes the network's sizes and learned numbers as JSON.
func (n *Network) Save(w io.Writer) error {
	var s savedNetwork
	for _, l := range n.Layers {
		s.Layers = append(s.Layers, savedLayer{
			Inputs:  l.W.Rows,
			Neurons: l.W.Cols,
			W:       l.W.Data,
			B:       l.B.Data,
		})
	}
	return json.NewEncoder(w).Encode(s)
}

// LoadNetwork reads a network written by Save.
func LoadNetwork(r io.Reader) (*Network, error) {
	var s savedNetwork
	if err := json.NewDecoder(r).Decode(&s); err != nil {
		return nil, fmt.Errorf("reading network: %w", err)
	}
	if len(s.Layers) == 0 {
		return nil, fmt.Errorf("reading network: no layers")
	}
	n := &Network{}
	for i, l := range s.Layers {
		if len(l.W) != l.Inputs*l.Neurons || len(l.B) != l.Neurons {
			return nil, fmt.Errorf("layer %d: %d weights and %d biases don't fit %d×%d",
				i, len(l.W), len(l.B), l.Inputs, l.Neurons)
		}
		if i > 0 && l.Inputs != s.Layers[i-1].Neurons {
			return nil, fmt.Errorf("layer %d expects %d inputs but layer %d has %d neurons",
				i, l.Inputs, i-1, s.Layers[i-1].Neurons)
		}
		n.Layers = append(n.Layers, &Dense{
			W: tensor.FromSlice(l.Inputs, l.Neurons, l.W),
			B: tensor.FromSlice(1, l.Neurons, l.B),
		})
	}
	return n, nil
}

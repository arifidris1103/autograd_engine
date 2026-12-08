package nn

import (
	"bytes"
	"strings"
	"testing"

	"github.com/arifidris1103/autograd_engine/tensor"
)

// A loaded network must give exactly the same answers as the one that was saved.
func TestSaveLoadRoundTrip(t *testing.T) {
	original := NewNetwork(3, []int{4, 2})
	for _, l := range original.Layers {
		for i := range l.B.Data {
			l.B.Data[i] = 0.1 * float64(i+1)
		}
	}
	var buf bytes.Buffer
	if err := original.Save(&buf); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadNetwork(&buf)
	if err != nil {
		t.Fatal(err)
	}

	x := tensor.FromSlice(2, 3, []float64{0.1, -0.2, 0.3, 1, 2, -3})
	a, b := original.Forward(x), loaded.Forward(x)
	for i := range a.Data {
		if a.Data[i] != b.Data[i] {
			t.Fatalf("output %d: saved network %v, loaded network %v", i, a.Data[i], b.Data[i])
		}
	}
}

func TestLoadRejectsBadSizes(t *testing.T) {
	bad := `{"layers":[{"inputs":2,"neurons":2,"w":[1,2,3],"b":[0,0]}]}` // 3 weights, needs 4
	if _, err := LoadNetwork(strings.NewReader(bad)); err == nil {
		t.Error("expected an error for 3 weights in a 2×2 layer")
	}
	chain := `{"layers":[{"inputs":1,"neurons":2,"w":[1,2],"b":[0,0]},
	                     {"inputs":3,"neurons":1,"w":[1,2,3],"b":[0]}]}` // 2 neurons feed a 3-input layer
	if _, err := LoadNetwork(strings.NewReader(chain)); err == nil {
		t.Error("expected an error when layer sizes don't chain")
	}
}

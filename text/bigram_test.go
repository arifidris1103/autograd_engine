package text

import (
	"math"
	"math/rand"
	"testing"
)

func TestBigramCounts(t *testing.T) {
	words := []string{"ab"}
	v := NewVocab(words) // . a b → 0 1 2
	m := NewBigram(words, v)

	// After "." we saw "a" once. Every count starts at 1, so the "." row is
	// [1, 1+1, 1] = [1, 2, 1], total 4 → probabilities [0.25, 0.5, 0.25].
	want := []float64{0.25, 0.5, 0.25}
	for b, p := range want {
		if math.Abs(m.Probs[0][b]-p) > 1e-9 {
			t.Errorf("P(%c after .) = %v, want %v", v.Decode(b), m.Probs[0][b], p)
		}
	}
}

func TestPick(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 100; i++ {
		if got := Pick([]float64{0, 1, 0}, r); got != 1 {
			t.Fatalf("Pick chose %d, but only index 1 has any chance", got)
		}
	}
}

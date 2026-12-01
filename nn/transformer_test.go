package nn

import "testing"

// Changing a later letter must not change the guesses at earlier positions.
// If it did, the model could "peek" at the answer during training.
func TestNoPeeking(t *testing.T) {
	m := NewTransformer(10, 8, 16, 4, 2)
	a := m.Forward([]int{0, 3, 5, 7})
	b := m.Forward([]int{0, 3, 5, 2}) // only the last letter is different

	for r := 0; r < 3; r++ { // positions 0, 1, 2 must be identical
		for c := 0; c < a.Cols; c++ {
			if a.At(r, c) != b.At(r, c) {
				t.Fatalf("position %d changed when only position 3 changed: the model can peek", r)
			}
		}
	}
	changed := false
	for c := 0; c < a.Cols; c++ {
		if a.At(3, c) != b.At(3, c) {
			changed = true
		}
	}
	if !changed {
		t.Errorf("position 3 didn't change even though its own letter did")
	}
}

func TestTransformerShape(t *testing.T) {
	m := NewTransformer(27, 16, 32, 4, 1)
	scores := m.Forward([]int{0, 5, 13, 13, 1})
	if scores.Rows != 5 || scores.Cols != 27 {
		t.Errorf("scores are %dx%d, want 5x27 (one row of 27 scores per position)", scores.Rows, scores.Cols)
	}
}

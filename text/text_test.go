package text

import "testing"

func TestVocab(t *testing.T) {
	v := NewVocab([]string{"emma", "ava"})
	if v.Size() != 5 { // . a e m v
		t.Fatalf("Size = %d, want 5", v.Size())
	}
	for i, ch := range ".aemv" {
		if v.Encode(ch) != i {
			t.Errorf("Encode(%q) = %d, want %d", ch, v.Encode(ch), i)
		}
		if v.Decode(i) != ch {
			t.Errorf("Decode(%d) = %q, want %q", i, v.Decode(i), ch)
		}
	}
}

func TestExamples(t *testing.T) {
	v := NewVocab([]string{"emma"}) // alphabetical: . a e m → 0 1 2 3
	contexts, targets := Examples([]string{"emma"}, v, 3)

	// "..." → e,  "..e" → m,  ".em" → m,  "emm" → a,  "mma" → .
	wantContexts := [][]int{{0, 0, 0}, {0, 0, 2}, {0, 2, 3}, {2, 3, 3}, {3, 3, 1}}
	wantTargets := []int{2, 3, 3, 1, 0}

	if len(targets) != len(wantTargets) {
		t.Fatalf("got %d examples, want %d", len(targets), len(wantTargets))
	}
	for i := range wantTargets {
		if targets[i] != wantTargets[i] {
			t.Errorf("example %d: target %d, want %d", i, targets[i], wantTargets[i])
		}
		for j := range wantContexts[i] {
			if contexts[i][j] != wantContexts[i][j] {
				t.Errorf("example %d: context %v, want %v", i, contexts[i], wantContexts[i])
				break
			}
		}
	}
}

func TestSequence(t *testing.T) {
	v := NewVocab([]string{"emma"}) // . a e m → 0 1 2 3
	input, target := Sequence("emma", v)

	wantInput := []int{0, 2, 3, 3, 1}  // . e m m a
	wantTarget := []int{2, 3, 3, 1, 0} // e m m a .
	for i := range wantInput {
		if input[i] != wantInput[i] || target[i] != wantTarget[i] {
			t.Fatalf("got input %v target %v, want %v %v", input, target, wantInput, wantTarget)
		}
	}
	if MaxLen([]string{"ab", "emma"}) != 5 {
		t.Errorf("MaxLen = %d, want 5", MaxLen([]string{"ab", "emma"}))
	}
}

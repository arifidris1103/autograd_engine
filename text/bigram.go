package text

import (
	"math"
	"math/rand"
)

// Split shuffles words (the same way every time for the same seed) and cuts
// them into a training part and a validation part.
func Split(words []string, trainFraction float64, seed int64) (train, val []string) {
	shuffled := append([]string(nil), words...)
	r := rand.New(rand.NewSource(seed))
	r.Shuffle(len(shuffled), func(i, j int) { shuffled[i], shuffled[j] = shuffled[j], shuffled[i] })
	cut := int(float64(len(shuffled)) * trainFraction)
	return shuffled[:cut], shuffled[cut:]
}

// Bigram predicts the next character from ONLY the one before it, by counting.
type Bigram struct {
	Probs [][]float64 // Probs[a][b] = probability that b comes right after a
}

// NewBigram counts every (character → next character) pair in words.
func NewBigram(words []string, v *Vocab) *Bigram {
	n := v.Size()
	counts := make([][]float64, n)
	for a := range counts {
		counts[a] = make([]float64, n)
		for b := range counts[a] {
			counts[a][b] = 1 // start every count at 1 (smoothing)
		}
	}
	for _, w := range words {
		prev := v.Encode(End)
		for _, ch := range w + string(End) {
			next := v.Encode(ch)
			counts[prev][next]++
			prev = next
		}
	}
	// Turn each row of counts into probabilities that add up to 1.
	for a := range counts {
		total := 0.0
		for _, c := range counts[a] {
			total += c
		}
		for b := range counts[a] {
			counts[a][b] /= total
		}
	}
	return &Bigram{Probs: counts}
}

// Loss is the average of -log(probability of the correct next character)
// over every example in words: the same score as cross-entropy in 5d.
func (m *Bigram) Loss(words []string, v *Vocab) float64 {
	total, count := 0.0, 0
	for _, w := range words {
		prev := v.Encode(End)
		for _, ch := range w + string(End) {
			next := v.Encode(ch)
			total -= math.Log(m.Probs[prev][next])
			count++
			prev = next
		}
	}
	return total / float64(count)
}

// Sample makes up a new word, one character at a time.
func (m *Bigram) Sample(v *Vocab, r *rand.Rand) string {
	word := ""
	prev := v.Encode(End)
	for {
		next := Pick(m.Probs[prev], r)
		if next == v.Encode(End) {
			return word
		}
		word += string(v.Decode(next))
		prev = next
	}
}

// Pick chooses an index at random, where index i has chance probs[i].
func Pick(probs []float64, r *rand.Rand) int {
	x := r.Float64() // a random number between 0 and 1
	for i, p := range probs {
		x -= p
		if x < 0 {
			return i
		}
	}
	return len(probs) - 1 // only reached through tiny rounding errors
}

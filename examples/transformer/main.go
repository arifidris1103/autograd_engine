package main

import (
	"fmt"
	"log"
	"math/rand"
	"time"

	"github.com/arifidris1103/autograd_engine/nn"
	"github.com/arifidris1103/autograd_engine/tensor"
	"github.com/arifidris1103/autograd_engine/text"
)

const (
	dim        = 32   // numbers per position
	heads      = 4    // attention heads per block (8 numbers each)
	blocks     = 1    // transformer blocks
	batchSize  = 32   // names per step
	steps      = 9000 // training steps
	slowDownAt = 6000 // after this, the learning rate drops 10×
	samples    = 1000 // names to generate for the statistics
)

func main() {
	words, err := text.LoadWords("data/names.txt")
	if err != nil {
		log.Fatal(err)
	}
	v := text.NewVocab(words)
	trainWords, valWords := text.Split(words, 0.9, 42) // same split as before

	model := nn.NewTransformer(v.Size(), text.MaxLen(words), dim, heads, blocks)
	count := 0
	for _, p := range model.Params() {
		count += len(p.Data)
	}
	fmt.Printf("parameters: %d\n", count)
	fmt.Printf("before training: val loss %.4f\n\n", evalLoss(model, v, valWords))

	adam := nn.NewAdam(model.Params())
	start := time.Now()
	running := 0.0
	for step := 1; step <= steps; step++ {
		learningRate := 0.01
		if step > slowDownAt {
			learningRate = 0.001
		}

		// 1. GUESS and SCORE a batch of whole names. Each name's loss is an
		// average over its letters, so weight it by its length, then divide by
		// the total number of letters: every prediction counts equally.
		var total *tensor.Tensor
		letters := 0
		for b := 0; b < batchSize; b++ {
			input, target := text.Sequence(trainWords[rand.Intn(len(trainWords))], v)
			loss := tensor.SoftmaxCrossEntropy(model.Forward(input), target)
			weighted := tensor.Scale(loss, float64(len(target)))
			if total == nil {
				total = weighted
			} else {
				total = tensor.Add(total, weighted)
			}
			letters += len(target)
		}
		loss := tensor.Scale(total, 1/float64(letters))

		// 2. CLEAR, 3. WORK OUT gradients, 4. NUDGE (now with Adam).
		for _, p := range model.Params() {
			p.ZeroGrad()
		}
		loss.Backward()
		adam.Step(learningRate)

		running += loss.Data[0]
		if step%1000 == 0 {
			fmt.Printf("step %4d   avg batch loss %.4f   (%v)\n",
				step, running/1000, time.Since(start).Round(time.Second))
			running = 0
		}
	}
	fmt.Printf("\ntraining time: %v\n", time.Since(start).Round(time.Second))
	fmt.Printf("val loss %.4f   (MLP: 2.1492, bigram: 2.4550)\n", evalLoss(model, v, valWords))

	// Generate names and measure them.
	r := rand.New(rand.NewSource(7))
	var generated []string
	for i := 0; i < samples; i++ {
		generated = append(generated, sample(model, v, r, 1.0, text.MaxLen(words)))
	}
	fmt.Println("\ntwenty generated names:")
	for _, name := range generated[:20] {
		fmt.Println("  " + name)
	}
	st := text.Measure(generated, words)
	fmt.Printf("\nout of %d generated names:\n", samples)
	fmt.Printf("  average length %.2f\n", st.AvgLen)
	fmt.Printf("  0-1 letters:   %d\n", st.Short)
	fmt.Printf("  12+ letters:   %d\n", st.Long)
	fmt.Printf("  triple letter: %d\n", st.Triple)
	fmt.Printf("  real names:    %d\n", st.Real)
}

// evalLoss is the average loss per letter over every word.
func evalLoss(m *nn.Transformer, v *text.Vocab, words []string) float64 {
	total, letters := 0.0, 0
	for _, w := range words {
		input, target := text.Sequence(w, v)
		loss := tensor.SoftmaxCrossEntropy(m.Forward(input), target)
		total += loss.Data[0] * float64(len(target))
		letters += len(target)
	}
	return total / float64(letters)
}

// sample makes up one name: feed in everything so far, take the scores at
// the LAST position, pick a letter, append it, and repeat until End.
func sample(m *nn.Transformer, v *text.Vocab, r *rand.Rand, temperature float64, maxLen int) string {
	ids := []int{v.Encode(text.End)}
	for len(ids) < maxLen {
		scores := m.Forward(ids)
		last := tensor.New(1, scores.Cols) // the guess for what comes next
		for c := 0; c < scores.Cols; c++ {
			last.Data[c] = scores.At(scores.Rows-1, c) / temperature
		}
		next := text.Pick(tensor.Softmax(last).Data, r)
		if next == v.Encode(text.End) {
			break
		}
		ids = append(ids, next)
	}
	name := ""
	for _, id := range ids[1:] {
		name += string(v.Decode(id))
	}
	return name
}

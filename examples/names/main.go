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
	contextLen = 3   // letters the model sees
	embedDim   = 10  // numbers per letter
	hidden     = 200 // neurons in the hidden layer
	batchSize  = 32
	steps      = 30000
	slowDownAt = 20000 // after this step, learning rate drops from 0.1 to 0.01
)

func main() {
	words, err := text.LoadWords("data/names.txt")
	if err != nil {
		log.Fatal(err)
	}
	v := text.NewVocab(words)
	trainWords, valWords := text.Split(words, 0.9, 42) // same split as the bigram
	trainX, trainY := text.Examples(trainWords, v, contextLen)
	valX, valY := text.Examples(valWords, v, contextLen)
	fmt.Printf("training examples: %d   validation examples: %d\n", len(trainY), len(valY))

	model := nn.NewCharModel(v.Size(), contextLen, embedDim, []int{hidden})
	fmt.Printf("before training: val loss %.4f   (should be near 3.30)\n\n", evalLoss(model, valX, valY))

	start := time.Now()
	running := 0.0
	for step := 1; step <= steps; step++ {
		learningRate := 0.1
		if step > slowDownAt {
			learningRate = 0.01
		}

		// Pick a random batch.
		bx := make([][]int, batchSize)
		by := make([]int, batchSize)
		for i := range bx {
			j := rand.Intn(len(trainY))
			bx[i], by[i] = trainX[j], trainY[j]
		}

		// The same four steps as always.
		loss := tensor.SoftmaxCrossEntropy(model.Forward(bx), by)
		for _, p := range model.Params() {
			p.ZeroGrad()
		}
		loss.Backward()
		for _, p := range model.Params() {
			for i := range p.Data {
				p.Data[i] -= learningRate * p.Grad[i]
			}
		}

		running += loss.Data[0]
		if step%5000 == 0 {
			fmt.Printf("step %5d   avg batch loss %.4f\n", step, running/5000)
			running = 0
		}
	}
	fmt.Printf("\ntraining time: %v\n", time.Since(start).Round(time.Second))
	fmt.Printf("train loss %.4f   val loss %.4f   (bigram val: 2.4550)\n",
		evalLoss(model, trainX, trainY), evalLoss(model, valX, valY))

	// Generate names at three temperatures, and mark any that are real names.
	real := map[string]bool{}
	for _, w := range words {
		real[w] = true
	}
	r := rand.New(rand.NewSource(7))
	for _, temperature := range []float64{1.0, 0.5, 1.5} {
		fmt.Printf("\n--- temperature %.1f\n", temperature)
		found := 0
		for i := 0; i < 20; i++ {
			name := sample(model, v, r, temperature)
			if real[name] {
				fmt.Printf("  %s  (real name)\n", name)
				found++
			} else {
				fmt.Printf("  %s\n", name)
			}
		}
		fmt.Printf("  %d of 20 are real names\n", found)
	}
}

// evalLoss is the average loss over every example, worked out in chunks of
// 5000 so memory stays small.
func evalLoss(m *nn.CharModel, x [][]int, y []int) float64 {
	total := 0.0
	for start := 0; start < len(y); start += 5000 {
		end := min(start+5000, len(y))
		loss := tensor.SoftmaxCrossEntropy(m.Forward(x[start:end]), y[start:end])
		total += loss.Data[0] * float64(end-start) // undo the average, to re-average over all
	}
	return total / float64(len(y))
}

// sample makes up one name: start from "...", predict the next letter,
// pick one at random, slide it into the context, and repeat until End.
func sample(m *nn.CharModel, v *text.Vocab, r *rand.Rand, temperature float64) string {
	context := make([]int, contextLen) // "..."
	name := ""
	for len(name) < 30 { // safety limit, in case it never picks End
		scores := m.Forward([][]int{context})
		for i := range scores.Data {
			scores.Data[i] /= temperature
		}
		next := text.Pick(tensor.Softmax(scores).Data, r)
		if next == v.Encode(text.End) {
			break
		}
		name += string(v.Decode(next))
		context = append(context[1:], next) // slide the window along
	}
	return name
}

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

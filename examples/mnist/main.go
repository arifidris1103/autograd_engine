package main

import (
	"fmt"
	"log"
	"math/rand"
	"time"

	"github.com/arifidris1103/autograd_engine/data"
	"github.com/arifidris1103/autograd_engine/nn"
	"github.com/arifidris1103/autograd_engine/tensor"
)

const (
	hidden       = 128 // neurons in the hidden layer
	batchSize    = 32  // images per nudge
	epochs       = 3   // full passes through the training set
	learningRate = 0.1
)

func main() {
	train, err := data.LoadMNIST(
		"data/mnist/train-images-idx3-ubyte.gz",
		"data/mnist/train-labels-idx1-ubyte.gz",
	)
	if err != nil {
		log.Fatal(err)
	}
	test, err := data.LoadMNIST(
		"data/mnist/t10k-images-idx3-ubyte.gz",
		"data/mnist/t10k-labels-idx1-ubyte.gz",
	)
	if err != nil {
		log.Fatal(err)
	}

	// 784 pixels → 128 hidden neurons → 10 scores (one per digit).
	model := nn.NewNetwork(data.ImageSize, []int{hidden, 10})
	fmt.Printf("before training: test accuracy %.2f%%\n\n", 100*accuracy(model, test))

	for epoch := 1; epoch <= epochs; epoch++ {
		start := time.Now()
		order := rand.Perm(train.N) // a shuffled list of 0..59999
		running := 0.0

		for b := 0; b+batchSize <= train.N; b += batchSize {
			// 1. GUESS and SCORE one batch.
			x, labels := train.Batch(order[b : b+batchSize])
			loss := tensor.SoftmaxCrossEntropy(model.Forward(x), labels)

			// 2. CLEAR.
			for _, p := range model.Params() {
				p.ZeroGrad()
			}
			// 3. WORK OUT gradients.
			loss.Backward()
			// 4. NUDGE.
			for _, p := range model.Params() {
				for i := range p.Data {
					p.Data[i] -= learningRate * p.Grad[i]
				}
			}

			step := b/batchSize + 1
			if epoch == 1 && step == 1 {
				fmt.Printf("  very first loss: %.4f   (should be near 2.30)\n", loss.Data[0])
			}
			running += loss.Data[0]
			if step%500 == 0 {
				fmt.Printf("  epoch %d  step %4d  avg loss %.4f\n", epoch, step, running/500)
				running = 0
			}
		}
		fmt.Printf("epoch %d done in %v   test accuracy %.2f%%\n\n",
			epoch, time.Since(start).Round(time.Second), 100*accuracy(model, test))
	}

	showMistakes(model, test, 5)
}

// showMistakes prints the first n test images the model gets wrong, with the
// correct label and the model's guess.
func showMistakes(model *nn.Network, d *data.Dataset, n int) {
	found := 0
	for start := 0; start < d.N && found < n; start += 1000 {
		end := min(start+1000, d.N)
		idx := make([]int, end-start)
		for i := range idx {
			idx[i] = start + i
		}
		x, labels := d.Batch(idx)
		for i, guess := range tensor.Argmax(model.Forward(x)) {
			if guess != labels[i] {
				fmt.Printf("test image %d — correct %d, guessed %d\n", idx[i], labels[i], guess)
				show(d.Image(idx[i]))
				fmt.Println()
				found++
				if found == n {
					return
				}
			}
		}
	}
}

// show prints a 28x28 image, using darker characters for darker pixels.
func show(pixels []byte) {
	shades := " .:-=+*#%@"
	for r := 0; r < 28; r++ {
		for c := 0; c < 28; c++ {
			p := pixels[r*28+c]
			fmt.Print(string(shades[int(p)*(len(shades)-1)/255]))
		}
		fmt.Println()
	}
}

// accuracy runs the model on every image in d and returns the fraction it gets
// right. It works in chunks of 1000 so memory stays small.
func accuracy(model *nn.Network, d *data.Dataset) float64 {
	correct := 0
	for start := 0; start < d.N; start += 1000 {
		end := min(start+1000, d.N)
		idx := make([]int, end-start)
		for i := range idx {
			idx[i] = start + i
		}
		x, labels := d.Batch(idx)
		for i, guess := range tensor.Argmax(model.Forward(x)) {
			if guess == labels[i] {
				correct++
			}
		}
	}
	return float64(correct) / float64(d.N)
}

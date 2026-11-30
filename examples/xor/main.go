package main

import (
	"fmt"
	"time"

	"github.com/arifidris1103/autograd_engine/autograd"
	"github.com/arifidris1103/autograd_engine/nn"
)

func main() {
	inputs := [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	targets := []float64{-1, 1, 1, -1}

	model := nn.NewMLP(2, []int{256, 1})
	learningRate := 0.1

	start := time.Now()
	for step := 0; step <= 500; step++ {
		// 1. GUESS and SCORE: run every example, add up the squared errors.
		loss := autograd.New(0)
		for i, in := range inputs {
			x := []*autograd.Value{autograd.New(in[0]), autograd.New(in[1])}
			guess := model.Forward(x)[0]
			err := guess.Sub(autograd.New(targets[i]))
			loss = loss.Add(err.Mul(err)) // squaring makes every error positive
		}

		// 2. CLEAR old gradients (otherwise += keeps piling them up).
		for _, p := range model.Params() {
			p.Grad = 0
		}

		// 3. WORK OUT gradients.
		loss.Backward()

		// 4. NUDGE each weight against its gradient.
		for _, p := range model.Params() {
			p.Data -= learningRate * p.Grad
		}

		if step%50 == 0 {
			fmt.Printf("step %3d   loss %.4f\n", step, loss.Data)
		}
	}
	fmt.Println("training time:", time.Since(start))

	// See what it learned.
	fmt.Println("\nFinal answers:")
	for i, in := range inputs {
		x := []*autograd.Value{autograd.New(in[0]), autograd.New(in[1])}
		guess := model.Forward(x)[0]
		fmt.Printf("%v → %6.3f   (want %v)\n", in, guess.Data, targets[i])
	}
}

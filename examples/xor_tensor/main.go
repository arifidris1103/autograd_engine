package main

import (
	"fmt"
	"time"

	"github.com/arifidris1103/autograd_engine/nn"
	"github.com/arifidris1103/autograd_engine/tensor"
)

func main() {
	// All four examples in one grid: 4 rows (examples) × 2 columns (inputs).
	x := tensor.FromSlice(4, 2, []float64{
		0, 0,
		0, 1,
		1, 0,
		1, 1,
	})
	target := tensor.FromSlice(4, 1, []float64{-1, 1, 1, -1})

	model := nn.NewNetwork(2, []int{4, 1})
	learningRate := 0.1

	start := time.Now()
	for step := 0; step <= 500; step++ {
		// 1. GUESS and SCORE — every example at once.
		guess := tensor.Tanh(model.Forward(x))
		err := tensor.Sub(guess, target)
		loss := tensor.Sum(tensor.Mul(err, err))

		// 2. CLEAR old gradients.
		for _, p := range model.Params() {
			p.ZeroGrad()
		}

		// 3. WORK OUT gradients.
		loss.Backward()

		// 4. NUDGE every number in every grid.
		for _, p := range model.Params() {
			for i := range p.Data {
				p.Data[i] -= learningRate * p.Grad[i]
			}
		}

		if step%50 == 0 {
			fmt.Printf("step %3d   loss %.4f\n", step, loss.Data[0])
		}
	}
	fmt.Println("training time:", time.Since(start))

	fmt.Println("\nFinal answers:")
	guess := tensor.Tanh(model.Forward(x))
	for i := 0; i < 4; i++ {
		fmt.Printf("[%v %v] → %6.3f   (want %v)\n",
			x.At(i, 0), x.At(i, 1), guess.At(i, 0), target.At(i, 0))
	}
}

package main

import (
	"fmt"
	"log"

	"github.com/arifidris1103/autograd_engine/data"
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
	fmt.Printf("training images: %d   test images: %d\n\n", train.N, test.N)

	trainCounts, testCounts := countDigits(train), countDigits(test)
	fmt.Println("digit   train    test")
	for d := 0; d < 10; d++ {
		fmt.Printf("  %d    %5d   %5d\n", d, trainCounts[d], testCounts[d])
	}
	fmt.Println()

	for i := 0; i < 3; i++ {
		fmt.Printf("image %d — label %d\n", i, train.Labels[i])
		show(train.Image(i))
	}
}

// countDigits returns how many images of each digit (0–9) the dataset holds.
func countDigits(d *data.Dataset) [10]int {
	var counts [10]int
	for _, l := range d.Labels {
		counts[l]++
	}
	return counts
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

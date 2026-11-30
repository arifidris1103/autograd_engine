package main

import (
	"fmt"
	"log"
	"math"
	"math/rand"
	"sort"

	"github.com/arifidris1103/autograd_engine/text"
)

func main() {
	words, err := text.LoadWords("data/names.txt")
	if err != nil {
		log.Fatal(err)
	}
	v := text.NewVocab(words)
	train, val := text.Split(words, 0.9, 42)
	fmt.Printf("training names: %d   validation names: %d\n\n", len(train), len(val))

	m := text.NewBigram(train, v)

	fmt.Printf("guessing evenly among %d characters: loss %.4f\n", v.Size(), math.Log(float64(v.Size())))
	fmt.Printf("bigram, training names:             loss %.4f\n", m.Loss(train, v))
	fmt.Printf("bigram, validation names:           loss %.4f\n\n", m.Loss(val, v))

	// Which letters most often start a name?
	start := m.Probs[v.Encode(text.End)]
	order := make([]int, v.Size())
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return start[order[i]] > start[order[j]] })
	fmt.Print("most likely first letters: ")
	for _, i := range order[:5] {
		fmt.Printf("%c %.1f%%   ", v.Decode(i), 100*start[i])
	}

	fmt.Println("\n\nten made-up names:")
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 10; i++ {
		fmt.Println("  " + m.Sample(v, r))
	}
}

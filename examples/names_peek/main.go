package main

import (
	"fmt"
	"log"

	"github.com/arifidris1103/autograd_engine/text"
)

func main() {
	words, err := text.LoadWords("data/names.txt")
	if err != nil {
		log.Fatal(err)
	}
	v := text.NewVocab(words)

	fmt.Printf("names: %d\n", len(words))
	fmt.Printf("vocabulary (%d characters): ", v.Size())
	for i := 0; i < v.Size(); i++ {
		fmt.Print(string(v.Decode(i)))
	}
	fmt.Println()

	contexts, targets := text.Examples(words, v, 3)
	fmt.Printf("training examples: %d\n\n", len(targets))

	fmt.Printf("examples from %q:\n", words[0])
	for i := 0; i <= len(words[0]); i++ {
		fmt.Printf("  %s → %c\n", decode(v, contexts[i]), v.Decode(targets[i]))
	}
}

// decode turns a list of numbers back into a string.
func decode(v *text.Vocab, ids []int) string {
	s := ""
	for _, id := range ids {
		s += string(v.Decode(id))
	}
	return s
}

package text

import (
	"fmt"
	"os"
	"sort"
	"strings"
)

// End marks the start and end of every word. It is always number 0.
const End = '.'

// LoadWords reads a file with one word per line.
func LoadWords(path string) ([]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return strings.Fields(string(b)), nil
}

// Vocab turns characters into numbers and back.
type Vocab struct {
	chars []rune       // number → character
	index map[rune]int // character → number
}

// NewVocab collects every character used in words. End is number 0;
// the rest follow in alphabetical order.
func NewVocab(words []string) *Vocab {
	seen := map[rune]bool{}
	for _, w := range words {
		for _, ch := range w {
			seen[ch] = true
		}
	}
	var letters []rune
	for ch := range seen {
		letters = append(letters, ch)
	}
	sort.Slice(letters, func(i, j int) bool { return letters[i] < letters[j] })

	v := &Vocab{chars: append([]rune{End}, letters...), index: map[rune]int{}}
	for i, ch := range v.chars {
		v.index[ch] = i
	}
	return v
}

// Size is how many different characters there are, including End.
func (v *Vocab) Size() int { return len(v.chars) }

// Encode turns a character into its number.
func (v *Vocab) Encode(ch rune) int {
	i, ok := v.index[ch]
	if !ok {
		panic(fmt.Sprintf("Encode: %q is not in the vocabulary", ch))
	}
	return i
}

// Decode turns a number back into its character.
func (v *Vocab) Decode(i int) rune { return v.chars[i] }

// Examples cuts every word into (last few characters → next character) pairs.
// With contextLen 3, "emma" gives:  ... → e,  ..e → m,  .em → m,  emm → a,  mma → .
func Examples(words []string, v *Vocab, contextLen int) (contexts [][]int, targets []int) {
	for _, w := range words {
		context := make([]int, contextLen) // starts as all End: "..."
		for _, ch := range w + string(End) {
			next := v.Encode(ch)
			contexts = append(contexts, append([]int(nil), context...)) // save a copy
			targets = append(targets, next)
			context = append(context[1:], next) // slide the window along by one
		}
	}
	return contexts, targets
}

// Sequence turns a word into the transformer's input and targets:
// "emma" → input ". e m m a", target "e m m a ." (the input shifted by one).
func Sequence(word string, v *Vocab) (input, target []int) {
	input = []int{v.Encode(End)}
	for _, ch := range word {
		input = append(input, v.Encode(ch))
	}
	target = append(append([]int(nil), input[1:]...), v.Encode(End))
	return input, target
}

// MaxLen is the longest sequence any word needs: its letters plus End.
func MaxLen(words []string) int {
	longest := 0
	for _, w := range words {
		longest = max(longest, len([]rune(w))+1)
	}
	return longest
}

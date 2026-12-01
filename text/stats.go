package text

// SampleStats counts the things we've been checking in generated names.
type SampleStats struct {
	AvgLen float64 // average length
	Short  int     // 0 or 1 letters long
	Long   int     // 12 or more letters long
	Triple int     // contain the same letter three times in a row
	Real   int     // exactly match a name in the dataset
}

// Measure checks a list of generated names against the real ones.
func Measure(samples, realWords []string) SampleStats {
	real := map[string]bool{}
	for _, w := range realWords {
		real[w] = true
	}
	var st SampleStats
	total := 0
	for _, s := range samples {
		r := []rune(s)
		total += len(r)
		if len(r) <= 1 {
			st.Short++
		}
		if len(r) >= 12 {
			st.Long++
		}
		if real[s] {
			st.Real++
		}
		for i := 2; i < len(r); i++ {
			if r[i] == r[i-1] && r[i] == r[i-2] {
				st.Triple++
				break
			}
		}
	}
	st.AvgLen = float64(total) / float64(len(samples))
	return st
}

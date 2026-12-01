package text

import "testing"

func TestMeasure(t *testing.T) {
	st := Measure([]string{"l", "emma", "aaab", "abcdefghijkl"}, []string{"emma"})
	if st.Short != 1 || st.Long != 1 || st.Triple != 1 || st.Real != 1 {
		t.Errorf("got %+v, want Short 1, Long 1, Triple 1, Real 1", st)
	}
	if st.AvgLen != 5.25 { // (1 + 4 + 4 + 12) / 4
		t.Errorf("AvgLen = %v, want 5.25", st.AvgLen)
	}
}

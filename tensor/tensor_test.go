package tensor

import "testing"

// sameGrid fails the test if two grids differ in size or in any number.
func sameGrid(t *testing.T, got, want *Tensor) {
	t.Helper()
	if got.Rows != want.Rows || got.Cols != want.Cols {
		t.Fatalf("size %dx%d, want %dx%d", got.Rows, got.Cols, want.Rows, want.Cols)
	}
	for i := range want.Data {
		if got.Data[i] != want.Data[i] {
			t.Errorf("position %d: got %v, want %v", i, got.Data[i], want.Data[i])
		}
	}
}

func TestAt(t *testing.T) {
	g := FromSlice(2, 3, []float64{1, 2, 3, 4, 5, 6})
	if g.At(1, 2) != 6 {
		t.Errorf("At(1,2) = %v, want 6", g.At(1, 2))
	}
}

func TestMatMul(t *testing.T) {
	a := FromSlice(2, 2, []float64{1, 2, 3, 4})
	b := FromSlice(2, 2, []float64{5, 6, 7, 8})
	// Row 0: 1*5+2*7=19, 1*6+2*8=22.  Row 1: 3*5+4*7=43, 3*6+4*8=50
	sameGrid(t, MatMul(a, b), FromSlice(2, 2, []float64{19, 22, 43, 50}))
}

func TestMatMulDifferentSizes(t *testing.T) {
	a := FromSlice(1, 3, []float64{1, 2, 3})          // 1×3
	b := FromSlice(3, 2, []float64{1, 0, 0, 1, 1, 1}) // 3×2
	// 1*1+2*0+3*1=4,  1*0+2*1+3*1=5
	sameGrid(t, MatMul(a, b), FromSlice(1, 2, []float64{4, 5}))
}

func TestAddRow(t *testing.T) {
	g := FromSlice(2, 2, []float64{1, 2, 3, 4})
	bias := FromSlice(1, 2, []float64{10, 20})
	sameGrid(t, AddRow(g, bias), FromSlice(2, 2, []float64{11, 22, 13, 24}))
}

func TestTranspose(t *testing.T) {
	g := FromSlice(2, 3, []float64{1, 2, 3, 4, 5, 6})
	sameGrid(t, Transpose(g), FromSlice(3, 2, []float64{1, 4, 2, 5, 3, 6}))
}

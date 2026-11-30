package tensor

import (
	"fmt"
	"math"
)

// Tensor is a grid of numbers that remembers how it was made.
type Tensor struct {
	Rows, Cols int
	Data       []float64 // the numbers, row by row
	Grad       []float64 // one gradient per number, same layout as Data

	children []*Tensor // the grids this one was made from
	backward func()    // passes this grid's gradients back to its children
}

// New makes a grid filled with zeros.
func New(rows, cols int) *Tensor {
	return &Tensor{
		Rows: rows, Cols: cols,
		Data: make([]float64, rows*cols),
		Grad: make([]float64, rows*cols),
	}
}

// FromSlice makes a grid from numbers you already have, given row by row.
func FromSlice(rows, cols int, data []float64) *Tensor {
	if len(data) != rows*cols {
		panic(fmt.Sprintf("FromSlice: got %d numbers, need %d", len(data), rows*cols))
	}
	return &Tensor{Rows: rows, Cols: cols, Data: data, Grad: make([]float64, rows*cols)}
}

func (t *Tensor) At(r, c int) float64     { return t.Data[r*t.Cols+c] }
func (t *Tensor) Set(r, c int, v float64) { t.Data[r*t.Cols+c] = v }

// ZeroGrad sets every gradient back to 0 (step 2 of the training loop).
func (t *Tensor) ZeroGrad() {
	for i := range t.Grad {
		t.Grad[i] = 0
	}
}

// ---------- small helpers ----------

// gradGrid wraps t's gradients as a grid, so we can matrix-multiply them.
func (t *Tensor) gradGrid() *Tensor {
	return &Tensor{Rows: t.Rows, Cols: t.Cols, Data: t.Grad}
}

// addInto adds src into dst, number by number.
func addInto(dst, src []float64) {
	for i := range src {
		dst[i] += src[i]
	}
}

func sameSize(name string, a, b *Tensor) {
	if a.Rows != b.Rows || a.Cols != b.Cols {
		panic(fmt.Sprintf("%s: %dx%d and %dx%d must be the same size",
			name, a.Rows, a.Cols, b.Rows, b.Cols))
	}
}

// matmul only does the multiplication, with no gradient tracking.
// The backward functions use it so they don't build extra graph.
func matmul(a, b *Tensor) *Tensor {
	if a.Cols != b.Rows {
		panic(fmt.Sprintf("MatMul: %dx%d times %dx%d — inner sizes must match",
			a.Rows, a.Cols, b.Rows, b.Cols))
	}
	out := New(a.Rows, b.Cols)
	for i := 0; i < a.Rows; i++ {
		for j := 0; j < b.Cols; j++ {
			sum := 0.0
			for p := 0; p < a.Cols; p++ {
				sum += a.At(i, p) * b.At(p, j)
			}
			out.Set(i, j, sum)
		}
	}
	return out
}

// ---------- operations that remember ----------

// MatMul multiplies a (n×k) by b (k×m), giving n×m.
func MatMul(a, b *Tensor) *Tensor {
	out := matmul(a, b)
	out.children = []*Tensor{a, b}
	out.backward = func() {
		g := out.gradGrid()
		addInto(a.Grad, matmul(g, Transpose(b)).Data) // grad A = grad C × Bᵀ
		addInto(b.Grad, matmul(Transpose(a), g).Data) // grad B = Aᵀ × grad C
	}
	return out
}

// AddRow adds the one-row grid `row` (the biases) to every row of t.
func AddRow(t, row *Tensor) *Tensor {
	if row.Rows != 1 || row.Cols != t.Cols {
		panic(fmt.Sprintf("AddRow: need a 1x%d row, got %dx%d", t.Cols, row.Rows, row.Cols))
	}
	out := New(t.Rows, t.Cols)
	for r := 0; r < t.Rows; r++ {
		for c := 0; c < t.Cols; c++ {
			out.Set(r, c, t.At(r, c)+row.At(0, c))
		}
	}
	out.children = []*Tensor{t, row}
	out.backward = func() {
		for r := 0; r < out.Rows; r++ {
			for c := 0; c < out.Cols; c++ {
				g := out.Grad[r*out.Cols+c]
				t.Grad[r*t.Cols+c] += g
				row.Grad[c] += g // the bias was used in every row, so shares add up
			}
		}
	}
	return out
}

// Tanh squashes every number in the grid.
func Tanh(a *Tensor) *Tensor {
	out := New(a.Rows, a.Cols)
	for i, v := range a.Data {
		out.Data[i] = math.Tanh(v)
	}
	out.children = []*Tensor{a}
	out.backward = func() {
		for i, t := range out.Data {
			a.Grad[i] += (1 - t*t) * out.Grad[i]
		}
	}
	return out
}

// ReLU keeps positive numbers and turns everything else into 0.
func ReLU(a *Tensor) *Tensor {
	out := New(a.Rows, a.Cols)
	for i, v := range a.Data {
		if v > 0 {
			out.Data[i] = v
		}
	}
	out.children = []*Tensor{a}
	out.backward = func() {
		for i, v := range a.Data {
			if v > 0 { // gradient passes through only where the input was positive
				a.Grad[i] += out.Grad[i]
			}
		}
	}
	return out
}

// Sub subtracts b from a, number by number.
func Sub(a, b *Tensor) *Tensor {
	sameSize("Sub", a, b)
	out := New(a.Rows, a.Cols)
	for i := range a.Data {
		out.Data[i] = a.Data[i] - b.Data[i]
	}
	out.children = []*Tensor{a, b}
	out.backward = func() {
		for i, g := range out.Grad {
			a.Grad[i] += g
			b.Grad[i] -= g // b was subtracted, so its gradient is flipped
		}
	}
	return out
}

// Mul multiplies a and b number by number. (Not a matrix multiply!)
func Mul(a, b *Tensor) *Tensor {
	sameSize("Mul", a, b)
	out := New(a.Rows, a.Cols)
	for i := range a.Data {
		out.Data[i] = a.Data[i] * b.Data[i]
	}
	out.children = []*Tensor{a, b}
	out.backward = func() {
		for i, g := range out.Grad {
			a.Grad[i] += b.Data[i] * g
			b.Grad[i] += a.Data[i] * g
		}
	}
	return out
}

// Sum adds up every number into a 1×1 grid (used to make the loss).
func Sum(a *Tensor) *Tensor {
	out := New(1, 1)
	for _, v := range a.Data {
		out.Data[0] += v
	}
	out.children = []*Tensor{a}
	out.backward = func() {
		for i := range a.Grad {
			a.Grad[i] += out.Grad[0]
		}
	}
	return out
}

// Transpose flips t across its diagonal: row r, column c becomes row c, column r.
// Like matmul, it does no gradient tracking — MatMul's backward uses it.
func Transpose(t *Tensor) *Tensor {
	out := New(t.Cols, t.Rows) // flipped shape
	for r := 0; r < t.Rows; r++ {
		for c := 0; c < t.Cols; c++ {
			out.Set(c, r, t.At(r, c)) // mirrored spot
		}
	}
	return out
}

// Backward works out the gradient of every grid that led to t.
// t must be 1×1 (a single number, like the loss).
func (t *Tensor) Backward() {
	if t.Rows != 1 || t.Cols != 1 {
		panic(fmt.Sprintf("Backward: call it on a 1x1 grid like the loss, got %dx%d", t.Rows, t.Cols))
	}
	var order []*Tensor
	visited := map[*Tensor]bool{}
	var visit func(n *Tensor)
	visit = func(n *Tensor) {
		if visited[n] {
			return
		}
		visited[n] = true
		for _, child := range n.children {
			visit(child)
		}
		order = append(order, n)
	}
	visit(t)

	t.Grad[0] = 1
	for i := len(order) - 1; i >= 0; i-- {
		if order[i].backward != nil { // starting grids have no backward function
			order[i].backward()
		}
	}
}

// Softmax turns each row of scores into probabilities that add up to 1.
// Like Transpose, it does no gradient tracking: we use it for reading answers.
func Softmax(a *Tensor) *Tensor {
	out := New(a.Rows, a.Cols)
	for r := 0; r < a.Rows; r++ {
		row := a.Data[r*a.Cols : (r+1)*a.Cols]

		biggest := row[0]
		for _, v := range row {
			if v > biggest {
				biggest = v
			}
		}

		total := 0.0
		for c, v := range row {
			e := math.Exp(v - biggest) // subtract the biggest so exp can't overflow
			out.Data[r*a.Cols+c] = e
			total += e
		}
		for c := 0; c < a.Cols; c++ {
			out.Data[r*a.Cols+c] /= total
		}
	}
	return out
}

// SoftmaxCrossEntropy turns each row of scores into probabilities and returns
// the average of -log(probability of the correct answer) as a 1×1 loss.
// labels[r] is the correct column for row r.
func SoftmaxCrossEntropy(scores *Tensor, labels []int) *Tensor {
	if len(labels) != scores.Rows {
		panic(fmt.Sprintf("SoftmaxCrossEntropy: %d rows but %d labels", scores.Rows, len(labels)))
	}
	probs := Softmax(scores)
	n := float64(scores.Rows)

	out := New(1, 1)
	for r, label := range labels {
		if label < 0 || label >= scores.Cols {
			panic(fmt.Sprintf("SoftmaxCrossEntropy: label %d out of range 0..%d", label, scores.Cols-1))
		}
		out.Data[0] -= math.Log(probs.At(r, label))
	}
	out.Data[0] /= n // average, not sum

	out.children = []*Tensor{scores}
	out.backward = func() {
		g := out.Grad[0] / n
		for r, label := range labels {
			for c := 0; c < scores.Cols; c++ {
				p := probs.At(r, c)
				if c == label {
					p -= 1 // the correct answer: probability - 1
				}
				scores.Grad[r*scores.Cols+c] += p * g
			}
		}
	}
	return out
}

// Argmax returns, for each row, the column with the biggest number:
// the network's guess.
func Argmax(a *Tensor) []int {
	guesses := make([]int, a.Rows)
	for r := 0; r < a.Rows; r++ {
		best := 0
		for c := 1; c < a.Cols; c++ {
			if a.At(r, c) > a.At(r, best) {
				best = c
			}
		}
		guesses[r] = best
	}
	return guesses
}

// Embed looks up one row of table for every id, and lays each example's rows
// side by side. table is vocab × dim; ids has one list per example.
// With 3 ids per example, the result is examples × (3 × dim).
func Embed(table *Tensor, ids [][]int) *Tensor {
	n, perRow, dim := len(ids), len(ids[0]), table.Cols
	out := New(n, perRow*dim)
	for r, row := range ids {
		if len(row) != perRow {
			panic(fmt.Sprintf("Embed: example %d has %d ids, expected %d", r, len(row), perRow))
		}
		for k, id := range row {
			if id < 0 || id >= table.Rows {
				panic(fmt.Sprintf("Embed: id %d out of range 0..%d", id, table.Rows-1))
			}
			start := r*perRow*dim + k*dim
			copy(out.Data[start:start+dim], table.Data[id*dim:(id+1)*dim])
		}
	}
	out.children = []*Tensor{table}
	out.backward = func() {
		for r, row := range ids {
			for k, id := range row {
				start := r*perRow*dim + k*dim
				for j := 0; j < dim; j++ {
					table.Grad[id*dim+j] += out.Grad[start+j] // shares add up per letter
				}
			}
		}
	}
	return out
}

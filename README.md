# autograd_engine

A neural network engine written from scratch in Go, using only the standard library.

It includes reverse-mode automatic differentiation (autograd), a tensor type, layers, a training loop and data loaders. Built on it:

- a digit classifier that reaches **97.19% test accuracy on MNIST**
- a character-level language model that invents new names, cutting validation loss from **2.4550** (a counting baseline) to **2.1492**
- a small **transformer** with multi-head self-attention and an Adam optimiser, reaching **2.0753** on the same task

## Results

### MNIST (handwritten digits)

Network: 784 pixels → 128 ReLU neurons → 10 scores. Mini-batch gradient descent, batch size 32, learning rate 0.1.

| | Test accuracy |
|---|---|
| Before training | 6.03% (chance level) |
| After epoch 1 | 94.62% |
| After epoch 2 | 96.46% |
| After epoch 3 | **97.19%** |

About 32 seconds per epoch on a MacBook Air (Apple silicon).

Most of the remaining mistakes are digits that share shapes, such as a 5 whose bottom closes into a loop (read as 6), or a 9 whose tail curls into a second loop (read as 8).

### Speed: scalar engine vs tensor engine

The same XOR training (500 steps) on the first engine, which stores one object per number, and on the second, which stores grids of numbers:

| Hidden layer width | Scalar engine | Tensor engine | Speed-up |
|---|---|---|---|
| 4 | 12.0 ms | 1.49 ms | ~8× |
| 256 | 459 ms | 17.1 ms | ~27× |

The gap grows with network size: the scalar engine creates a new object and closure for every arithmetic operation, while the tensor engine creates about nine grids per step regardless of width.

### Character-level language model (names)

Trained on 32,033 English first names to predict the next letter from the previous three. Every model is measured on the same 10% of names held back from training.

| Model | Validation loss |
|---|---|
| Guessing evenly among 27 characters | 3.2958 |
| Bigram (counting letter pairs) | 2.4550 |
| Neural model, 1 letter of context | 2.4572 |
| **Neural model, 3 letters of context** | **2.1492** |

Network: 3 letters → 10-number embedding each → 200 ReLU neurons → 27 scores. 30,000 steps, batch size 32, learning rate 0.1 dropping to 0.01 for the last 10,000 steps. About 53 seconds of training.

Some names it invented: *camariyah, daleigh, kashana, dalanna, zaylera, veston*.

### Transformer (names)

The same task and the same held-back names, now with a transformer that reads the whole name so far instead of a fixed window of 3 letters.

| Model | Parameters | Validation loss |
|---|---|---|
| Bigram (counting) | 729 (a 27 × 27 table) | 2.4550 |
| MLP, 3 letters of context | 11,897 | 2.1492 |
| **Transformer, 1 block, 4 heads** | **14,747** | **2.0753** |

The transformer is only about 25% bigger than the MLP; the improvement comes from what it can look at, not from size. Training: 9,000 steps of Adam, batch of 32 names, learning rate 0.01 dropping to 0.001 for the last 3,000 steps. About 2 minutes 40 seconds on a MacBook Air.

Some names it invented: *farigan, aylenia, callynn, haydyn, jevawyn, kyliana*.

## Project layout

```
autograd/   scalar autograd: a Value that remembers how it was computed
tensor/     2-D tensors with autograd: MatMul, AddRow, Add, Scale, Transpose,
            ReLU, Tanh, Sub, Mul, Sum, Embed, ConcatCols, CausalSoftmax,
            SoftmaxCrossEntropy, plus Softmax and Argmax for reading results
nn/         a scalar MLP (nn.go), a tensor-based Dense/Network (dense.go),
            a character-level MLP (charmodel.go), a transformer (transformer.go)
            and the Adam optimiser (adam.go)
data/       MNIST loader (reads the original gzipped IDX files)
text/       vocabulary, next-character examples, whole-name sequences,
            train/validation split, bigram model, statistics for generated names
examples/   runnable programs: xor, xor_tensor, mnist_peek, mnist,
            names_peek, bigram, names, transformer
```

## Running it

```bash
# run every test, including the numerical gradient checks
go test ./...

# XOR on both engines
go run ./examples/xor
go run ./examples/xor_tensor

# MNIST: download the data first (see below)
go run ./examples/mnist_peek   # print a few digits as text art
go run ./examples/mnist        # train and report test accuracy

# names: download the data first (see below)
go run ./examples/names_peek   # vocabulary and example training pairs
go run ./examples/bigram       # counting baseline and its made-up names
go run ./examples/names        # train the neural model and generate names
go run ./examples/transformer  # train the transformer, generate and measure names
```

**Getting MNIST.** The data isn't committed. Download the four files into `data/mnist/`:

```bash
mkdir -p data/mnist && cd data/mnist
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -fL -o $f.gz https://storage.googleapis.com/cvdf-datasets/mnist/$f.gz
done
cd ../..
```

If you already have Keras's `mnist.npz`, `python examples/convert_mnist.py` writes the same four files from it.

**Getting the names.**

```bash
curl -fL -o data/names.txt https://raw.githubusercontent.com/karpathy/makemore/master/names.txt
```

## How it's tested

Every operation is checked two ways:

1. **Hand-worked examples.** Small cases where the gradient can be worked out on paper, such as `y = a·b + c`, `a²`, `tanh(a·b)`, and softmax cross-entropy on `[2, 0]`.
2. **Numerical gradient checks.** On a small random network, each number is nudged up and down by 0.00001 and the change in loss is compared with the gradient autograd computes. This check runs over every weight, bias and input.

Each check was also tested by **breaking the code on purpose** to confirm it fails.

## Milestones and what I learned

### 1. Scalar autograd

A `Value` type that holds one number, remembers which values produced it, and can pass gradients backwards using two rules: addition passes the gradient through, and multiplication gives each side the gradient times the other side.

**Bug found:** my first `Tanh` didn't record its input as a child. A test of `tanh(a)` on its own still passed by luck, because the output's own backward function always runs. A test of `tanh(a·b)` showed the gradient stopping at `tanh`, giving 0 for `a` and `b`. A test only proves something if it can fail.

### 2. A multilayer perceptron learns XOR

Neurons, layers and the four-step training loop: guess, clear gradients, backpropagate, nudge. Experiments:

- **One hidden neuron:** the loss gets stuck at 2.68. One neuron can only draw one straight line, so the network lumps three inputs together and answers 0.332 for all of them, the average of their targets (−1 + 1 + 1) / 3.
- **Learning rate 1.0:** the loss jumps to exactly 8.0 and freezes. The network overshoots, every `tanh` saturates at +1, and the gradient `1 − t²` becomes 0.
- **Learning rate 0.01:** it works, but about 10× more slowly.
- **Forgetting to clear gradients:** on XOR with targets ±1 it *seemed* to help, because accumulated gradients act like unlimited momentum and the ideal weights for ±1 targets are infinitely large. With targets ±0.5 the same bug made the loss bounce and never settle. A bug can look like a feature on one problem.

### 3. Numerical gradient check

A test that compares autograd with "nudge each weight and watch the loss" for every parameter. I broke the multiplication rule for one side on purpose: every weight failed and every bias passed, which pointed straight at the broken line, because inside a neuron the weight is always that side of the multiply.

### 4. Tensor engine

Rewrote the engine around 2-D grids. The one genuinely new gradient rule is matrix multiplication: grad A = grad C × Bᵀ and grad B = Aᵀ × grad C. The shapes only fit one way, which makes the rule easy to reconstruct.

Breaking the bias rule (`=` instead of `+=`) made only the biases fail the gradient check, since each bias is used in every row of a batch and its shares must add up.

Wide networks exposed **saturation**: at width 256 with weights between −1 and 1, the loss froze at exactly 4 or 8.

### 5. MNIST

- **Weight scaling:** starting weights scaled by 1/√(inputs). In 10 runs at width 256, scaling alone never trained and a lower learning rate alone trained 2 times out of 10. Both together trained every time.
- **ReLU:** at width 256, ReLU reached loss 0.031 against tanh's 0.074 in the same number of steps. At width 4 it got stuck in 2 runs out of 5 because of **dead neurons**: when a neuron's output is 0 for every input, its gradient is also 0 and it never recovers. The stuck losses (2.67 and 2.00) were exactly what lumping the inputs together predicts.
- **Softmax cross-entropy:** the combined gradient is simply probability − 1 for the correct class and probability for the others. A network that knows nothing starts at −log(0.1) ≈ 2.30, and my first loss was 2.3068.

### 6. A character-level language model

The same job a large language model does, at a tiny scale: look at what came before and predict what comes next, then generate text one character at a time.

- **Baseline first.** A bigram model just counts which letter follows which. It needs no training and sets the bar: validation loss 2.4550. Without smoothing (starting every count at 1), its validation loss is infinite, because some letter pairs in the held-back names never appear in the training names, and −log(0) is infinity.
- **Embeddings.** Each letter gets a learned row of 10 numbers instead of an arbitrary ID. The new `Embed` operation looks rows up and lays them side by side; its gradient copies back to the row it came from, and shares add up when a letter repeats. It's equivalent to multiplying a one-hot vector by a weight grid, without the multiplications by zero.
- **Where the improvement came from.** With 1 letter of context the neural model scored 2.4572, the same as counting. All of the gain to 2.1492 came from the extra context, not from the network itself.
- **Learning-rate decay.** Dropping from 0.1 to 0.01 for the final third improved validation loss from 2.1740 to 2.1492.
- **Temperature.** Dividing scores by the temperature before softmax controls variety. At 0.1 every name started with `a` and the same few names repeated; at 0.5, 11 of 20 were real names; at 1.5 names became long and strange, because flattening the probabilities takes probability away from "end of name" at exactly the points where a name should stop.
- **What context fixes, and what it doesn't.** Over 1,000 generated names each:

  | Problem | Bigram | Neural (3 letters) | Real names |
  |---|---|---|---|
  | Names of 0–1 letters | 142 | 0 | 0 |
  | Triple letters, like `eee` | 10 | 0 | 0 |
  | Names of 12+ letters | 151 | 53 | 2 |

  Three letters of context fix the first two, because the model can see that it's at the start of a name or has already repeated a letter. Long names only partly improve: a 3-letter window can't see how long the name already is. That is the problem attention, in milestone 7, is designed to solve.

### 7. A transformer

Every position looks back at **all** earlier positions and decides how much each one matters. Each position produces a *query* (what it's looking for), a *key* (what it contains) and a *value* (what it passes on); a query-key match decides how much of each value to take. As grid operations: scores = Q × Kᵀ ÷ √(head size), weights = CausalSoftmax(scores), output = weights × V.

- **New operations:** `Add`, `Scale`, `Transpose` with gradients, `ConcatCols` and `CausalSoftmax`, all covered by one gradient check that builds a two-head attention layer with a residual connection. Softmax followed by something other than cross-entropy needs the general softmax gradient: probability × (gradient − the probability-weighted average gradient in that row).
- **No peeking.** Position *i* may only attend to positions 0..*i*, or it could read its own answer during training. A behaviour test checks that changing a later letter leaves earlier outputs exactly unchanged. Swapping in ordinary softmax made it fail at position 0, which in the real model can only see itself.
- **Position embeddings.** Attention takes a weighted average, and an average ignores order, so without positions the model couldn't tell `ana` from `naa`. Each position gets its own learned row, added to the letter's row.
- **Whole names as sequences.** Input `.emma`, target `emma.`: the same five predictions as the MLP, done in one pass, so the losses stay directly comparable.
- **Block structure.** 4 heads of 8 numbers side by side, a projection, and a feed-forward network (32 → 128 → 32), each added onto its input through a residual connection, so information is added to rather than replaced, and gradients get a direct path back.
- **Adam.** Plain gradient descent was too slow on the transformer: after 2,000 steps it reached 2.2792, against 2.1120 with Adam. Adam keeps, for every number, a running average of its gradients (momentum, which forgets 10% per step, unlike the milestone 2 bug that never forgot) and of its squared gradients (so each number gets its own step size). On the first step every number moves by exactly the learning rate, whatever its gradient size.
- **What it fixed.** Over 1,000 generated names each:

  | | Bigram | MLP | Transformer | Real names |
  |---|---|---|---|---|
  | Names of 0–1 letters | 142 | 0 | 2 | 0 |
  | Triple letters | 10 | 0 | 1 | 0 |
  | Names of 12+ letters | 151 | 53 | **0** | 2 |

  Seeing the whole name, the transformer stopped producing over-long names. A couple of very short names and triple letters still appear by chance in 1,000 samples.

## Roadmap

- [x] 1. Scalar autograd
- [x] 2. MLP learns XOR
- [x] 3. Numerical gradient check
- [x] 4. Tensor engine
- [x] 5. MNIST: 97.19%
- [x] 6. Character-level model: validation loss 2.1492 vs 2.4550 for counting
- [x] 7. Transformer with multi-head self-attention: validation loss 2.0753
- [ ] Faster matrix multiply (benchmarks, cache-friendly loops, goroutines)

## Acknowledgements

Inspired by Matteo Madeddu's post [Build a multilayer perceptron with Golang](https://madeddu.xyz/posts/neuralnetwork/). This project takes a different design (autograd and tensors rather than per-neuron structs) and is written independently.

The names dataset comes from Andrej Karpathy's [makemore](https://github.com/karpathy/makemore).

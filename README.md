# autograd_engine

A neural network engine written from scratch in Go, using only the standard library.

It includes reverse-mode automatic differentiation (autograd), a tensor type, layers, a training loop and an MNIST data loader. Trained on handwritten digits, it reaches **97.19% test accuracy on MNIST**.

The long-term goal is a small character-level language model and then a tiny transformer, all built on this engine.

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

## Project layout

```
autograd/   scalar autograd: a Value that remembers how it was computed
tensor/     2-D tensors with autograd: MatMul, AddRow, ReLU, Tanh,
            Sub, Mul, Sum, SoftmaxCrossEntropy, plus Softmax, Argmax, Transpose
nn/         layers: a scalar MLP (nn.go) and a tensor-based Dense/Network (dense.go)
data/       MNIST loader (reads the original gzipped IDX files)
examples/   runnable programs: xor, xor_tensor, mnist_peek, mnist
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

## Roadmap

- [x] 1. Scalar autograd
- [x] 2. MLP learns XOR
- [x] 3. Numerical gradient check
- [x] 4. Tensor engine
- [x] 5. MNIST: 97.19%
- [ ] 6. Character-level model that predicts the next letter
- [ ] 7. Tiny transformer with self-attention
- [ ] Faster matrix multiply (benchmarks, cache-friendly loops, goroutines)

## Acknowledgements

Inspired by Matteo Madeddu's post [Build a multilayer perceptron with Golang](https://madeddu.xyz/posts/neuralnetwork/). This project takes a different design (autograd and tensors rather than per-neuron structs) and is written independently.

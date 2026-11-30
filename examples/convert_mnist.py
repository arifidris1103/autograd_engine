# Turns Keras's mnist.npz into the four .gz files our Go loader reads.
import gzip, os, struct
import numpy as np

d = np.load(os.path.expanduser("~/.keras/datasets/mnist.npz"))
out = "data/mnist"
os.makedirs(out, exist_ok=True)

def write_images(name, x):
    with gzip.open(f"{out}/{name}.gz", "wb") as f:
        f.write(struct.pack(">IIII", 2051, len(x), 28, 28))  # header
        f.write(x.astype(np.uint8).tobytes())                 # pixels

def write_labels(name, y):
    with gzip.open(f"{out}/{name}.gz", "wb") as f:
        f.write(struct.pack(">II", 2049, len(y)))             # header
        f.write(y.astype(np.uint8).tobytes())                 # labels

write_images("train-images-idx3-ubyte", d["x_train"])
write_labels("train-labels-idx1-ubyte", d["y_train"])
write_images("t10k-images-idx3-ubyte", d["x_test"])
write_labels("t10k-labels-idx1-ubyte", d["y_test"])
print("done")
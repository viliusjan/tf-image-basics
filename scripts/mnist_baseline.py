"""Baselines for the MNIST table: majority class and softmax regression (no hidden layer).

Same data, split and training settings as mnist-numpy/mnist.py (seed 42, 5,000 validation
images, mini-batch SGD, 20 epochs, batch 64, lr 0.3); nothing tuned. The test set is
evaluated once, at the end.
Usage: python scripts/mnist_baseline.py --test
"""
import argparse
import numpy as np
import tensorflow as tf

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch-size", type=int, default=64)
parser.add_argument("--lr", type=float, default=0.3)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--test", action="store_true")
args = parser.parse_args()
np.random.seed(args.seed)

# Same loading and split as mnist.py, so the validation images are the same.
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
perm = np.random.permutation(len(x_train))
x_train, y_train = x_train[perm].reshape(-1, 784), y_train[perm]
X_dev, Y_dev = x_train[:5000].T / 255.0, y_train[:5000]
X_train, Y_train = x_train[5000:].T / 255.0, y_train[5000:]
X_test, Y_test = x_test.reshape(-1, 784).T / 255.0, y_test

# 1. Majority class: always predict the most frequent training label.
majority = np.bincount(Y_train).argmax()
print(f"Majority class: {majority}; validation {np.mean(Y_dev == majority) * 100:.2f}%")


# 2. Softmax regression: logits = W x + b, cross-entropy loss, gradient (p - y) x^T / m.
def probs(W, b, X):
    Z = W @ X + b
    E = np.exp(Z - Z.max(axis=0, keepdims=True))
    return E / E.sum(axis=0, keepdims=True)


def grads(W, b, X, Y):
    D = probs(W, b, X)
    D[Y, np.arange(Y.size)] -= 1
    return D @ X.T / Y.size, D.mean(axis=1, keepdims=True)


def loss(W, b, X, Y):
    return -np.mean(np.log(probs(W, b, X)[Y, np.arange(Y.size)]))


# Self-check: analytic gradient against a finite difference on a few entries.
rng = np.random.default_rng(0)
Wc, bc = rng.normal(0, 0.01, (10, 784)), np.zeros((10, 1))
Xc, Yc = X_train[:, :32], Y_train[:32]
gW, _ = grads(Wc, bc, Xc, Yc)
for _ in range(3):
    i, j, e = rng.integers(10), rng.integers(784), 1e-5
    Wc[i, j] += e; lp = loss(Wc, bc, Xc, Yc); Wc[i, j] -= 2 * e; lm = loss(Wc, bc, Xc, Yc); Wc[i, j] += e
    assert abs(gW[i, j] - (lp - lm) / (2 * e)) < 1e-6, "softmax regression gradient check failed"

accuracy = lambda W, b, X, Y: np.mean(probs(W, b, X).argmax(axis=0) == Y)
W, b = np.zeros((10, 784)), np.zeros((10, 1))
for epoch in range(args.epochs):
    order = np.random.permutation(Y_train.size)
    for j in range(0, Y_train.size, args.batch_size):
        idx = order[j : j + args.batch_size]
        dW, db = grads(W, b, X_train[:, idx], Y_train[idx])
        W, b = W - args.lr * dW, b - args.lr * db
    print(f"Softmax regression, epoch {epoch + 1}: train {accuracy(W, b, X_train, Y_train) * 100:.2f}%, "
          f"validation {accuracy(W, b, X_dev, Y_dev) * 100:.2f}%")

if args.test:  # once, after training
    print(f"TEST majority class: {np.mean(Y_test == majority) * 100:.2f}%")
    print(f"TEST softmax regression: {accuracy(W, b, X_test, Y_test) * 100:.2f}%")

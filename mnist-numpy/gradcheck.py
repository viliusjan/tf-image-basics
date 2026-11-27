"""Numerical gradient check for the hand-written backprop in mnist.py.

Usage: python mnist-numpy/gradcheck.py mnist-numpy/mnist.py
Exits non-zero if any analytic gradient differs from the finite difference.
"""
import numpy as np, sys
src = open(sys.argv[1], encoding="utf-8").read()
defs = src[src.index("# Parametrų inicializavimas"):src.index("# Treniruojame neuronų tinklą su")]
defs = defs[:defs.index("# Pagrindinis mokymo ciklas")]
exec(defs)
rng = np.random.default_rng(0)
X = rng.random((784, 20)); Y = rng.integers(0, 10, 20)
W1, B1, W2, B2 = inicializuoti_parametrus()
def loss(W1, B1, W2, B2):
    A2 = tiesinus_perdavimas(W1, B1, W2, B2, X)[3]
    return -np.mean(np.log(A2[Y, np.arange(Y.size)]))
Z1, A1, Z2, A2 = tiesinus_perdavimas(W1, B1, W2, B2, X)
g = skaiciuoti_gradientus(Z1, A1, Z2, A2, W2, X, Y)
P = [W1, B1, W2, B2]
for k, name in enumerate(["W1", "B1", "W2", "B2"]):
    for _ in range(3):
        i = tuple(rng.integers(0, s) for s in P[k].shape); e = 1e-5
        P[k][i] += e; lp = loss(*P); P[k][i] -= 2 * e; lm = loss(*P); P[k][i] += e
        print(name, i, "analytic %.6g numeric %.6g" % (g[k][i], (lp - lm) / (2 * e)))
        assert abs(g[k][i] - (lp - lm) / (2 * e)) < 1e-6, f"gradient mismatch in {name}"
print("gradient check OK")

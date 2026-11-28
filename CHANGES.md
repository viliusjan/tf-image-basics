# Changes since 2025

The first commit (`d2890b0`) contains the 2025 code unmodified. Every later change listed here was made in November 2026 with Claude Code (an AI coding assistant), and each one is a separate commit. Run `git log` to see them, or `git diff d2890b0 -- <file>` to see everything that changed in one file.

All logs referenced below are in [`logs/`](logs/).

## All projects
- Added `requirements.txt` with pinned versions, `LICENSE` (MIT) and `.gitignore` (datasets, model files and virtual environments are not committed).
- Added a `--seed` option (default 42) and a `--test` flag. The test set is now evaluated only when `--test` is passed, after the settings were chosen on the validation split.

## `mnist-numpy/mnist.py` (NumPy, two-layer network, backpropagation implemented in NumPy)
| Commit | Change | Why |
|---|---|---|
| `be86be6` | Load the official MNIST split (60k train / 10k test) through `tf.keras.datasets`, use a seeded 5,000-image validation split, report validation accuracy and evaluate the test set once with `--test`. | The 2025 script read a Kaggle CSV that contained only the training set. It printed training accuracy only, and the 1,000-image dev split it created was never evaluated. |
| `5f80107` | Mini-batch SGD over epochs (`--epochs`, `--batch-size`, default 64) instead of full-batch gradient descent, He-scaled initial weights, per-epoch train/validation accuracy. | Full-batch training was slow to converge (see `logs/mnist-numpy_original.log`). |
| `def740f` | One-hot encoding always uses 10 columns. | The 2025 code used `Y.max() + 1` columns. A mini-batch without a "9" produced 9 columns and crashed (`logs/mnist-numpy_iter2_minibatch_crash.log`). The same latent bug existed in 2025 but never triggered with full-batch training. |
| `f5c48fc` | **Bug fix:** the gradient function was defined as `(Z1, A1, A2, _, W2, X, Y)` but called with `(Z1, A1, Z2, A2, ...)`, so it computed `dZ2 = Z2 - one_hot` from the logits instead of the softmax output. Added `gradcheck.py` (finite-difference gradient check). | That gradient is not the cross-entropy gradient, which is why training stalled around 92-95% (iterations 1-3 in `logs/`). `gradcheck.py` fails on the 2025 code (`logs/mnist-numpy_gradcheck_original.log`) and passes after the fix (`logs/mnist-numpy_gradcheck_fixed.log`). |

The network size (784-50-10, ReLU, softmax) and the NumPy forward and backward pass are unchanged apart from the argument-order fix.

Tuning, on validation only (5 iterations max):
1. Evaluation fix with the 2025 hyperparameters: validation 92.10% (`mnist-numpy_iter1_fix-eval_val.log`).
2. Mini-batch, lr 0.1, 10 epochs: crash (one-hot bug), then validation 94.30% after the fix (`..._iter2_*`).
3. lr 0.05 / 0.3, 20 epochs: validation 94.68% / 91.82% (`..._iter3_*`). These runs still had the gradient bug.
4. After the gradient fix, lr 0.05 / 0.1 / 0.3, 20 epochs: validation 97.22% / 97.34% / 97.50% at epoch 20 (`..._iter4_*`). lr 0.3 was chosen (highest validation accuracy at the last epoch).
5. Final run: lr 0.3, 20 epochs, test evaluated once (`mnist-numpy_final_test.log`).

## `cifar10/cifar10.py` and `cifar100/cifar100.py` (TensorFlow/Keras CNNs)
| Commit | Change | Why |
|---|---|---|
| `35014fe`, `f911bce` | Seeded 5,000-image validation split taken from the training set and used as `validation_data`. The test set is evaluated once with `--test`. Epochs are exposed as `--epochs` (defaults unchanged: 20 and 50). | The 2025 scripts passed the **test set** as `validation_data`, so the per-epoch "val" numbers were test numbers. They used a fixed epoch count with no early stopping or checkpoint selection, so the final 2025 test number was not selected on the test set, but there was no held-out validation set to tune on. |
| `681611d`, `86dc80b` | Cosine learning-rate decay from the same initial learning rate (1e-3) to 0 over `--epochs`. | A standard, cheap improvement. Architecture, augmentation, batch size, optimizer and weight decay are unchanged. |

The improved CIFAR runs use one pre-chosen configuration each. There was no tuning loop, and the test set was evaluated once at the end of each run. For CIFAR-100, the improved run uses 15 epochs instead of 50 so that it fits the CPU time available in the session. See the README for what this means when comparing the numbers.

## Not published
- `mnist_optimizuotas.py` (a Keras ensemble of 3 CNNs). The author confirmed it was written with AI assistance, so it does not belong in a repository of 2025 code. It also weighted the ensemble by test-set accuracy.
- `Yolo.py`: despite its name, it does not run a detection model. It shows CIFAR-10 images with a fixed rectangle drawn around the whole image.

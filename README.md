# tf-image-basics

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![TensorFlow 2.21](https://img.shields.io/badge/tensorflow-2.21-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green) [![gradcheck](https://github.com/viliusjan/tf-image-basics/actions/workflows/ci.yml/badge.svg)](https://github.com/viliusjan/tf-image-basics/actions/workflows/ci.yml)

Image classifiers I wrote in 2025, re-run and fixed in 2026. Every number below links to a log.

The 2025 code is mine. The 2026 fixes were made by Claude Code.

A two-layer network in plain NumPy for MNIST. Keras CNNs for CIFAR-10 and CIFAR-100. Two bugs were found and fixed; both are explained under [Fixes in 2026](#fixes-in-2026).

MNIST 97.29%, CIFAR-10 80.11%. Test accuracy, seed 42, CPU only. Over four seeds: MNIST 97.36 ± 0.13%, CIFAR-10 80.00 ± 0.29% ([seeds](#seed-variation)).

[Results](#detailed-results) · [Run it](#run-it) · [Limitations](#limitations)

| Dataset | Model | Params | 2025 code | 2026 code |
|---|---|---:|---:|---:|
| MNIST | NumPy MLP 784-50-10 | 39,760 | no test eval¹ | **97.29%** |
| MNIST | Baseline: softmax regression, no hidden layer | 7,850 | – | 92.40%³ |
| CIFAR-10 | CNN, 8 conv layers | 1.7 M | 78.25% | **80.11%** |
| CIFAR-100 | CNN, 8 conv layers, wider | 7.4 M | 55.11% (50 epochs) | 46.19% (15 epochs)² |

Official test sets, measured on an Intel Core Ultra 5 125H. Logs are in [`logs/`](logs/); parameter counts in [`param_counts.log`](logs/param_counts.log).

¹ The 2025 script only printed training accuracy (91.84%).
² The 2026 run was cut to 15 epochs to fit the CPU time, so this row does not compare like with like.
³ Same split and training settings as the MLP, not tuned ([log](logs/mnist_baseline_test.log)). Always predicting the most frequent digit gives 11.35%.

## Projects

**`mnist-numpy/`**: a fully connected network (784 → 50 ReLU → 10 softmax). It uses no ML framework: the forward pass, backpropagation and mini-batch SGD are written in NumPy. `gradcheck.py` checks the analytic gradients against finite differences.

**`cifar10/`**: four convolution blocks (2 × Conv3×3 + BatchNorm, then MaxPool and Dropout; 32 → 256 filters), followed by Dense 512 → 10. Random flip, rotation and zoom augmentation. Adam with cosine learning-rate decay.

**`cifar100/`**: the same design at double width (64 → 512 filters, Dense 1024 → 512 → 100). AdamW with weight decay 1e-3 and cosine decay.

## Fixes in 2026

The first commit, [`d2890b0`](../../commit/d2890b0) (tag `2025-original`), is the 2025 code exactly as it was. Each fix after it is a separate commit.

**Wrong gradient in the NumPy network.** The gradient function was defined as `f(Z1, A1, A2, _, ...)` but called as `f(Z1, A1, Z2, A2, ...)`. As a result, the output-layer error was computed from the logits instead of the softmax probabilities (`dZ2 = Z2 - y` instead of `A2 - y`). The network still learned, which hid the bug. The 2025 run reached 91.84% training accuracy after 1,000 full-batch steps and was still rising slowly ([log](logs/mnist-numpy_original.log)). With mini-batch SGD for 20 epochs, the wrong gradient gave 94.68% (lr 0.05, [log](logs/mnist-numpy_iter3_lr0.05_val.log)) and 91.82% (lr 0.3, [log](logs/mnist-numpy_iter3_lr0.3_val.log)) validation accuracy; the fixed one gave 97.22% ([log](logs/mnist-numpy_iter4_gradfix_lr0.05_val.log)) and 97.50% ([log](logs/mnist-numpy_iter4_gradfix_lr0.3_val.log)). The [learning curves](#learning-curves) show the lr 0.3 pair. `gradcheck.py` fails on the 2025 code and passes after the fix ([before](logs/mnist-numpy_gradcheck_original.log), [after](logs/mnist-numpy_gradcheck_fixed.log)).

**One-hot encoding with a data-dependent width.** `np.zeros((Y.size, Y.max() + 1))` worked with full-batch training but crashed with mini-batches whenever a batch had no digit 9 ([log](logs/mnist-numpy_iter2_minibatch_crash.log)). The width is now fixed at 10.

**No held-out evaluation.** The MNIST script never evaluated anything except the training set. The CIFAR scripts passed the test set as `validation_data`. All three now use a seeded 5,000-image validation split taken from the training data. The test set is evaluated only when `--test` is passed.

**Training.** MNIST moved from full-batch gradient descent to mini-batch SGD with He initialisation. Both CNNs got cosine learning-rate decay. The architectures and augmentation are unchanged.

## Evaluation protocol

- **Splits:** official train/test; 5,000 training images held out for validation (seed 42). The seed also picks which images are held out, so seeds 1–3 use different validation images.
- **Model selection:** on validation only. For MNIST, learning rates 0.05, 0.1 and 0.3 were compared over 20 epochs (validation accuracy 97.22%, 97.34%, 97.50%) and 0.3 was chosen. The CIFAR settings were fixed in advance and not tuned.
- **Test set:** evaluated once per configuration with the final-epoch weights; no checkpoint selection.
- **2025 runs:** the original code, run unmodified on the same machine in 2026. Those runs used fixed epochs with no early stopping, so their final number was not picked on the test set, even though the test set was shown during training.

## Detailed results

| Run | Epochs | Optimizer | Val | Test | Time | Log |
|---|---:|---|---:|---:|---:|---|
| MNIST, 2025 | 1000 iters (full batch) | SGD, lr 0.1 | – | – | 6 min | [log](logs/mnist-numpy_original.log) |
| MNIST, 2026 | 20 | SGD, lr 0.3, batch 64 | 97.50% | **97.29%** | 36 s | [log](logs/mnist-numpy_final_test.log) |
| CIFAR-10, 2025 | 20 | Adam 1e-3 | – | 78.25% | 25 min | [log](logs/cifar10_original.log) |
| CIFAR-10, 2026 | 20 | Adam 1e-3, cosine | 80.92% | **80.11%** | 20 min | [log](logs/cifar10_improved_test.log) |
| CIFAR-100, 2025 | 50 | AdamW 1e-3 | – | 55.11% | ~3 h* | [log](logs/cifar100_original.log) |
| CIFAR-100, 2026 | 15 | AdamW 1e-3, cosine | 46.32% | **46.19%** | 46 min | [log](logs/cifar100_improved_test.log) |

Times are wall-clock times from the logs; some runs shared the CPU with other jobs, so treat them as rough.

\* Sum of the epoch times. One epoch stalled for about 6 h (cause unknown), so the wall clock in the log is longer.

### Seed variation

Same code, split rule and hyperparameters; only `--seed` changes (initialisation, shuffling, augmentation and the validation split). No tuning; the test set evaluated once per run. Mean ± sample standard deviation over the four seeds.

| Run | Seed 42 | Seed 1 | Seed 2 | Seed 3 | Mean ± sd |
|---|---:|---:|---:|---:|---:|
| MNIST, 2026, test | 97.29% | 97.42% | 97.22% | 97.51% | **97.36 ± 0.13%** |
| CIFAR-10, 2026, test | 80.11% | 79.58% | 80.23% | 80.09% | **80.00 ± 0.29%** |

Logs: MNIST [1](logs/mnist-numpy_seed1.log), [2](logs/mnist-numpy_seed2.log), [3](logs/mnist-numpy_seed3.log); CIFAR-10 [1](logs/cifar10_seed1.log), [2](logs/cifar10_seed2.log), [3](logs/cifar10_seed3.log). Each extra run took about 21 s (MNIST) and 27 min (CIFAR-10).

The 2026 CIFAR-10 code averages 1.75 points above the single 2025 run (78.25%). The 2025 code was run with one seed only, so its own spread is unknown.

### Learning curves

Drawn from the logs above by [`scripts/plot_curves.py`](scripts/plot_curves.py).

![MNIST: validation accuracy per epoch, fixed gradient vs wrong gradient, lr 0.3](docs/mnist_curves.png)

![CIFAR-10 2026 run: training and validation accuracy per epoch](docs/cifar10_curves.png)

![CIFAR-100 2026 run: training and validation accuracy per epoch, 15 epochs](docs/cifar100_curves.png)

The CNN training accuracy is measured during each epoch, on augmented images and with dropout active, so it is mostly below validation accuracy. The CIFAR-100 curve is still rising at epoch 15.

## Run it

```bash
git clone https://github.com/viliusjan/tf-image-basics
cd tf-image-basics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python mnist-numpy/gradcheck.py mnist-numpy/mnist.py
python mnist-numpy/mnist.py --epochs 20 --lr 0.3 --batch-size 64 --seed 42 --test
python cifar10/cifar10.py   --epochs 20 --seed 42 --test
python cifar100/cifar100.py --epochs 15 --seed 42 --test

python scripts/mnist_baseline.py --test   # baselines for the MNIST table
python scripts/plot_curves.py             # redraws docs/*_curves.png from logs/ (needs matplotlib)
```

Omit `--test` to see validation accuracy only. Datasets download automatically through `tf.keras.datasets` (MNIST 11 MB, CIFAR about 170 MB each).

Tested with Python 3.12.16, TensorFlow 2.21.0 and NumPy 2.5.5 on Windows 11, CPU only. On this machine an epoch takes about 60 s for CIFAR-10 and about 183 s for CIFAR-100. A clean clone reproduces the MNIST result exactly ([log](logs/fresh_clone_check.log)). TensorFlow results can differ slightly on other CPUs or versions.

Code comments and log output are partly in Lithuanian.

To run the 2025 version of a script: `git show 2025-original:cifar10/cifar10.py > cifar10_2025.py`. The original MNIST script expects a Kaggle `mnist_train.csv`, which is not included.

## Limitations

- MNIST and CIFAR are small, clean benchmarks, so the numbers say little about real-world images.
- The main table uses seed 42. MNIST and CIFAR-10 (2026 code) were also run with seeds 1–3; CIFAR-100 and the 2025 code were run once.
- CIFAR-100 was trained for only 15 epochs in 2026; a full 50-epoch run would take about 2.5 h on this CPU.
- The CNNs were not tuned beyond the learning-rate schedule.

## License

MIT, see [LICENSE](LICENSE). Datasets: [MNIST](http://yann.lecun.com/exdb/mnist/) (LeCun et al.), [CIFAR-10/100](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009).

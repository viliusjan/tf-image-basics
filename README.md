# tf-image-basics

Three image classifiers written in 2025, re-run, fixed and published for the first time in November 2026: a two-layer NumPy network for MNIST with backpropagation implemented in NumPy (no autodiff), and TensorFlow/Keras CNNs for CIFAR-10 and CIFAR-100.

**Measured in 2026 (official test sets, single run, seed 42, CPU only):** MNIST 97.29% (NumPy MLP) · CIFAR-10 80.11% (CNN, 20 epochs, 20 min) · CIFAR-100 46.19% (CNN, only 15 epochs, 46 min). Original 2025 code, re-run on the same machine: MNIST: no test evaluation in the code · CIFAR-10 78.25% · CIFAR-100 55.11% (50 epochs, about 3 h).

**Status:** archived learning project, not maintained. Tested only with Python 3.12.16, TensorFlow 2.21.0 and NumPy 2.5.5 on Windows 11, Intel Core Ultra 5 125H, no GPU.

[Results](#results) · [Reproduce](#reproduce) · [Limitations](#limitations-and-what-this-is-not) · [Changes since 2025](#changes-since-2025) · [Provenance](#provenance-and-ai-assistance) · [Licence](#licence)

## What is in this repo
| Path | What it does |
|---|---|
| `mnist-numpy/mnist.py` | 784-50-10 fully connected network (ReLU, softmax) implemented directly in NumPy (no ML framework): forward pass, backpropagation and SGD. |
| `mnist-numpy/gradcheck.py` | Finite-difference check of the manually derived gradients (added in 2026). |
| `cifar10/cifar10.py` | Keras CNN: 4 blocks of 2×(Conv3×3 + BatchNorm) + MaxPool + Dropout (32-64-128-256 filters), Dense 512, flip/rotation/zoom augmentation. |
| `cifar100/cifar100.py` | The same design, wider (64-128-256-512 filters, Dense 1024-512), AdamW, flip/rotation augmentation. |
| `logs/` | The log of every run quoted in this README, including the failed ones. Raw console output; absolute local paths were replaced with `<venv>`, `<repo>` or `<tmp>`. |
| `CHANGES.md` | Every change made in 2026 and the reason for it. |

## Results
"Original" means the 2025 code from the first commit (`d2890b0`), run unmodified in November 2026. "Improved" means the current code. Every number comes from the log file named in the table. Nothing was copied from memory or from 2025.

| Dataset | Version | Model (params) | Epochs | Optimizer / LR | Augmentation | Test accuracy | How measured | Hardware, wall time | Log |
|---|---|---|---|---|---|---|---|---|---|
| MNIST | original 2025 | NumPy MLP 784-50-10 (39,760) | 1000 full-batch GD iterations | SGD, lr 0.1 | none | **not measured by the code** | The script only prints *training* accuracy: 91.84% at iteration 900. It needs a Kaggle CSV that has no test split. | CPU, 6 min | `logs/mnist-numpy_original.log` |
| MNIST | improved 2026 | same network (39,760) | 20 | mini-batch SGD (64), lr 0.3 | none | **97.29%** | lr and epochs chosen on a 5,000-image validation split (97.50%); test evaluated once | CPU, 36 s¹ | `logs/mnist-numpy_final_test.log` |
| CIFAR-10 | original 2025 | Keras CNN (1,706,026) | 20 | Adam, lr 1e-3 constant | flip, rotation, zoom | **78.25%** | Final epoch, no checkpoint selection. The test set was also passed as `validation_data`, so it was watched during training. | CPU, 25 min¹ | `logs/cifar10_original.log` |
| CIFAR-10 | improved 2026 | same CNN | 20 | Adam, lr 1e-3, cosine decay | flip, rotation, zoom | **80.11%** | Final epoch. Validation = 5,000 training images (80.92%). One pre-chosen configuration, test evaluated once. | CPU, 20 min | `logs/cifar10_improved_test.log` |
| CIFAR-100 | original 2025 | Keras CNN (7,367,332) | 50 | AdamW, lr 1e-3 constant, wd 1e-3 | flip, rotation | **55.11%** | Final epoch, no checkpoint selection. The test set was passed as `validation_data`; its highest per-epoch value was 58.94%, but that epoch was not selected. | CPU, about 3 h of training² | `logs/cifar100_original.log` |
| CIFAR-100 | improved 2026 | same CNN | **15** | AdamW, lr 1e-3, cosine decay, wd 1e-3 | flip, rotation | **46.19%** | Final epoch. Validation = 5,000 training images (46.32%). One pre-chosen configuration, test evaluated once. | CPU, 46 min | `logs/cifar100_improved_test.log` |

Parameter counts come from `logs/param_counts.log` (Keras `count_params()`, includes BatchNorm statistics).
¹ Other runs were using the CPU at the same time, so these wall times are approximate.
² 49 epochs took 10,537 s in total (about 210 s each). Epoch 45 stalled for 6.2 h (the cause was not verified; the computer probably slept or ran short of memory), so the wall clock shows 9.2 h. See the note at the end of the log.

How to read the comparison:
- **MNIST:** most of the gain comes from a real bug fix, not from tuning. In the 2025 code the gradient function received the logits instead of the softmax output, so it computed the wrong gradient. `gradcheck.py` fails on the 2025 code and passes now. The tuning history (5 iterations, validation only) is in [`CHANGES.md`](CHANGES.md).
- **CIFAR-10:** the original and improved runs differ in the validation split (the improved model trains on 45,000 images instead of 50,000) and in the learning-rate schedule. The 2026 run is 1.86 points higher. With one run each, this is about the size of normal seed-to-seed variation, which was not measured here, so do not read it as a proven effect of the schedule.
- **CIFAR-100:** the improved run has 15 epochs instead of 50 to fit the time available on a CPU, so it is **not** a like-for-like comparison: the 2026 run is 8.92 points *lower* than the 50-epoch original. A 50-epoch run of the 2026 code was not done; it would take about 2.5 h on this CPU (about 183 s per epoch).
- A random guess would score 10% on MNIST and CIFAR-10 and 1% on CIFAR-100, since the test sets are balanced.

## Reproduce
Tested on Windows 11, Python 3.12.16, TensorFlow 2.21.0, NumPy 2.5.5, CPU only. TensorFlow prints in every CIFAR log that GPU support is not available on native Windows for TensorFlow >= 2.11. pip found no TensorFlow wheel for Python 3.15, so Python 3.12 was used; other Python versions are untested.
```bash
git clone https://github.com/viliusjan/tf-image-basics
cd tf-image-basics
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python mnist-numpy/gradcheck.py mnist-numpy/mnist.py                      # gradient check, seconds
python mnist-numpy/mnist.py --epochs 20 --lr 0.3 --batch-size 64 --seed 42 --test
python cifar10/cifar10.py   --epochs 20 --seed 42 --test
python cifar100/cifar100.py --epochs 15 --seed 42 --test
```
- Leave out `--test` while experimenting. The scripts then report validation accuracy only.
- Datasets download automatically through `tf.keras.datasets` into `~/.keras/datasets` (MNIST 11 MB; CIFAR-10 and CIFAR-100 about 170 MB download each, about 340 MB each on disk after extraction). Nothing is stored in the repo.
- The **original 2025 versions** are in commit `d2890b0` (`git show d2890b0:cifar10/cifar10.py > cifar10_2025.py`). The original `mnist.py` reads `mnist_train.csv` from the working directory: a Kaggle "MNIST in CSV" export with a `label,1x1,1x2,...` header (60,000 rows). The CSV is not included, and its exact source was not recorded in 2025.
- All runs used `OPENBLAS_NUM_THREADS=4` (or 1 for runs that shared the CPU). With the default thread count, the NumPy MNIST script was much slower on this hybrid CPU. The setting affects speed only.
- Expected run time on this CPU: MNIST under a minute, CIFAR-10 about 60 s per epoch and CIFAR-100 about 183 s per epoch with the current code (45,000 training images); the 2025 versions take about 74 s and 210 s per epoch. Bit-identical results are not guaranteed: TensorFlow with oneDNN can give slightly different numbers on other CPUs or versions even with the same seed.
- No model weights are stored or published.

## Limitations and what this is not
- MNIST and CIFAR are small, clean, well-studied benchmarks. These numbers say little about real-world images.
- Every number comes from a **single run with one seed**. There are no confidence intervals, and run-to-run differences of about 1 point on CIFAR would not be surprising.
- Hyperparameter search covered only the MNIST learning rate (3 values, on validation). The CIFAR settings were chosen once, not tuned.
- The CIFAR-100 improved run has fewer epochs than the original (15 vs 50) because of CPU time.
- The original MNIST script never measured held-out accuracy. Its 91.84% is training accuracy on a different data file and is not comparable with the improved test number.
- During 2025 training the CIFAR scripts showed test-set accuracy every epoch (`validation_data` = test). The final numbers were not selected by it, but the test set was not untouched either.
- Not production code. The only test is `mnist-numpy/gradcheck.py`.

## Changes since 2025
Every change is in its own commit and is explained in [`CHANGES.md`](CHANGES.md). In short: official train/test split and a seeded validation split for all three scripts, test evaluated once behind `--test`, two real bug fixes in the NumPy network (wrong gradient input, one-hot width), mini-batch SGD with He initialisation for MNIST, cosine learning-rate decay for the CNNs, pinned requirements, licence and `.gitignore`.

## Provenance and AI assistance
- Original code (first commit `d2890b0`): written by Vilius Jančiauskas in 2025.
- The 2026 changes (bug fixes, validation splits, schedules, `gradcheck.py`, `requirements.txt`, this README and `CHANGES.md`) were made with Claude Code, an AI coding assistant. They are listed in `CHANGES.md` and the commit history.
- Not included: a Keras CNN-ensemble script from the same 2025 folder. It was written with AI assistance and does not belong in a repository of 2025 code.

## Licence
MIT. See [`LICENSE`](LICENSE).

## Acknowledgements
Datasets: MNIST (LeCun, Cortes and Burges, http://yann.lecun.com/exdb/mnist/), CIFAR-10 and CIFAR-100 (Krizhevsky, 2009, https://www.cs.toronto.edu/~kriz/cifar.html), loaded through `tf.keras.datasets`.
Author: Vilius Jančiauskas · [github.com/viliusjan](https://github.com/viliusjan)

# 44 bytes of Raster4 for MNIST

[digits.r4](digits.r4) classified **9,571 of 10,000 MNIST test images correctly (95.71%)** with [Kane1440's unchanged Raster4 interpreter](https://github.com/Kane1440/ByteDigits/blob/45a77441dcbe77cc1c513e3674765621cbca5935/research/ring/raster.py). These are local measurements. The leaderboard organizers decide eligibility and ranking.

| Data | Correct | Accuracy |
| --- | ---: | ---: |
| MNIST test | 9,571 / 10,000 | 95.71% |
| QMNIST, last 50,000 test images | 47,443 / 50,000 | 94.89% |
| MNIST train, including validation | 56,852 / 60,000 | 94.75% |
| MNIST test shifted one pixel in four directions | 38,284 / 40,000 | 95.71% |

## What is counted

The entire 44-byte binary contains 112 bits of instructions and operands and 240 weight bits. No final newline, extra decoder, external parameters or image preprocessing are required. One invocation takes one original 28 × 28 grayscale array and returns a digit. The size excludes Raster4 (4,580 bytes), Python and NumPy. The program and interpreter together occupy **4,624 bytes** before Python and NumPy. Raster4 is a domain-specific language designed for an MNIST experiment. Its operations include coordinate transforms, ring sampling, Fourier modes, Gaussian pooling, binary matrix literals and matrix arithmetic. The interpreter has no trained weights or built-in digit classifier.

The design follows [Ring46](https://github.com/Kane1440/ByteDigits/tree/45a77441dcbe77cc1c513e3674765621cbca5935/research/ring) and its published discussion of a 44-byte alternative. We used the same 3 × 5 grid, second ring harmonic, centering, shear correction and normalization. We searched for grid cells to omit and trained new weights from random initialization. Omitting one more complex feature costs one instruction byte and saves 20 weight bits. The 46-byte version also has four padding bits. This gives a net saving of two bytes.

```text
5 67 74 1 82 92 4 a35466 be b7 b4 c da
b0de98306b24d4d785d73e380788586f38e82ad991f14d90e61346e722d4
e f
```

The three DELETE instructions drop sites 14, 7 and 4, in that order. Splitting the 12 remaining complex features into real and imaginary parts gives 24 numbers. The 10 × 24 binary matrix multiplies that vector, and the largest score determines the digit.

## Reproduce the score

From this directory, use 64-bit Python with NumPy (tested on Python 3.10.6 and NumPy 2.2.6). Run with assertions enabled. The fetch script downloads the public interpreter and requested datasets, verifying file hashes. The scoring program runs offline once those files are present.

```sh
python fetch.py test
python audit.py data test
python evaluate.py test
```

For a single 2-D NumPy array use `python raster.py digits.r4 image.npy`. To check additional datasets use the following commands.

```sh
python fetch.py train qmnist test
python audit.py data train qmnist shifted
```

The program SHA-256 is `11a54ac54d5d1ece6ed3b695102d56ce26a7072b2579e788360cb8e1e1a66aa8`. The test prediction SHA-256 is `902d04c795792bd93b056516f937929f49592c1c10f9d376baa4edada198f814` (one unsigned byte per answer in dataset order).

The scorer feeds raw images in shuffled order, restores the original order and reads labels after collecting predictions. All 10,000 predictions matched the original sequential pass. An independent implementation of the features and matrix product also agreed on every test image, with no ties. As a control, zeroing the 30 weight bytes made all 512 sampled outputs zero and changed 469 answers.

## Training and selection

The first 50,000 training images were used for fitting and the last 10,000 for repeated validation and model selection. We compared 41-, 44- and 45-byte designs. The trainer first penalizes fractional weights during gradient updates. It then proposes binary changes using local quadratic approximations, recombination and simulated annealing. The final selection combined accuracy and smooth margin scores from the two training subsets. The chosen file got 47,310 fit images and 9,542 validation images right. The validation split was reused and is not an independent test.

The file was frozen before scoring it on the official test set. This was the only Raster4 candidate from this search evaluated there. We had seen published results and test scores of other experiments. Test images, labels and results were not used to optimize this file. The additional QMNIST and shift checks followed selection.

For the selected training configuration, use Windows, NumPy, Visual Studio 2022 Community C++ and an AVX2-capable CPU. The build script uses the default installation path.

```powershell
python fetch.py train
.\build.cmd
python replay.py
```

This produced a byte-identical `replayed.r4` on the development machine. Optimization may differ with the compiler or math library. The selected configuration uses omissions 4, 7, 14, initial seed 46 and refinement seed 99. The exploratory routines in `train.py`, `search.py` and `multi.py` are also included. The selected replay skips the exploratory geometry sweep. The saved file alone suffices for inference with the public interpreter.

Developed with OpenAI Codex. Credit to Kane1440 for Raster4 and Ring46 and to the MNIST and QMNIST authors for the datasets.

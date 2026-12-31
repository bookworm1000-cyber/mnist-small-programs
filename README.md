# 48-byte MNIST classifier for λM

The source program is `digits48.lm`, a one-byte M instruction and 47 printable coefficient bytes with no final newline. The architecture, feature extraction and power expansion are implemented by [the task-specific primitive in λM](https://github.com/Gabfuwak/lambda-m/tree/bb0a6a674c2f5fc9f206421bfd073004d4244909). The language is specific to this challenge. Its interpreter is a separate dependency and is not counted by the unofficial leaderboard. This program is outside the Python/NumPy challenge.

## Local results with the original interpreter

| Dataset | Correct | Accuracy |
| --- | ---: | ---: |
| MNIST test | 9,676 / 10,000 | 96.76% |
| QMNIST test, last 50,000 | 48,132 / 50,000 | 96.264% |
| MNIST train | 57,692 / 60,000 | 96.153% |

The 48-byte [program](digits48.lm) includes every learned parameter. The separate λM interpreter supplies an MNIST-specific classifier including 47 contrast features derived from 13 gradient histograms. For each weight, it computes ten coefficients using wrapping integer powers. No test data, example indices or external weights are inputs at inference. The SHA-256 of the entire binary source is `90ed818d255bfa90e14f8230d543838ce59866d9721aca18c08489b11b7633da`.

This is an entry for the [unofficial MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench). A person must check the program before listing it. The figures above are local results. No automatic ranking is claimed.

## Verification

The verifier uses the Python standard library. It validates the file digest, downloads the dataset files if missing, checks their hashes, and runs the image stream through the interpreter. It reads labels after inference. The prediction digests cover one byte per image in the original order. After building the interpreter as below, run

```sh
python verify.py ./lm-native digits48.lm
python verify.py ./lm-native digits48.lm --split extra
python verify.py ./lm-native digits48.lm --split train
```

For Windows use `lm.exe` in place of `./lm-native`. The reference result used Visual Studio 2022 on Windows x64. MNIST is by Yann LeCun, Corinna Cortes and Christopher J.C. Burges. QMNIST is by Chhavi Yadav and Léon Bottou. The datasets are not redistributed here.

## Execution

Use upstream λM commit `bb0a6a674c2f5fc9f206421bfd073004d4244909`. This repository contains no upstream interpreter or published reference weights. The interpreter has its own [license](https://github.com/Gabfuwak/lambda-m/blob/bb0a6a674c2f5fc9f206421bfd073004d4244909/LICENSE).

```sh
git clone https://github.com/Gabfuwak/lambda-m.git lm
git -C lm checkout bb0a6a674c2f5fc9f206421bfd073004d4244909
cc -O2 -std=c11 -ffp-contract=off lm/lambda-m.c -lm -o lm-native
gzip -dc t10k-images-idx3-ubyte.gz | tail -c +17 | ./lm-native --batch digits48.lm
```

Under Windows, run `build.cmd` and use `lm.exe --batch digits48.lm` with a binary input stream. The launcher sets Windows standard input to binary mode before calling the original main function. Supplying the raw bytes to a subprocess in Python works. Each image is a 784-byte frame without headers. The interpreter prints one decimal digit per line.

## Training and selection

Only the 60,000 MNIST training examples were used for fitting and selecting the weights. Earlier models by other authors were known and their train scores were checked separately as baselines. No published weights were used for initialization, guidance or crossover. No test images, test labels or test scores entered the weight search. Training and selection were assisted by OpenAI Codex. The final pool contained 270 distinct candidates. Only the frozen λM winner was evaluated on the 10,000 test images. Separate experiments in Jelly and Scribble were scored on the test set too, and the language to submit was chosen after seeing those scores.

A continuous multinomial logistic regression fit on the first 50,000 images is discretized by annealing a sequence of quadratic surrogate losses. The 95 permitted characters are separate options for each of the 47 feature positions. Near-boundary resampling, evolutionary recombination, searches over simultaneous edits and a beam search refine the results. Candidate scoring uses training accuracy and margins, including an additional contribution from the last 10,000 training images. This last block was used in training and is not an unbiased validation set.

The final selection score is the total number correct plus 0.45 times the number correct on the last block, plus 0.27 and 0.17 times the sums of tanh of normalized true-class margins divided by 0.12 and 0.05, respectively. The exact output is defined by `train-results.json`. Its prediction digest covers all 60,000 training images in original order as one byte per prediction. Full-precision native predictions are checked against the vectorized model.

## Reproduction

To rerun the original search, use a clean directory with the two original MNIST training files `train-images-idx3-ubyte.gz` and `train-labels-idx1-ubyte.gz`. Clone λM at the revision above into `lm` next to the scripts. The training environment was Python 3.10.6, NumPy 2.2.6, SciPy 1.15.3 and Numba 0.65.0 on Windows x64, with Visual Studio 2022 Community and AVX2. Set the build scripts' vcvars64 path as appropriate. In a Command Prompt, run the following commands individually.

```bat
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
build.cmd
search.cmd
score.cmd
python extract.py
python seed.py
python evolve.py
python polish.py
python broaden.py
python comb.py
python freeze.py seeds.npy family917.npy evo917.npy polish920.npy expanded.npy comb.npy --lock
```

The final step refuses to overwrite a different locked model. Floating-point and compiler differences can affect the stochastic search. The source file and hash are authoritative for exact evaluation.

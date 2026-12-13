[русский](README.md)
# Frog Eye

<img src="docs/frog_eye.jpeg" alt="Frog Eye" width="150">

test how different machine learning algorithms recognize handwritten digits
when the image is cut into square cells and the cells are shuffled in random order.

## Motivation

- **Roger Sperry, 1940s.** The neurobiologist cut the optic nerve of frogs and newts,
  sometimes rotating the eyeball by 180 degrees. The nerve regenerated, and the fibers found
  their own way to the right areas of the brain guided by chemical markers (the chemoaffinity hypothesis).

- **George Stratton, 1890s.** The American psychologist was the first to run such an experiment on himself.
  He wore glasses that turned the world upside down and swapped left and right.
  For the first few days he felt dizzy and nauseous, but by the 8th day he again perceived the world
  as normal and moved about freely.

- **Theodor Erismann and Ivo Kohler, 1950s.** Researchers at the University of Innsbruck carried out
  a larger series of experiments: subjects wore mirror and prism glasses for weeks.
  After only 5–10 days, people wearing such glasses confidently rode bicycles, skied
  and even fenced.

The brain adapts to a distorted picture. This is **neuroplasticity**:
the brain changes its structure and forms new neural connections in response to new experience.
It is interesting to check how "plastic" machine learning algorithms are.

## Idea

We take the **MNIST** dataset: 70,000 black-and-white images of handwritten digits, 28 × 28 pixels each.
Each image is divided into square cells of the same size, and the cells are shuffled according to
a random rule (perm) chosen in advance.

![Cell permutation scheme](docs/permutation.png)

The smaller the cell, the more scrambled the image. With a 28-pixel cell the image stays unchanged;
with a 1-pixel cell individual pixels are shuffled and the digit can no longer be recognized by eye:

perm = [2,0,1,3]

![Digits at different cell sizes](docs/permuted_digits_grid.png)

**The same permutation is used for all images**,
both training and test, just like Stratton's glasses, which always distort the world
in the same way. The algorithm learns from scratch on shuffled images and is then tested on
other shuffled images.

## Goals

1. Write a function that shuffles the cells of an image for a given cell size.
2. Compare machine learning algorithms, including neural networks, on the task of recognizing
   handwritten digits from the MNIST dataset.
3. Apply the permutation to MNIST images and evaluate how it affects the accuracy of different
   algorithms.

## Algorithms used
| Algorithm | Idea |
| --- | --- |
| **KNN** (k-nearest neighbors, k = 3) | Finds the 3 most similar images in the training set and picks the digit by majority vote. Similarity is computed pixel by pixel. |
| **SVM** (support vector machine, RBF kernel) | Builds boundaries between the digit classes. Image similarity is also computed pixel by pixel. |
| **MLP** (fully connected neural network) in Keras and in PyTorch | Each neuron looks at all 784 pixels at once. One hidden layer of 128 neurons. |
| **CNN** (convolutional neural network) in Keras and in PyTorch | Looks at the image through a small 3 × 3 window and searches it for local patterns: strokes, arcs, corners. Usually the best choice for images. |

The two versions of MLP and CNN (Keras and PyTorch) have the same structure. They are there to make sure
the result does not depend on the library.

## Results

The table shows the **fraction of correctly recognized digits** (accuracy): 0.963 means that
963 digits out of 1000 were recognized correctly. The first row (cell 28) is the original images without permutation.


## Fraction of correctly recognized digits
after random permutations of image segments of different sizes, for different algorithms.

number of training images: 18000, number of test images: 3000

| Cell size | Number of cells | KNN | SVM | Keras MLP | PyTorch MLP | Keras CNN | PyTorch CNN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28 (no permutation) | 1 | 0.936 | 0.963 | 0.928 | 0.935 | **0.967** | **0.971** |
| 14 | 4 | 0.936 | 0.963 | 0.934 | 0.935 | 0.946 | 0.950 |
| 7 | 16 | 0.936 | 0.963 | 0.930 | 0.933 | 0.926 | 0.939 |
| 4 | 49 | 0.936 | 0.963 | 0.925 | 0.935 | 0.918 | 0.922 |
| 2 | 196 | 0.936 | 0.963 | 0.929 | 0.936 | 0.907 | 0.917 |
| 1 (pixels shuffled) | 784 | 0.936 | 0.963 | 0.931 | 0.936 | 0.884 | 0.897 |

We can see that:

- **KNN and SVM** give the same accuracy at every cell size, down to the third decimal place.
- **MLP** fluctuates within 0.925–0.936 with no clear trend.
- **CNN** is the best of all without permutation (0.967 and 0.971), but as the cell gets smaller
  its accuracy drops to 0.884–0.897. Already at cell size 14 CNN loses to SVM,
  and at cell size 4 and below it falls behind even the simple MLP.

**Effect of data size.** The more training images, the higher the accuracy of all methods
and the less CNN loses from the permutation:

| Train / test | PyTorch CNN, cell 28 | PyTorch CNN, cell 1 | Loss |
| ---: | ---: | ---: | ---: |
| 6000 / 1000 | 0.946 | 0.853 | −0.093 |
| 18,000 / 3000 | 0.971 | 0.897 | −0.074 |
| 60,000 / 10,000 (full dataset) | 0.989 | 0.956 | −0.033 |

The rows for 6000 and 60,000 images come from separate runs (see `docs/log.md`).
On a large dataset the network manages to learn more patterns even without the hint about which
pixels are neighbors, but the loss from the permutation remains.

## Conclusions

1. **KNN and SVM do not notice the permutation, and this is an exact mathematical fact.**
   Both algorithms compare images pixel by pixel: how dark pixel #1 is here
   and there, pixel #2, and so on. If the pixels are shuffled the same way in all images,
   the same pairs of pixels are compared, only in a different order. Changing the order of
   the terms does not change the sum, so the answers match exactly.

2. **MLP barely notices the permutation.** A fully connected network does not know from the start
   which pixels are neighbors: each neuron receives all 784 pixels as a list of numbers.
   A shuffled image is, for it, the same list in a different order, and the network learns from it
   just as well. Fluctuations of about ±0.005 are due to the randomness of training: on 3000 test
   images such a spread is ordinary statistical noise.

3. **CNN loses its main advantage.** A convolutional network is strong because it takes
   neighboring pixels into account: it looks for short strokes and arcs in a small window. After the permutation,
   neighboring pixels come from different parts of the image, and the local patterns disappear.
   The smaller the cell, the fewer intact fragments remain and the worse the result.
   Even so, with shuffled pixels CNN still gets 88–90% of digits right:
   it learns as best it can, but its design now hinders more than it helps.

4. **Main takeaway: the more an algorithm knows about the structure of an image, the more it depends
   on that structure.** Simple methods that see an image as a set of numbers are fully
   "plastic": they do not care how the pixels are shuffled. A convolutional network is "tailored" to
   normal images. This gives it the best result on ordinary images and makes it
   the most vulnerable to shuffling.

5. **Comparison with experiments on humans.** A person who puts on Stratton's glasses keeps their brain
   and experience and gradually readjusts. In our experiment, each model learned from scratch
   on already shuffled images, that is, it was "born" wearing the glasses. A human in such a model's place
   would hardly learn to read digits at cell size 1, while KNN, SVM and MLP cope just as well
   as without the permutation. CNN, on the other hand, like human vision, relies on which points
   in the image are neighbors and therefore suffers from shuffling.

### Limitations

- The main table was obtained on a third of the dataset (18,000 / 3000), so differences smaller than 0.01
  between methods are not significant.
- A single seed was used. A different random permutation may slightly change
  the numbers for MLP and CNN, but not for KNN and SVM.
- We did not check how a model already trained on ordinary images is **fine-tuned**
  on shuffled ones. That would be closer to Stratton's experiments.


## Installation

Clone the repository:

```bash
git clone git@github.com:vadim-ivlev/frog-eye.git
cd frog-eye
```


Create a virtual environment and install the dependencies with one command:

```bash
sh/setup-env.sh
```

Or manually:

```bash
python3.14 -m venv .venv
source .venv/bin/activate          # in Fish: source .venv/bin/activate.fish
pip install --upgrade pip
pip install -r requirements.txt
```

Run the tests:

```bash
.venv/bin/python -m pytest
```

Leave the environment: `deactivate`. Remove the environment: `rm -rf .venv`.

To freeze the current dependencies:

```bash
pip freeze > requirements.lock.txt
```


## Running the experiments

Run all algorithms to build the final table:

```bash
.venv/bin/python experiments/ocr_all.py
```

The table is saved to `experiments/ocr_all_results.md`.

Run individual algorithms:

```bash
.venv/bin/python experiments/ocr_knn.py
.venv/bin/python experiments/ocr_svm.py
.venv/bin/python experiments/ocr_keras_cnn.py
.venv/bin/python experiments/ocr_keras_mlp.py
.venv/bin/python experiments/ocr_pytorch_cnn.py
.venv/bin/python experiments/ocr_pytorch_cnn2.py
.venv/bin/python experiments/ocr_pytorch_mlp.py
```

Command-line options:

- `--n-train`, `--n-test` — how many images to use for training and testing (`all` — all of them);
- `--cell-sizes` — cell sizes (allowed values: 1, 2, 4, 7, 14, 28);
- `--seed` — random seed for the permutation and training;
- `--show-incorrect` — show the images the algorithm got wrong, in the browser.

For the list of command-line options, run with `-h` or `--help`.


## Project structure

| Folder | Contents |
| --- | --- |
| `src/` | Cell permutation (`permutation.py`), data loading, run parameters, results output. |
| `experiments/` | Experiment scripts: `ocr_knn.py`, `ocr_svm.py`, `ocr_keras_mlp.py`, `ocr_pytorch_mlp.py`, `ocr_keras_cnn.py`, `ocr_pytorch_cnn.py` and the combined run `ocr_all.py`. |
| `tests/` | Tests, for example a check that `unpermute` exactly undoes `permute`. |
| `docs/` | Specification (`spec/`), decisions made (`decisions/`), work log (`log.md`). |
| `tasks/` | Step-by-step tasks that the project was built from. |

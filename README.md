# Malaria image classification

[Portfolio study](https://csinga.github.io/projects/malaria/) · [Figure 1](https://csinga.github.io/media/malaria-1.jpg) · [Figure 2](https://csinga.github.io/media/malaria-2.jpg)

For my MIT Professional Education applied data science capstone, I compared convolutional networks on 64 × 64 RGB microscopy images. Class 0 denotes an uninfected cell and class 1 a parasitized cell. This repository preserves two original notebook runs and provides a new standalone comparison script.

## What the archived runs showed

| Notebook | Recorded test accuracy | What to revisit |
| --- | ---: | --- |
| [CNN with augmentation setup](model3_data_augmentation.ipynb) | 51.77% | The fit call used arrays directly, bypassing the augmentation generator. |
| [VGG16 transfer learning](model4_vgg16.ipynb) | 49.04% | Audit preprocessing, label alignment and the frozen feature extractor before interpreting predictions. |

The reported test set contained 2,600 images. Both runs were close to 50% accuracy. These are exploratory results and do not establish clinical performance. The notebooks reference arrays from the original session. Their saved results are preserved.

## Run the new comparison

[experiment.py](experiment.py) implements a basic CNN, batch normalization, training-only augmentation and VGG16 with its own preprocessing. The script uses sparse binary class IDs, a stratified validation split, early stopping and explicit test metrics.

For a lightweight software check using synthetic squares, run the following in a Python 3.11 or 3.12 virtual environment.

```sh
python -m pip install numpy scikit-learn
python experiment.py --smoke
python -m unittest -v
```

The smoke test uses logistic regression on an artificial signal. It checks the data and metrics path only. The forward-pass test runs when TensorFlow is installed.

For full training, prepare a local NumPy archive with authorized image data. Store `x_train` and `x_test` as uint8 arrays of shape (N, 64, 64, 3) and `y_train` and `y_test` as one-dimensional integer arrays. Keep samples from a given patient in one split. The built-in validation split is image-level, so replace it with a grouped split if multiple images share a patient.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --data local/cells.npz --model baseline
python experiment.py --data local/cells.npz --model batchnorm
python experiment.py --data local/cells.npz --model augmented
python experiment.py --data local/cells.npz --model vgg16
```

VGG16 downloads ImageNet weights on first use. Each run reports accuracy, precision, recall, F1 and a confusion matrix with true classes in rows. The training images and weights are excluded. Use the test split only after fixing the experiment design.

Author · Cedric Singa

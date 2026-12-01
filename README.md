# Background Removal with an EfficientNet U-Net

**A PyTorch reimplementation of my bachelor's thesis, trained on Kaggle's two GPUs and compared with U-Net and U²-Net**

Online shops need photos of products and people on a clean background, and removing the background by hand does not scale. My bachelor's thesis (USTHB, 2024) [1] treats this as binary segmentation: a network decides, for every pixel, whether it belongs to the subject, and everything else is removed.

The thesis proposed a U-Net whose encoder is EfficientNet-B0 pretrained on ImageNet, whose decoder is built from residual blocks, and which is trained with deep supervision. Its batch size and learning rate were chosen with a genetic algorithm. The original code was written in TensorFlow.

This repository reimplements the model in PyTorch and trains it on Kaggle's two T4 GPUs, with runs that continue across Kaggle sessions. It then compares the model with U-Net [2] and U²-Net [3] under one protocol on the P3M-10k portrait dataset [4]. On both test sets of P3M-10k, the thesis model scores higher than the two baselines with 4 to 5 times fewer parameters.

## Quick Start

1. Run [`notebooks/1_prepare_data.ipynb`](notebooks/1_prepare_data.ipynb) on Kaggle (CPU, Internet on), and turn its output into a private Kaggle dataset.
2. Run [`notebooks/2_train_and_evaluate.ipynb`](notebooks/2_train_and_evaluate.ipynb) (GPU T4 x2) with that dataset as an input. It trains the three models, scores them on the test sets and draws the figures of this README.

[Getting Started](#getting-started) gives the details.

## Table of Contents

- [Method](#method)
- [Results](#results)
- [Differences from the Thesis](#differences-from-the-thesis)
- [Limitations](#limitations)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [References](#references)
- [License](#license)

## Method

### Data

P3M-10k [4] contains 9,421 training portraits whose faces are blurred for privacy, and two test sets of 500 portraits each: P3M-500-P, with blurred faces like the training images, and P3M-500-NP, with normal faces. Every image comes with an alpha matte, which gives the opacity of the subject at each pixel. Thresholding it at 0.5 gives the binary mask that the models learn to predict. All images are resized to 320 × 320.

### Model

The model has six levels (Figure 1). Level 1 is the input resolution, and levels 2 to 6 are the features of EfficientNet-B0 [5] at 1/2, 1/4, 1/8, 1/16 and 1/32 of it. The encoder starts from ImageNet weights, so it begins with features that are already useful.

The decoder goes back up from level 6 to level 1. At each level, the deeper features are upsampled by 2 and concatenated with the encoder features of that level, as in U-Net. A Conv-BN-ReLU sequence and two residual blocks [6] follow. Each residual block adds its input to the output of two Conv-BN-ReLU sequences. Level 1 has no encoder features, so it uses two Conv-BN-ReLU sequences applied to the input image instead.

Levels 2 to 5 each produce an extra mask, used only during training as deep supervision [7]. These extra masks push every level of the decoder to learn the subject's shape. The final mask comes from level 1.

<p align="center"><img src="images/architecture.png" width="80%" alt="The thesis model: EfficientNet-B0 encoder, residual decoder and side outputs"></p>

<p align="center"><em>Figure 1. The thesis model. Dashed arrows are skip connections: each decoder level concatenates them with the upsampled deeper features. The side outputs of levels 2 to 5 are used only during training.</em></p>

### Training

The model has five outputs, so the loss is computed on each one and summed. For each output, it is binary cross-entropy plus the Dice loss [8]. U²-Net is trained the same way on its seven outputs, and U-Net on its single output. The three models share every other setting:

| Setting | Value |
|---|---|
| Training images | the 9,421 training images, minus 500 held out to choose the best epoch |
| Batch | 10 images per step, 5 on each GPU |
| Optimiser | Adam, learning rate 1e-4 (the values found by the thesis's genetic algorithm) |
| Epochs | 20, keeping the epoch with the highest IoU on the 500 held-out images |
| Augmentation | each with probability 0.5: horizontal flip, rotation up to ±20°, crop, brightness change, Gaussian noise |

Training runs on both GPUs with PyTorch's DistributedDataParallel. It saves its state after every epoch, so a run stopped by Kaggle's 12-hour limit continues in the next session. Every random choice comes from the seed, the epoch and the image index, so a run that stops and continues ends with the same weights as a run that never stopped. The tests check this.

### Evaluation

The best epoch of each model is scored on P3M-500-P and P3M-500-NP. Each predicted mask is thresholded at 0.5 and compared with the true mask. The scores are averaged over the images of each test set:

| Metric | What it measures | Best |
|---|---|---|
| IoU | the overlap between the predicted and the true subject, divided by their union | 1 |
| Precision | the share of the kept pixels that really belong to the subject | 1 |
| Recall | the share of the subject that is kept | 1 |
| Dice | another overlap score, closely related to IoU | 1 |
| MAE | the mean absolute difference between the predicted probability map, before thresholding, and the true mask | 0 |

IoU, precision and recall are the metrics of the thesis. Dice and MAE are added.

## Results

Table 1 compares the three models on the two test sets.

| Model | Parameters | IoU, P3M-500-P | IoU, P3M-500-NP | MAE, P3M-500-P | MAE, P3M-500-NP |
|---|---|---|---|---|---|
| **Thesis model** | **8.2 M** | **0.9823** | **0.9811** | **0.0071** | **0.0079** |
| U²-Net | 44.0 M | 0.9572 | 0.9600 | 0.0182 | 0.0195 |
| U-Net | 31.0 M | 0.9363 | 0.9457 | 0.0263 | 0.0269 |

<p align="center"><em>Table 1. Test scores of the best epoch of each model. Higher IoU and lower MAE are better.</em></p>

Figure 2 adds precision, recall and Dice, and shows the same order on every metric.

<p align="center"><img src="images/test_scores.png" width="80%" alt="IoU, precision, recall and Dice of the three models on P3M-500-P and P3M-500-NP"></p>

<p align="center"><em>Figure 2. The four overlap scores of each model on the two test sets. The axis starts at 0.92.</em></p>

Figure 3 shows the cut-outs on three test images. On the first two, the three models give similar results and differ only in small details, such as the earring. On the third, a dark photo, U-Net keeps pieces of the background, while the thesis model and U²-Net do not.

<p align="center"><img src="images/examples.png" width="100%" alt="Cut-outs of the three models on three test images"></p>

<p align="center"><em>Figure 3. Cut-outs on three P3M-500-P images, whose faces are blurred in the dataset. The removed background is shown as a checkerboard.</em></p>

The results show three things:

1. **The thesis model is the most accurate and the smallest.** It scores best on every metric and on both test sets, with 8.2 M parameters against 31.0 M for U-Net and 44.0 M for U²-Net.
2. **The pretrained encoder likely explains much of the gap.** The thesis model is the only one of the three that starts from ImageNet weights. After its first epoch, it already reaches a validation IoU of 0.960. U²-Net needs 19 epochs to pass that score, and U-Net never reaches it in 20 epochs.
3. **Training on blurred faces does not hurt on normal faces here.** Each model scores about the same on P3M-500-NP, whose faces are not blurred, as on P3M-500-P.

## Differences from the Thesis

The thesis does not record every setting. Where a detail was missing, the choice made here is listed below:

- **Framework:** PyTorch instead of TensorFlow and Keras.
- **Unrecorded settings:** the image size (320 × 320), the EfficientNet variant (B0), and the decoder widths (256, 128, 64, 32 and 16 channels from level 5 to level 1).
- **Data split:** the official P3M-10k split. The best epoch is chosen on 500 training images, and the two test sets are used only for the final scores.
- **Augmentation:** all transforms are applied from the first epoch, with rotations limited to ±20°.
- **Genetic algorithm:** not part of this version. The batch size and learning rate it found are used directly.

## Limitations

- **The masks are binary.** Partly transparent regions, such as strands of hair, are either fully kept or fully removed.
- **Each model was trained once.** The gaps between the thesis model and the baselines are large, but small differences, such as those between the two test sets, may change with another random seed.
- **Training may have stopped early.** All three models reached their best epoch at the end of training (epoch 19 or 20), so longer training could change the size of the gaps.

## Getting Started

### On Kaggle

1. **Prepare the data.** Import [`1_prepare_data.ipynb`](notebooks/1_prepare_data.ipynb), set the accelerator to **None** and turn **Internet** on, then click **Save Version → Save & Run All (Commit)**. It downloads P3M-10k from the link of its official repository, which means accepting its [release agreement](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf). When the run ends, open its **Output**, click **New Dataset**, and keep the dataset private.
2. **Train and evaluate.** Import [`2_train_and_evaluate.ipynb`](notebooks/2_train_and_evaluate.ipynb), choose **GPU T4 x2**, add the dataset as an input, and run it the same way. It trains the thesis model, U²-Net and U-Net one after the other, scores them on the two test sets, and draws the figures. If the log ends with `NOT FINISHED`, add that version's output as an input and run **Save & Run All** again. The work continues where it stopped.

### Removing the background of your own images

Download `effunet_s1_best.pth` from the notebook's output (`run/ckpt/`), then run:

```sh
pip install -r requirements.txt
python predict.py --weights effunet_s1_best.pth --images my_photos/ --out cutouts/
```

Each image is resized to 320 × 320 and its mask is predicted, then resized back to the original size. The result is saved as a PNG with a transparent background.

### Running the tests

The tests run on CPU, on a small fake copy of P3M-10k:

```sh
pip install -r requirements.txt
python -m pytest tests -v
```

They check three things. A run paused twice ends with exactly the same weights as a run that never stopped. The training notebook continues a run from one Kaggle version to the next. The notebooks contain the same code as the scripts.

## Repository Structure

```
├── notebooks/
│   ├── 1_prepare_data.ipynb         # download and resize P3M-10k (Kaggle, CPU)
│   └── 2_train_and_evaluate.ipynb   # train, score and compare the three models (Kaggle, GPU T4 x2)
├── prepare_data.py            # P3M-10k zip -> 320 x 320 arrays
├── models.py                  # the thesis model, U-Net and U²-Net
├── u2net.py                   # U²-Net, from its official repository
├── data.py                    # data loading, augmentation, loss and metrics
├── train.py                   # distributed, resumable training
├── evaluate.py                # test scores
├── figures.py                 # the figures of this README
├── predict.py                 # background removal on your own images
├── tools/build_notebooks.py   # writes the notebooks from the scripts
└── tests/                     # CPU tests on a fake P3M-10k
```

## References

1. Y. Toukal and M. Y. Brik Chaouche. *Personnalisation d'images dans le domaine de l'e-commerce par l'utilisation d'un modèle d'IA*. Bachelor's thesis, University of Science and Technology Houari Boumediene (USTHB), 2024.
2. O. Ronneberger, P. Fischer and T. Brox. U-Net: convolutional networks for biomedical image segmentation. *MICCAI*, 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
3. X. Qin, Z. Zhang, C. Huang, M. Dehghan, O. R. Zaiane and M. Jagersand. U²-Net: going deeper with nested U-structure for salient object detection. *Pattern Recognition*, 106, 2020. [arXiv:2005.09007](https://arxiv.org/abs/2005.09007)
4. J. Li, S. Ma, J. Zhang and D. Tao. Privacy-preserving portrait matting. *ACM Multimedia*, 2021. [arXiv:2104.14222](https://arxiv.org/abs/2104.14222)
5. M. Tan and Q. V. Le. EfficientNet: rethinking model scaling for convolutional neural networks. *ICML*, 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
6. K. He, X. Zhang, S. Ren and J. Sun. Deep residual learning for image recognition. *CVPR*, 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
7. C.-Y. Lee, S. Xie, P. Gallagher, Z. Zhang and Z. Tu. Deeply-supervised nets. *AISTATS*, 2015. [arXiv:1409.5185](https://arxiv.org/abs/1409.5185)
8. F. Milletari, N. Navab and S.-A. Ahmadi. V-Net: fully convolutional neural networks for volumetric medical image segmentation. *3DV*, 2016. [arXiv:1606.04797](https://arxiv.org/abs/1606.04797)

## License

The code is distributed under the MIT License. See [`LICENSE`](LICENSE) for more information. [`u2net.py`](u2net.py) comes from the official U²-Net repository and keeps its Apache License 2.0 ([`LICENSES/U2NET`](LICENSES/U2NET)). P3M-10k is not included; it is downloaded under its own release agreement.

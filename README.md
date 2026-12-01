# A Lightweight EfficientNet U-Net for Background Removal

**On the P3M-10k portrait dataset, a small pretrained encoder with a residual decoder removes backgrounds more accurately than U-Net and U²-Net, with 4 to 5 times fewer parameters.**

<p align="center"><img src="images/examples.png" width="100%" alt="Cut-outs of the three networks on three test portraits"></p>

<p align="center"><em>Cut-outs of the three networks on three test portraits from P3M-10k, whose faces are blurred in the dataset. The removed background is shown as a checkerboard.</em></p>

## Overview

Background removal can be treated as binary segmentation. A network labels every pixel as subject or background, and the background pixels are then removed. Networks often used for this task, such as U-Net [1] and U²-Net [2], have tens of millions of parameters and are trained from scratch.

This project, from my bachelor's thesis [3], asks whether a much smaller network can do better when its encoder starts from ImageNet weights. The model pairs an EfficientNet-B0 encoder [4] with a U-Net decoder built from residual blocks [5], and it is trained with deep supervision [6].

On the P3M-10k portrait dataset [7], the model reaches an IoU of 0.982 with 8.2 M parameters, while U²-Net reaches 0.957 with 44.0 M and U-Net 0.936 with 31.0 M. All three networks are trained on portraits whose faces are blurred for privacy, yet they keep their accuracy on portraits with normal faces.

## Quick Start

1. Run [`notebooks/1_prepare_data.ipynb`](notebooks/1_prepare_data.ipynb) on Kaggle (CPU, Internet on), and turn its output into a private Kaggle dataset.
2. Run [`notebooks/2_train_and_evaluate.ipynb`](notebooks/2_train_and_evaluate.ipynb) (GPU T4 x2) with that dataset as an input. It trains the three networks, scores them on the test sets and draws the figures of this README.

[Getting Started](#getting-started) gives the details.

## Table of Contents

- [Motivation](#motivation)
- [Method](#method)
- [Experiments](#experiments)
- [Limitations and Next Steps](#limitations-and-next-steps)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [References](#references)
- [License](#license)

## Motivation

Online shops and photo editors need clean cut-outs of people and products. Most segmentation networks used for this follow the encoder-decoder design of U-Net [1], in which an encoder reduces the image to compact features and a decoder brings them back to full resolution, using skip connections from the encoder to recover details. U²-Net [2] pushes this design further by placing small U-Nets inside a larger one, which lets it learn rich features from scratch, without a backbone pretrained on image classification. It is widely used for background removal, for example in the rembg tool [8], but it has 44.0 M parameters.

Pretraining offers another route. An encoder trained on ImageNet [9] has already learned edges, textures and object parts, so the segmentation network has less to learn from its own data. EfficientNet [4] reaches high ImageNet accuracy with few parameters by scaling the depth, width and input resolution of a network together, and B0 is its smallest version. This project therefore asks whether a small pretrained encoder with a light decoder is enough to outperform larger networks trained from scratch.

P3M-10k [7] adds a second question. Its training portraits have blurred faces, to protect the privacy of the people in them, while one of its two test sets keeps the faces as they are. Comparing the two test sets shows whether networks trained on privacy-protected images still work on normal photos.

## Method

### Architecture

The model has six levels, shown in Figure 1. Level 1 is the input resolution, and levels 2 to 6 are the features of EfficientNet-B0 at 1/2, 1/4, 1/8, 1/16 and 1/32 of it. The encoder starts from ImageNet weights.

The decoder goes back up from level 6 to level 1. At each level, it upsamples the deeper features by 2 and concatenates them with the encoder features of that level, as in U-Net. A Conv-BN-ReLU sequence and two residual blocks follow. Each residual block adds its input to the output of two Conv-BN-ReLU sequences, which keeps the decoder easy to train. Level 1 has no encoder features, so it takes two Conv-BN-ReLU sequences applied to the input image instead.

Levels 2 to 5 each produce an extra mask, which is used only during training as deep supervision. These extra masks push every level of the decoder, not only the last one, to learn the shape of the subject. The final mask comes from level 1.

<p align="center"><img src="images/architecture.png" width="80%" alt="The model, with its EfficientNet-B0 encoder, residual decoder and side outputs"></p>

<p align="center"><em>Figure 1. The model. Dashed arrows are skip connections, which each decoder level concatenates with the upsampled deeper features. The side outputs of levels 2 to 5 are used only during training.</em></p>

### Training

Since the model has five outputs, the loss is computed on each of them and summed. For each output, the loss adds binary cross-entropy, which scores every pixel on its own, to the Dice loss [10], which scores the overlap of the whole mask. U²-Net is trained the same way on its seven outputs, and U-Net on its single output.

The three networks follow the same protocol, given in the table below, so that the comparison reflects the networks rather than their training.

| Setting | Value |
|---|---|
| Training images | the 9,421 training images, minus 500 held out to choose the best epoch |
| Image size | 320 × 320 |
| Batch | 10 images per step, 5 on each GPU |
| Optimiser | Adam, learning rate 1e-4 |
| Epochs | 20, keeping the epoch with the highest IoU on the 500 held-out images |
| Augmentation | horizontal flip, rotation up to ±20°, crop, brightness change and Gaussian noise, each applied with probability 0.5 |

The batch size and the learning rate come from a genetic algorithm search carried out in the thesis.

Training runs on two GPUs with PyTorch's DistributedDataParallel and saves its full state after every epoch, so a run stopped by Kaggle's 12-hour session limit continues in the next session. Because every random choice is derived from the seed, the epoch and the image index, an interrupted run ends with exactly the same weights as a run that never stopped, which the tests check.

## Experiments

### Dataset

P3M-10k [7] contains 9,421 training portraits and two test sets of 500 portraits each. The faces in P3M-500-P are blurred like those of the training images, while the faces in P3M-500-NP are not. Every image comes with an alpha matte, which gives the opacity of the subject at each pixel, and thresholding it at 0.5 gives the binary mask that the networks learn to predict. The test sets are used only for the final scores.

### Metrics

The best epoch of each network is scored on both test sets. Each predicted mask is thresholded at 0.5 and compared with the true mask, and the scores are averaged over the images of each set. The table below describes the five metrics.

| Metric | What it measures | Best |
|---|---|---|
| IoU | the overlap between the predicted and the true subject, divided by their union | 1 |
| Precision | the share of the kept pixels that really belong to the subject | 1 |
| Recall | the share of the subject that is kept | 1 |
| Dice | another overlap score, closely related to IoU | 1 |
| MAE | the mean absolute difference between the predicted probability map, before thresholding, and the true mask | 0 |

### Results

Table 1 compares the three networks on the two test sets.

| Network | Parameters | IoU, P3M-500-P | IoU, P3M-500-NP | MAE, P3M-500-P | MAE, P3M-500-NP |
|---|---|---|---|---|---|
| **EfficientNet U-Net (ours)** | **8.2 M** | **0.9823** | **0.9811** | **0.0071** | **0.0079** |
| U²-Net [2] | 44.0 M | 0.9572 | 0.9600 | 0.0182 | 0.0195 |
| U-Net [1] | 31.0 M | 0.9363 | 0.9457 | 0.0263 | 0.0269 |

<p align="center"><em>Table 1. Test scores of the best epoch of each network. Higher IoU and lower MAE are better.</em></p>

Figure 2 adds precision, recall and Dice, and the networks keep the same order on every metric.

<p align="center"><img src="images/test_scores.png" width="80%" alt="IoU, precision, recall and Dice of the three networks on P3M-500-P and P3M-500-NP"></p>

<p align="center"><em>Figure 2. The four overlap scores of each network on the two test sets. The axis starts at 0.92.</em></p>

The cut-outs at the top of this page tell the same story. On the first two portraits, the three networks give similar results and differ only in small details, such as the earring. On the third, a dark photo, U-Net keeps pieces of the background, while the EfficientNet U-Net and U²-Net do not.

### Discussion

These results suggest that a small pretrained network is enough for this task. The EfficientNet U-Net scores best on every metric and on both test sets, although it has 8.2 M parameters against 31.0 M for U-Net and 44.0 M for U²-Net.

Pretraining likely explains much of this gap, since the EfficientNet U-Net is the only one of the three networks that starts from ImageNet weights. After its first epoch, it already reaches a validation IoU of 0.960, a score that U²-Net passes only at epoch 19 and that U-Net never reaches in 20 epochs.

Training on blurred faces also carries over to normal faces. The EfficientNet U-Net loses only 0.001 IoU from P3M-500-P to P3M-500-NP, and U-Net and U²-Net even score slightly higher on P3M-500-NP. At this resolution, training on privacy-protected portraits therefore costs these networks almost no accuracy on normal photos.

## Limitations and Next Steps

The EfficientNet U-Net differs from the baselines both in its design and in its pretrained encoder, and this study does not separate the two. Training it from random weights, which `train.py` supports with `--random-encoder 1`, would show how much each one contributes.

The results also come with three caveats. The masks are binary, so partly transparent regions such as strands of hair are either fully kept or fully removed. Each network was trained once, so small differences, such as those between the two test sets, may change with another random seed, even though the gaps between the EfficientNet U-Net and the baselines are large. Finally, all three networks reached their best epoch at the end of training, at epoch 19 or 20, so longer training could change the size of the gaps.

## Getting Started

### On Kaggle

1. **Prepare the data.** Import [`1_prepare_data.ipynb`](notebooks/1_prepare_data.ipynb), set the accelerator to **None**, turn **Internet** on, and click **Save Version → Save & Run All (Commit)**. The notebook downloads P3M-10k from the link of its official repository, which means accepting its [release agreement](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf). When the run ends, open its **Output**, click **New Dataset**, and keep the dataset private.
2. **Train and evaluate.** Import [`2_train_and_evaluate.ipynb`](notebooks/2_train_and_evaluate.ipynb), choose **GPU T4 x2**, add the dataset as an input, and run it the same way. The notebook trains the EfficientNet U-Net, U²-Net and U-Net one after the other, scores them on the two test sets, and draws the figures. If the log ends with `NOT FINISHED`, add that version's output as an input and run **Save & Run All** again, and the work continues where it stopped.

### Removing the background of your own images

Download `effunet_s1_best.pth` from the `run/ckpt/` folder of the notebook's output, then run the commands below.

```sh
pip install -r requirements.txt
python predict.py --weights effunet_s1_best.pth --images my_photos/ --out cutouts/
```

Each image is resized to 320 × 320, its mask is predicted and resized back to the original size, and the result is saved as a PNG with a transparent background.

### Running the tests

The tests run on CPU, on a small fake copy of P3M-10k.

```sh
pip install -r requirements.txt
python -m pytest tests -v
```

They check that a run paused twice ends with exactly the same weights as a run that never stopped, that the training notebook continues a run from one Kaggle version to the next, and that the notebooks contain the same code as the scripts.

## Repository Structure

```
├── notebooks/
│   ├── 1_prepare_data.ipynb         # download and resize P3M-10k (Kaggle, CPU)
│   └── 2_train_and_evaluate.ipynb   # train, score and compare the three networks (Kaggle, GPU T4 x2)
├── prepare_data.py            # P3M-10k zip -> 320 x 320 arrays
├── models.py                  # the EfficientNet U-Net, U-Net and U²-Net
├── u2net.py                   # U²-Net, from its official repository
├── data.py                    # data loading, augmentation, loss and metrics
├── train.py                   # distributed, resumable training
├── evaluate.py                # test scores
├── figures.py                 # the figures of this README
├── predict.py                 # background removal on your own images
├── tools/build_notebooks.py   # writes the notebooks from the scripts
└── tests/                     # CPU tests on a fake P3M-10k
```

## Citation

```bibtex
@thesis{toukal2024background,
  author = {Toukal, Younes and Brik Chaouche, M. Y.},
  title  = {Personnalisation d'images dans le domaine de l'e-commerce par l'utilisation d'un mod{\`e}le d'IA},
  type   = {Bachelor's thesis},
  school = {University of Science and Technology Houari Boumediene (USTHB)},
  year   = {2024}
}
```

## References

1. O. Ronneberger, P. Fischer and T. Brox. U-Net: convolutional networks for biomedical image segmentation. *MICCAI*, 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
2. X. Qin, Z. Zhang, C. Huang, M. Dehghan, O. R. Zaiane and M. Jagersand. U²-Net: going deeper with nested U-structure for salient object detection. *Pattern Recognition*, 106, 2020. [arXiv:2005.09007](https://arxiv.org/abs/2005.09007)
3. Y. Toukal and M. Y. Brik Chaouche. *Personnalisation d'images dans le domaine de l'e-commerce par l'utilisation d'un modèle d'IA*. Bachelor's thesis, University of Science and Technology Houari Boumediene (USTHB), 2024.
4. M. Tan and Q. V. Le. EfficientNet: rethinking model scaling for convolutional neural networks. *ICML*, 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
5. K. He, X. Zhang, S. Ren and J. Sun. Deep residual learning for image recognition. *CVPR*, 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
6. C.-Y. Lee, S. Xie, P. Gallagher, Z. Zhang and Z. Tu. Deeply-supervised nets. *AISTATS*, 2015. [arXiv:1409.5185](https://arxiv.org/abs/1409.5185)
7. J. Li, S. Ma, J. Zhang and D. Tao. Privacy-preserving portrait matting. *ACM Multimedia*, 2021. [arXiv:2104.14222](https://arxiv.org/abs/2104.14222)
8. D. Gatis. rembg, a tool to remove image backgrounds. [github.com/danielgatis/rembg](https://github.com/danielgatis/rembg)
9. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei. ImageNet: a large-scale hierarchical image database. *CVPR*, 2009.
10. F. Milletari, N. Navab and S.-A. Ahmadi. V-Net: fully convolutional neural networks for volumetric medical image segmentation. *3DV*, 2016. [arXiv:1606.04797](https://arxiv.org/abs/1606.04797)

## License

The code is distributed under the MIT License, given in [`LICENSE`](LICENSE). [`u2net.py`](u2net.py) comes from the official U²-Net repository and keeps its Apache License 2.0 ([`LICENSES/U2NET`](LICENSES/U2NET)). P3M-10k is not included, and it is downloaded under its own release agreement.

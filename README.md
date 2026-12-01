# A Lightweight EfficientNet U-Net for Background Removal

Removing the background of a photo is a common need in online shops and photo editing, and it is usually treated as binary segmentation, in which a network decides for every pixel whether it belongs to the subject or to the background. The networks most often used for this task, such as U-Net [1] and U²-Net [2], learn everything from their training data and rely on tens of millions of parameters to do it well. This raises a simple question, which my bachelor's thesis [3] set out to answer, namely whether a much smaller network can do better when it starts from features already learned on a large collection of images.

To answer it, the thesis proposed a network that pairs EfficientNet-B0 [4], a compact encoder pretrained on ImageNet [5], with a U-Net decoder built from residual blocks [6] and trained with deep supervision [7]. This repository trains that network and the two baselines under the same protocol on P3M-10k [8], a portrait dataset whose training faces are blurred for privacy, so the same experiment also shows whether privacy-protected training data still works on ordinary photos.

The answer is encouraging on both counts. With only 8.2 M parameters, the EfficientNet U-Net reaches an IoU of 0.982, ahead of U²-Net (0.957 with 44.0 M parameters) and U-Net (0.936 with 31.0 M), and all three networks keep their accuracy on portraits whose faces are not blurred. Figure 1 gives a first look at these differences on three test portraits, and the sections below describe the model, the experiments and the results in detail.

<p align="center"><img src="images/examples.png" width="100%" alt="Cut-outs of the three networks on three test portraits"></p>

<p align="center"><em>Figure 1. Cut-outs of the three networks on three test portraits from P3M-10k, whose faces are blurred in the dataset, with the removed background shown as a checkerboard.</em></p>

## Method

The design starts from the observation that the encoder of a segmentation network does the same job as an image classifier, turning pixels into features that describe what the image contains. Instead of learning this from a few thousand portraits, the model borrows the encoder of EfficientNet-B0, the smallest member of a family of classifiers that reach high ImageNet accuracy with few parameters by scaling their depth, width and input resolution together [4].

As Figure 2 shows, this encoder gives the model six levels, from the input resolution at level 1 down to 1/32 of it at level 6. The decoder then climbs back from level 6 to level 1, and at each level it upsamples the deeper features by two and concatenates them with the encoder features of the same level, as in U-Net, so that the details lost on the way down can be recovered. The concatenated features pass through a Conv-BN-ReLU sequence and two residual blocks, each of which adds its input to the output of two Conv-BN-ReLU sequences, which keeps the decoder easy to train. Since level 1 has no encoder features to receive, it applies two Conv-BN-ReLU sequences to the input image itself.

Because a deep decoder learns slowly when the loss reaches it only through its last layer, levels 2 to 5 also predict a mask of their own during training. This deep supervision pulls every level towards the shape of the subject, while at test time only the mask of level 1 is kept.

<p align="center"><img src="images/architecture.png" width="80%" alt="The EfficientNet U-Net, with its EfficientNet-B0 encoder, residual decoder and side outputs"></p>

<p align="center"><em>Figure 2. The EfficientNet U-Net. Dashed arrows are skip connections, which each decoder level concatenates with the upsampled deeper features, and the side outputs of levels 2 to 5 are used only during training.</em></p>

Each of the five masks contributes to the loss, which adds binary cross-entropy, scoring every pixel on its own, to the Dice loss [9], scoring the overlap of the whole mask, and sums the result over the outputs. The network is trained for 20 epochs on images resized to 320 × 320, with the Adam optimiser, a learning rate of 1e-4 and batches of 10 images, values that come from a genetic algorithm search carried out in the thesis. During training, each image is flipped horizontally, rotated by up to ±20°, cropped, brightened or darkened, and given Gaussian noise, each of these with a probability of one half. Five hundred training images are kept aside throughout, and the epoch that scores the highest IoU on them is the one that is finally evaluated.

Training runs on two GPUs with PyTorch's DistributedDataParallel, five images on each, and saves its full state after every epoch, so that a run stopped by Kaggle's 12-hour session limit can continue in the next session. Since every random choice is derived from the seed, the epoch and the image index, an interrupted run ends with exactly the same weights as one that never stopped, a property that the tests of this repository check.

## Experiments

To compare the EfficientNet U-Net with U-Net and U²-Net fairly, the two baselines are trained in exactly the same way, with U²-Net supervised on its seven outputs and U-Net on its single output, and all three networks are evaluated on the same data.

The data come from P3M-10k [8], which contains 9,421 training portraits and two test sets of 500 portraits each. In the training images and in the first test set, P3M-500-P, the faces are blurred to protect the privacy of the people shown, whereas the second test set, P3M-500-NP, keeps them as they are, and this difference is what makes the comparison between the two sets informative. Every image comes with an alpha matte that gives the opacity of the subject at each pixel, and thresholding it at 0.5 yields the binary mask that the networks learn to predict.

Each network is evaluated by thresholding its predicted mask at 0.5 and comparing it with the true mask. The main score is the intersection over union (IoU), the overlap between the predicted and the true subject divided by their union, and it is complemented by precision, the share of the kept pixels that truly belong to the subject, by recall, the share of the subject that is kept, and by the closely related Dice score. The mean absolute error (MAE) is computed on the probability map before thresholding, so it also reflects how confident each network is. All scores are averaged over the images of each test set.

Table 1 summarises the results. The EfficientNet U-Net scores best on both test sets, in IoU as well as in MAE, even though it has about four to five times fewer parameters than the baselines.

| Network | Parameters | IoU, P3M-500-P | IoU, P3M-500-NP | MAE, P3M-500-P | MAE, P3M-500-NP |
|---|---|---|---|---|---|
| **EfficientNet U-Net (ours)** | **8.2 M** | **0.9823** | **0.9811** | **0.0071** | **0.0079** |
| U²-Net [2] | 44.0 M | 0.9572 | 0.9600 | 0.0182 | 0.0195 |
| U-Net [1] | 31.0 M | 0.9363 | 0.9457 | 0.0263 | 0.0269 |

<p align="center"><em>Table 1. Test scores of the best epoch of each network, where higher IoU and lower MAE are better.</em></p>

The same ranking holds for precision, recall and Dice, as Figure 3 shows, and it is also visible in the cut-outs of Figure 1. On the first two portraits, the three networks agree except for small details such as the earring, whereas on the third, a dark photo, U-Net keeps several pieces of the background that the other two networks remove.

<p align="center"><img src="images/test_scores.png" width="80%" alt="IoU, precision, recall and Dice of the three networks on P3M-500-P and P3M-500-NP"></p>

<p align="center"><em>Figure 3. The four overlap scores of each network on the two test sets, on an axis that starts at 0.92.</em></p>

## Discussion

These results suggest that a small pretrained network is enough for this task, and that pretraining is probably the main reason. The EfficientNet U-Net is the only one of the three networks that starts from ImageNet weights, and the advantage appears early in training, since after a single epoch it already reaches a validation IoU of 0.960, a score that U²-Net only passes at epoch 19 and that U-Net never reaches within 20 epochs.

The comparison between the two test sets is also reassuring for privacy-preserving datasets. Although all three networks saw only blurred faces during training, the EfficientNet U-Net loses just 0.001 IoU on the portraits with normal faces, and U-Net and U²-Net even score slightly higher on them. At the resolution used here, training on privacy-protected portraits therefore costs these networks almost no accuracy on ordinary photos.

## Limitations and Future Work

Some of these conclusions still need confirmation. Because the EfficientNet U-Net differs from the baselines both in its design and in its pretrained encoder, this study cannot separate the two, and training it from random weights, which `train.py` already supports with `--random-encoder 1`, would show how much each one contributes. Each network was also trained only once, so small differences such as those between the two test sets may change with another random seed, even though the gaps between the EfficientNet U-Net and the baselines are large. In addition, all three networks reached their best epoch at the very end of training, which suggests that longer training could still change the size of these gaps. Finally, the masks are binary, so partly transparent regions such as strands of hair are either fully kept or fully removed.

## Reproducing the Results

The whole pipeline runs on Kaggle in two notebooks. The first one, [`1_prepare_data.ipynb`](notebooks/1_prepare_data.ipynb), runs on CPU with Internet turned on. It downloads P3M-10k from the link of its official repository, which means accepting its [release agreement](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf), resizes every image to 320 × 320, and saves the result, which then becomes a private Kaggle dataset once you open the version's **Output** and click **New Dataset**. The second one, [`2_train_and_evaluate.ipynb`](notebooks/2_train_and_evaluate.ipynb), runs on two T4 GPUs with that dataset as an input, and it trains the three networks one after the other before scoring them and drawing the figures of this page. If a version ends with `NOT FINISHED` because of the 12-hour limit, adding its output as an input and running **Save & Run All** again continues the work where it stopped.

Once the EfficientNet U-Net is trained, it can remove the background of your own photos. After downloading `effunet_s1_best.pth` from the `run/ckpt/` folder of the notebook's output, the commands below resize each image to 320 × 320, predict its mask, resize the mask back to the original size and save the result as a PNG with a transparent background.

```sh
pip install -r requirements.txt
python predict.py --weights effunet_s1_best.pth --images my_photos/ --out cutouts/
```

The tests run on CPU with a small fake copy of P3M-10k, and they check that a run paused twice ends with the same weights as an uninterrupted one, that the training notebook continues a run from one Kaggle version to the next, and that the notebooks contain the same code as the scripts.

```sh
python -m pytest tests -v
```

The code is organised as follows, with both notebooks generated from the scripts by `tools/build_notebooks.py`.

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
├── figures.py                 # the figures of this page
├── predict.py                 # background removal on your own images
├── tools/build_notebooks.py   # writes the notebooks from the scripts
└── tests/                     # CPU tests on a fake P3M-10k
```

## Citation

If this work is useful to you, please cite the thesis.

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
5. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei. ImageNet: a large-scale hierarchical image database. *CVPR*, 2009.
6. K. He, X. Zhang, S. Ren and J. Sun. Deep residual learning for image recognition. *CVPR*, 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
7. C.-Y. Lee, S. Xie, P. Gallagher, Z. Zhang and Z. Tu. Deeply-supervised nets. *AISTATS*, 2015. [arXiv:1409.5185](https://arxiv.org/abs/1409.5185)
8. J. Li, S. Ma, J. Zhang and D. Tao. Privacy-preserving portrait matting. *ACM Multimedia*, 2021. [arXiv:2104.14222](https://arxiv.org/abs/2104.14222)
9. F. Milletari, N. Navab and S.-A. Ahmadi. V-Net: fully convolutional neural networks for volumetric medical image segmentation. *3DV*, 2016. [arXiv:1606.04797](https://arxiv.org/abs/1606.04797)

## License

The code is distributed under the MIT License given in [`LICENSE`](LICENSE), except for [`u2net.py`](u2net.py), which comes from the official U²-Net repository and keeps its Apache License 2.0 ([`LICENSES/U2NET`](LICENSES/U2NET)). P3M-10k itself is not included and is downloaded under its own release agreement.

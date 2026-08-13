# Hybrid Gemstone Classification

A hybrid deep learning model for gemstone classification that combines deep visual features from a pretrained ResNet18 with handcrafted color and texture features.

The model uses feature fusion followed by a Squeeze-and-Excitation (SE) attention mechanism to improve the representation used for final gemstone classification.

## Overview

Gemstone images can contain useful information in both high-level visual patterns and low-level characteristics such as color and texture.

This project combines both types of information:

```text
                    Gemstone Image
                          |
              +-----------+-----------+
              |                       |
              v                       v
          ResNet18              Handcrafted Features
        Deep Features            Color + Texture
              |                       |
           512-D                    514-D
              |                       |
              |                  FC + ReLU
              |                       |
              |                    128-D
              +-----------+-----------+
                          |
                          v
                    Feature Fusion
                       640-D
                          |
                          v
                   SE Attention
                          |
                          v
                  Fully Connected
                       256-D
                          |
                          v
                  Classification
                          |
                          v
                   Gemstone Class



Dataset

The dataset used in this project is a self-built gemstone image dataset.

Images are organized by gemstone class:

dataset/
├── class_1/
├── class_2/
├── class_3/
└── ...

The dataset is randomly divided into:

80% training
20% validation

The dataset is not included in this repository.

Feature Extraction
1. Deep Features

A pretrained ResNet18 model is used as the CNN backbone.

The original classification layer is removed:

self.cnn.fc = nn.Identity()

This produces a 512-dimensional deep visual representation for each image.

2. Color Features

A 3D RGB color histogram is extracted using OpenCV.

The histogram uses:

8 × 8 × 8 = 512 features

These features represent the color distribution of the gemstone.

3. Texture Features

Texture information is extracted using the Gray-Level Co-occurrence Matrix (GLCM).

Two properties are used:

Contrast
Homogeneity

Therefore:

512 color features
+ 2 texture features
--------------------
514 handcrafted features

The handcrafted features are projected from 514 dimensions to 128 dimensions using a fully connected layer.

Feature Fusion

The two feature branches are combined:

ResNet18 Features       = 512
Handcrafted Features    = 128
                           ---
Fused Representation    = 640

The fused representation contains both learned visual information and explicitly engineered color/texture information.

Attention Mechanism

A Squeeze-and-Excitation (SE) block is applied after feature fusion.

The SE block learns feature importance weights and allows the model to emphasize more informative feature dimensions before classification.

640-D Fused Features
        |
        v
   SE Attention
        |
        v
Weighted Features
Classification

The final classifier consists of:

640
 |
 v
Linear(640 → 256)
 |
 v
ReLU
 |
 v
Dropout(0.4)
 |
 v
Linear(256 → Number of Classes)

The model is trained using:

Loss: Cross Entropy Loss
Optimizer: Adam
Learning rate: 1e-4
Batch size: 8
Epochs: 7
Input size: 224 × 224
Backbone: ResNet18 pretrained on ImageNet
Data Augmentation

Training images are augmented using:

Resize to 224 × 224
Random horizontal flip
Random rotation up to 20°
Color jitter
Tensor conversion

These transformations help the model handle variations in orientation and image appearance.

Results

The model achieved the following validation performance:

Epoch	Train Accuracy	Validation Accuracy
1	27.89%	66.77%
2	56.26%	79.07%
3	69.05%	85.75%
4	77.48%	88.09%
5	83.15%	90.19%
6	85.81%	91.98%
7	88.28%	90.22%
Best Result
Best Validation Accuracy: 91.98%
Best Validation Loss:     0.3288
Best Epoch:               6




Technologies
Python
PyTorch
Torchvision
OpenCV
NumPy
Scikit-image
ResNet18
GLCM
Squeeze-and-Excitation Attention
Transfer Learning


Key Contributions
Built a custom gemstone image dataset.
Applied transfer learning using ResNet18.
Combined deep CNN features with handcrafted image features.
Used RGB color histograms for color representation.
Used GLCM contrast and homogeneity for texture representation.
Applied feature-level fusion.
Added an SE attention mechanism to the fused representation.
Achieved 91.98% validation accuracy in the reported training run.

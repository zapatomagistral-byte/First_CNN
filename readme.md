This project represents a fundamental milestone in my Deep Learning learning journey. After implementing fully connected neural networks (MLPs), I decided to make the leap to Convolutional Neural Networks (CNNs) to classify color images (CIFAR-10).

However, in order to never lose sight of the mathematical foundations and deeply understand how PyTorch operates behind the scenes, **I decided to build this CNN using only the functional module (`torch.nn.functional`) and raw tensors, completely omitting `nn.Module`, `nn.Conv2d`, and any built-in optimizers.**

This README documents both the architectural transition theory and the reasoning behind this strict learning progression in PyTorch.

---

## 1. The Transition: From MLP to CNN

When moving from classifying simple grayscale digits to color images (CIFAR-10), the limitations of traditional MLPs immediately become apparent:

* **The Dimensionality and Channels Problem:** An MLP requires flattening the image into a one-dimensional vector. For a $32 \times 32 \times 3$ (RGB) CIFAR-10 image, this translates to an input of $3072$ values. By doing this, **we completely destroy the spatial relationships** (pixels that are contiguous in 2D space are separated in the vector).
* **Parameter Explosion:** If we were to connect the input directly to a hidden layer of 512 neurons, we would have $1,572,864$ parameters in the very first layer. The network would immediately become extremely heavy and highly prone to overfitting.

### How the CNN in this codebase solves this:
1. **Local Receptive Fields:** Instead of every neuron looking at the entire image, we apply convolutions with $3 \times 3$ kernels (`F.conv2d`). Each convolutional neuron only processes a small local region of the image, extracting basic spatial features such as edges and corners.
2. **Parameter Sharing:** The same $3 \times 3$ convolutional filter is slid across the entire image. If a filter is useful for detecting an edge in one corner, it is just as useful in the center. This drastically reduces the number of parameters.
3. **Spatial Hierarchy:** By stacking convolutional blocks (`F.conv2d` followed by `F.max_pool2d`), we reduce the spatial resolution while increasing the channel depth. The network learns low-level features initially (16 filters) and higher-level, more abstract features later (32 filters).

---

## 2. The PyTorch Progression: Why without `nn.Module`?

In most tutorials, the standard transition is to go from raw NumPy straight to PyTorch classes using object-oriented abstractions (`nn.Module`). To me, that leap hides too much "magic." I wanted to follow a strict and transparent learning progression:

$$\text{Raw NumPy (Manual)} \longrightarrow \mathbf{\text{PyTorch Functional + Autograd (This Project)}} \longrightarrow \text{PyTorch OOP (nn.Module)}$$

### What I learned by implementing this functional CNN:

* **Explicit Computation Graph Management:** By not using `nn.Linear` or `nn.Conv2d`, I had to manually initialize every weight matrix and bias vector (`conv_weights`, `conv_biases`, `FC_weights`, `FC_biases`) using Kaiming He initialization scaled by the input channels and kernel sizes, and manually trigger gradient tracking via `.requires_grad_(True)`.
* **Demystifying BatchNorm:** Batch Normalization (`F.batch_norm`) requires maintaining statistics over the entire training set (running means and variances). Implementing this functionally forced me to explicitly initialize the `runningMeans` and `runningVars` tensors and pass them as arguments, understanding exactly how they transition between the training phase (`training=True`) and evaluation phase (`training=False`).
* **Manual Optimization (Without `torch.optim`):** To update the weights, instead of utilizing an abstract optimizer (`optimizer.step()`), I wrote a manual gradient descent loop over the flat list of all our registered parameters:
  ```python
  with torch.no_grad():
      for p in params:
          p -= Lr * p.grad
          p.grad = None
  ```
  This forced me to interact directly with the `torch.no_grad()` context to prevent PyTorch from calculating gradients for the weight update step itself, and to manually reset gradients to `None` for the next epoch.

---

## 3. Code Architecture (`CNN.py`)

The network performs 10-class classification on CIFAR-10 with the following procedural structure:

1. **Functional Convolutional Blocks (x2):**
   * $3 \times 3$ 2D Convolution (`F.conv2d`) with padding 1 to preserve spatial dimensions.
   * Batch Normalization (`F.batch_norm`) for numerical stability.
   * ReLU Activation (`F.relu`).
   * $2 \times 2$ Max Pooling spatial reduction (`F.max_pool2d`), halving the image resolution.
   * Dropout regularization (`F.dropout2d`, `p=0.1`).
2. **Flattening:**
   * Dynamic reshaping of the feature map into a flat vector using `reshape`.
3. **Fully Connected Layer (FC):**
   * Functional matrix multiplication (`out @ FC_weights[i] + FC_biases[i]`).
   * FC-level BatchNorm.
   * Classic Dropout (`p=0.5`).
4. **Output Layer:**
   * Linear projection to 10 logits.

---

## 4. Experiment Results (30 Epochs)

To validate the convergence of this purely functional architecture, a single experiment of **30 epochs** was executed using the default network configuration on CPU:
* **Convolutional Filters:** $[16, 32]$
* **Fully Connected Layer:** $128$ neurons
* **Batch Size:** $64$
* **Initial Learning Rate:** $0.01$ (with linear decay)
* **Convolutional / FC Dropout:** $0.1$ / $0.5$

### Training Logs:

```text
Epoch 1/30 | Loss: 1.6066 | Train Acc: 46.54% | Test Acc: 46.98% | Time: 8.5s
Epoch 5/30 | Loss: 1.9758 | Train Acc: 56.38% | Test Acc: 55.86% | Time: 8.7s
Epoch 10/30 | Loss: 0.9765 | Train Acc: 58.22% | Test Acc: 56.68% | Time: 8.9s
Epoch 15/30 | Loss: 1.1470 | Train Acc: 65.36% | Test Acc: 61.60% | Time: 8.4s
Epoch 20/30 | Loss: 2.3232 | Train Acc: 64.60% | Test Acc: 63.29% | Time: 8.2s
Epoch 25/30 | Loss: 1.0750 | Train Acc: 66.60% | Test Acc: 64.04% | Time: 8.5s
Epoch 30/30 | Loss: 1.3996 | Train Acc: 65.98% | Test Acc: 63.99% | Time: 8.1s
```

### Architectural Analysis and Insights:
* **Stability and Convergence:** Even without complex momentum-based optimizers (like Adam), manual gradient descent (`SGD` simple) with linear learning rate decay successfully guided the model to a stable **63.99% test accuracy** from a completely random initialization.
* **Effective Regularization:** The gap between training accuracy (**65.98%**) and test accuracy (**63.99%**) at the end of the 30 epochs is remarkably small ($< 2\%$). This proves that the combination of convolutional `F.dropout2d` ($p=0.1$) and dense `F.dropout` ($p=0.5$) is highly effective in mitigating overfitting on a complex dataset like CIFAR-10, enabling a very simple model to generalize robustly. It is worth noting that while a larger CNN should generally achieve higher performance on CIFAR-10, considering this primitive network only uses two blocks of 16 and 32 filters respectively, a small FC layer, and is primitive not only in its architecture but also in its training dynamics, all while trained for only 30 epochs, this result is undoubtedly acceptable.

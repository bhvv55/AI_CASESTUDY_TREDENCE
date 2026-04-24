# Self-Pruning Neural Network (CIFAR-10)

## Overview

This project implements a **self-pruning neural network** where each weight is controlled by a learnable gate. During training, the model automatically learns which connections are important and removes unnecessary ones, resulting in a sparse and efficient network.

---

## Core Idea

Each weight ( w ) is associated with a gate ( g \in [0,1] ):

* ( g \approx 1 ) → weight is active
* ( g \approx 0 ) → weight is pruned

Effective weight:
[
w' = w \times g
]

To enforce pruning, a sparsity penalty encourages gates to become zero.

---

## Loss Function

[
\text{Total Loss} = \text{Classification Loss} + \lambda \times \text{Sparsity Loss}
]

* **Classification Loss**: CrossEntropyLoss
* **Sparsity Loss**: Mean of gate values
* ( \lambda ): Controls trade-off between accuracy and sparsity

---

## Model Architecture

* Input: CIFAR-10 images (32×32×3)
* Layers:

  * 3072 → 512
  * 512 → 256
  * 256 → 10
* Custom Layer: `PrunableLinear` with learnable gates

---

## Key Technique: Straight-Through Estimator (STE)

* Forward pass uses **binary gates (0/1)**
* Backward pass uses **sigmoid gradients**
* Enables hard pruning with stable training

---

## Experiment Results

| Lambda | Accuracy (%) | Sparsity (%)   |
| ------ | ------------ | -------------- |
| 0.01   | 50.38        | 73.31          |
| 0.1    | 50.79        | 87.66          |
| 0.5    | (running)    | (expected >90) |

---

## Observations

* The model successfully learns to prune itself during training
* Increasing ( \lambda ) significantly increases sparsity
* Even with high sparsity (>85%), the model retains ~50% accuracy
* Demonstrates a clear trade-off between efficiency and performance

---

## Output

The notebook produces:

* Training loss per epoch
* Final test accuracy
* Sparsity percentage
* Gate value distribution plot

---

## How to Run

### Install dependencies

```bash
pip install torch torchvision matplotlib notebook
```

### Launch notebook

```bash
jupyter notebook
```

Open:

```
self_pruning_network.ipynb
```

Run all cells.

---

## Project Structure

```
self-pruning-network/
│
├── self_pruning_network.ipynb
├── README.md
├── requirements.txt
```

---

## Tech Stack

* Python
* PyTorch
* Jupyter Notebook
* Matplotlib

---

## Key Learnings

* Dynamic neural network pruning
* Sparsity regularization
* Custom neural layer design
* Accuracy vs efficiency trade-off

---

## Conclusion

This project demonstrates that neural networks can **adaptively prune themselves during training**, significantly reducing parameters while maintaining reasonable performance.

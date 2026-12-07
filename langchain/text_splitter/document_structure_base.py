text = """
# Deep Learning Curriculum Overview

Deep learning is a subset of machine learning based on artificial neural networks. It powers modern computer vision, natural language processing, and generative AI applications.

---

## Module 1: Artificial Neural Networks

An Artificial Neural Network (ANN) consists of interconnected layers of nodes called neurons. Each connection carries a weight that adjusts during training.

### Key Components
* Input Layer: Receives raw numerical features from the dataset.
* Hidden Layers: Applies weighted sums and non-linear activation functions like ReLU.
* Output Layer: Produces final predictions such as class probabilities or continuous values.

---

## Module 2: Training & Optimization

Training a neural network requires measuring prediction error and updating weights iteratively to minimize loss.

```python
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)
```

### Common Optimizers
1. Stochastic Gradient Descent (SGD): Updates weights using small mini-batches of data.
2. Adam: Combines momentum and adaptive learning rates for faster convergence.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

splitter = RecursiveCharacterTextSplitter.from_language(
    language= Language.MARKDOWN,
    chunk_size = 250,
    chunk_overlap = 0
)

chunk = splitter.create_documents([text])

print(chunk[0].page_content)
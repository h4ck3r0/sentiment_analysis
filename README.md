# Sentiment Analysis on IMDB Dataset using DistilBERT

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.7.0-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers/index)
[![Datasets](https://img.shields.io/badge/Datasets-2.13.1-1DA1F2?style=for-the-badge&logo=github&logoColor=white)](https://huggingface.co/docs/datasets/)
[![License](https://img.shields.io/badge/License-MIT-000000?style=for-the-badge)](https://opensource.org/licenses/MIT)

---

## 📋 Project Overview

This project implements **sentiment analysis** on the **IMDB movie reviews dataset** using **DistilBERT**. It demonstrates:

- Loading and preprocessing a large text dataset.
- Tokenization and input preparation for transformer models.
- Training a classification model using PyTorch.
- Evaluating performance metrics such as accuracy and F1-score.

**Dataset**: IMDB (~50,000 reviews labeled as `positive` or `negative`)  
**Model**: `distilbert-base-uncased` (faster and smaller variant of BERT)

---

## ⚙️ Installation

Ensure Python 3.8+ is installed and then run:

```bash
pip install ipywidgets
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets evaluate
```

---

## 🛠 Usage

### 1️⃣ Load or Preprocess Dataset

```python
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dataset_path = "imdb_dataset.pt"

if os.path.exists(dataset_path):
    data = torch.load(dataset_path)
else:
    raw_data = load_dataset("imdb")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    def prep(batch):
        return tokenizer(batch["text"], padding=True, truncation=True, max_length=128)
    
    train_data = raw_data["train"].map(prep, batched=True)
    test_data = raw_data["test"].map(prep, batched=True)
    
    train_data.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    test_data.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    
    data = {"train": train_data, "test": test_data}
    torch.save(data, dataset_path)

train_loader = DataLoader(data["train"], batch_size=16, shuffle=True)
test_loader = DataLoader(data["test"], batch_size=16)
```

### 2️⃣ Model Training

- Optimizer: `AdamW`  
- Learning Rate: `5e-5`  
- Loss: `CrossEntropyLoss`  
- GPU acceleration supported if available.

---

## 📊 Results

| Epochs | Accuracy (%) | Notes |
|--------|-------------|-------|
| 3      | 96.26       | DistilBERT, IMDB dataset |

**Highlights:**  
- Achieved **96.26% accuracy** on test set after 3 epochs.  
- Demonstrates strong performance with a smaller, faster transformer model.

---

## 📌 Key Features

- ✅ **Fast experimentation** with a smaller transformer (DistilBERT)  
- ✅ **Efficient preprocessing** and caching of tokenized datasets  
- ✅ **GPU support** for accelerated training  
- ✅ **Reusable PyTorch DataLoader** for easy experimentation  
- ✅ Option to switch to **BERT-base** for higher accuracy  

---

## 🔗 References

- [IMDB Dataset](https://huggingface.co/datasets/imdb)  
- [DistilBERT Model](https://huggingface.co/distilbert-base-uncased)  
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)  

---

## 📝 License

This project is licensed under the **MIT License**.

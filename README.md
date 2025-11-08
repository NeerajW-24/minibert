# NLP Selection Camp - Inter IIT Tech

A comprehensive BERT implementation project with **two approaches**:
1. **MiniBERT from Scratch**: Custom Transformer encoder with MLM + NSP (bootcamp requirement)
2. **Fine-tuning HuggingFace BERT**: Production-ready pipeline for MLM and Text Classification

## 📋 Project Structure

```
inter iit tech/
├── data/                      # Dataset storage
├── models/                    # Saved models and checkpoints
├── notebooks/                 # Jupyter notebooks for experiments
├── src/
│   ├── mini_bert/            # ⭐ From-scratch BERT implementation
│   │   ├── model.py          #    MiniBERT architecture
│   │   ├── dataset.py        #    MLM + NSP data pipeline
│   │   ├── train_scratch.py  #    Training script
│   │   ├── demo_infer.py     #    Inference demo
│   │   └── evaluate_mini.py  #    Evaluation metrics
│   ├── data_loader.py        # HuggingFace data loading
│   ├── train.py              # HuggingFace fine-tuning
│   ├── evaluate.py           # HuggingFace evaluation
│   └── utils.py              # Utility functions
├── requirements.txt           # Python dependencies
├── README.md                 # This file (comprehensive guide)
└── QUICKSTART.md             # 5-minute quick start
```

## 🚀 Quick Start

### Path 1: MiniBERT from Scratch (Bootcamp Requirement) ⭐

**For the Inter IIT Tech bootcamp submission**, use this approach:

```powershell
# 1. Setup environment
cd "D:\inter iit tech"
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: Better sentence splitting
python -c "import nltk; nltk.download('punkt')"

# 2. Train MiniBERT (from scratch on WikiText-2)
cd src\mini_bert
python train_scratch.py

# 3. Evaluate and show results
python evaluate_mini.py

# 4. Demo inference (masked predictions + NSP)
python demo_infer.py
```

**What you get:**
- Custom Transformer encoder (4 layers, 256 hidden, 4 heads)
- Trained jointly on MLM (15% masking) + NSP
- Model saved to: `models/mini_bert/mini_bert.pt`
- Evaluation metrics: MLM loss, NSP accuracy, sample predictions

---

### Path 2: HuggingFace Fine-tuning (Production Ready)

For production use or comparison with pretrained models:

```powershell
# Train on WikiText-2
cd src
python train.py

# Evaluate
python evaluate.py
```

---

### 1. Environment Setup

```powershell
# Create a virtual environment (recommended)
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Training a Model

#### Option A: MiniBERT from Scratch (Bootcamp)

See **Path 1** above for complete instructions.

#### Option B: HuggingFace Fine-tuning

```powershell
# Train BERT on WikiText-2 dataset
cd src
python train.py
```

This will:
- Download and tokenize the WikiText-2 dataset
- Fine-tune BERT-base-uncased for MLM
- Save the model to `./models/bert_mlm_wikitext/`

#### Option B: Custom Training Script

```python
from src.train import BERTFineTuner

# Initialize fine-tuner
fine_tuner = BERTFineTuner(
    model_name='bert-base-uncased',
    task='mlm',  # or 'classification'
    output_dir='./models/my_model'
)

# Prepare data
tokenized_dataset = fine_tuner.prepare_mlm_data(
    dataset_name='wikitext',
    config='wikitext-2-raw-v1',
    max_length=128
)

# Train
trainer = fine_tuner.train(
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['validation'],
    epochs=3,
    batch_size=8,
    learning_rate=2e-5
)
```

### 3. Evaluating a Model

```powershell
# Evaluate the fine-tuned model
cd src
python evaluate.py
```

Or programmatically:

```python
from src.evaluate import BERTEvaluator

# Initialize evaluator
evaluator = BERTEvaluator(
    model_path='./models/bert_mlm_wikitext/final_model',
    task='mlm'
)

# Prepare test data
test_dataset = evaluator.prepare_test_data(
    dataset_name='wikitext',
    config='wikitext-2-raw-v1'
)

# Evaluate
results = evaluator.evaluate(test_dataset, batch_size=8)
print(f"Perplexity: {results['perplexity']:.4f}")
```

### 4. Text Classification

```python
from src.train import BERTFineTuner

# Initialize for classification
fine_tuner = BERTFineTuner(
    model_name='bert-base-uncased',
    task='classification',
    num_labels=2,  # Binary classification
    output_dir='./models/bert_classifier'
)

# Prepare data (example with sentiment dataset)
tokenized_dataset = fine_tuner.prepare_classification_data(
    dataset_name='imdb',  # or any HuggingFace dataset
    text_column='text',
    label_column='label',
    max_length=128
)

# Train
trainer = fine_tuner.train(
    train_dataset=tokenized_dataset['train'],
    eval_dataset=tokenized_dataset['test'],
    epochs=3,
    batch_size=8
)
```

## 🎯 Two Approaches

### Approach 1: MiniBERT from Scratch ⭐ (Bootcamp Requirement)

**Architecture:**
- Encoder-only Transformer (4 layers, 256 hidden, 4 attention heads)
- Token + Position + Segment embeddings
- Special tokens: `[CLS]`, `[SEP]`, `[MASK]`
- Two training heads:
  - **MLM head**: Predict masked tokens (15% masking with 80/10/10 strategy)
  - **NSP head**: Binary classifier on `[CLS]` for next-sentence prediction

**Training:**
- Dataset: WikiText-2 (~2M tokens)
- Joint loss: MLM + NSP
- Optimizer: AdamW with weight decay
- Creates positive/negative sentence pairs automatically

**Files:**
- `src/mini_bert/model.py` - MiniBERT architecture
- `src/mini_bert/dataset.py` - Data pipeline with masking
- `src/mini_bert/train_scratch.py` - Training script
- `src/mini_bert/evaluate_mini.py` - Metrics computation
- `src/mini_bert/demo_infer.py` - Inference examples

**Expected Results (MiniBERT):**

| Metric | Value (after 1-3 epochs) |
|--------|--------------------------|
| MLM Loss | ~3-5 |
| NSP Accuracy | ~60-75% |
| Training Time (CPU) | ~30-60 min/epoch |
| Training Time (GPU) | ~5-10 min/epoch |

---

### Approach 2: HuggingFace Fine-tuning (Production)

**Tasks Supported:**
1. **Masked Language Modeling (MLM)**
   - Pre-training/Fine-tuning on domain text
   - Metric: Perplexity
   - Datasets: WikiText-2, custom text

2. **Text Classification**
   - Sentiment, topic classification, etc.
   - Metrics: Accuracy, Precision, Recall, F1
   - Datasets: IMDB, SST-2, AG News

**Expected Results (WikiText-2 MLM):**

| Metric | Value |
|--------|-------|
| Perplexity (BERT-base) | ~15-25 |
| Training Time (3 epochs, GPU) | ~2-3 hours |

**Expected Results (IMDB Classification):**

| Metric | Value |
|--------|-------|
| Accuracy | ~92-94% |
| F1-Score | ~0.92-0.94 |

## 💡 Tips for Better Performance

1. **Use GPU**: Training on GPU is 10-50x faster
   ```python
   # Check if GPU is available
   import torch
   print(f"CUDA available: {torch.cuda.is_available()}")
   ```

2. **Adjust Batch Size**: Increase batch size if you have more GPU memory
   ```python
   batch_size=16  # or 32 for larger GPUs
   ```

3. **Learning Rate**: Start with 2e-5 and adjust if needed
   - Too high: Model won't converge
   - Too low: Training will be very slow

4. **Early Stopping**: Monitor eval_loss and stop when it plateaus

5. **Data Quality**: Clean your data before training
   - Remove empty texts
   - Handle special characters
   - Normalize text if needed

## 🐛 Troubleshooting

### Out of Memory (OOM) Error
```python
# Reduce batch size
batch_size=4  # or even 2

# Reduce max sequence length
max_length=64  # instead of 128
```

### Slow Training
```python
# Enable gradient accumulation
training_args = TrainingArguments(
    gradient_accumulation_steps=4,
    ...
)
```

### Poor Performance
- Train for more epochs
- Use a larger model (bert-large-uncased)
- Collect more training data
- Adjust learning rate

## 🏆 Bootcamp Submission Guide

### For Inter IIT Tech NLP Selection Camp

**Requirement:** Implement BERT from scratch with MLM + NSP on WikiText-2.

**What to submit:**
1. **Code** (this repository)
2. **README** (this file - explains both approaches)
3. **Trained model checkpoint** (optional, `mini_bert.pt` is small ~50MB)

**Steps to complete:**

#### 1. Train MiniBERT
```powershell
cd src\mini_bert
python train_scratch.py
```

Default config (adjust for your hardware):
- 1 epoch: ~30-60 min on CPU, ~5-10 min on GPU
- 3 epochs: Better results, recommended if time permits
- Edit `train_scratch.py` to change `epochs`, `batch_size`, `train_samples`

#### 2. Evaluate and Generate Results
```powershell
# Compute metrics
python evaluate_mini.py

# Show inference examples
python demo_infer.py
```

#### 3. Package for Submission
```powershell
# From project root
cd "D:\inter iit tech"

# Exclude cache/venv to reduce size
# Zip: src/, requirements.txt, README.md, models/mini_bert/
```

**What evaluators will see:**
- ✅ Custom Transformer implementation (no `transformers.BertModel`)
- ✅ MLM head with 15% masking (80/10/10 strategy)
- ✅ NSP head with positive/negative sentence pairs
- ✅ Joint training on WikiText-2
- ✅ Evaluation metrics: MLM loss, NSP accuracy
- ✅ Demo showing masked token predictions and NSP results

**Submission form:** https://forms.gle/TBykDdAqxco3LGfD6  
**Deadline:** 8th November EOD (already today!)

---

## � Configuration Options

### MiniBERT Training (from scratch)

Edit `src/mini_bert/train_scratch.py`:
```python
train(
    epochs=3,              # More epochs = better (but slower)
    batch_size=16,         # Reduce to 4-8 if OOM
    max_length=128,        # Sequence length
    lr=5e-4,               # Learning rate
    train_samples=5000,    # Limit for speed (None = use all)
    val_samples=1000,
)
```

### HuggingFace Fine-tuning

```python
trainer = fine_tuner.train(
    train_dataset=train_data,
    eval_dataset=eval_data,
    epochs=3,              # Number of training epochs
    batch_size=8,          # Batch size per device
    learning_rate=2e-5,    # Learning rate
    save_steps=500,        # Save checkpoint every N steps
    eval_steps=500,        # Evaluate every N steps
    mlm_probability=0.15   # (MLM only) Masking probability
)
```

---

## �📚 Additional Resources

### Understanding BERT and Transformers
- [BERT Paper](https://arxiv.org/abs/1810.04805) ⭐ Must read
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Illustrated BERT](https://jalammar.github.io/illustrated-bert/)

### HuggingFace Resources
- [Transformers Documentation](https://huggingface.co/docs/transformers/)
- [Datasets Documentation](https://huggingface.co/docs/datasets/)
- [Model Hub](https://huggingface.co/models)

---

## 📝 Implementation Details

### MiniBERT Architecture

```
Input: [CLS] Sentence A [SEP] Sentence B [SEP]
  ↓
Embeddings (Token + Position + Segment)
  ↓
4x Transformer Layers
  ├─ Multi-head Self-Attention (4 heads)
  ├─ Layer Norm + Residual
  ├─ Feed-forward (256→512→256)
  └─ Layer Norm + Residual
  ↓
Outputs:
  ├─ MLM Head: [vocab_size] logits per position
  └─ NSP Head: [2] logits from [CLS] token

Loss = MLM Loss + NSP Loss
```

**Key implementation notes:**
- Weight tying: MLM output layer shares weights with token embeddings
- Masking strategy: 15% tokens → 80% `[MASK]`, 10% random, 10% unchanged
- NSP pairs: 50% consecutive sentences (label=1), 50% random (label=0)
- Attention mask: Prevents attending to padding tokens

---

## 🐛 Troubleshooting

trainer = fine_tuner.train(
    train_dataset=train_data,
    eval_dataset=eval_data,
    epochs=3,
    batch_size=8
)
```

### Step 4: Evaluate and Iterate
```python
from src.evaluate import BERTEvaluator

evaluator = BERTEvaluator(
    model_path='./models/my_submission/final_model',
    task='mlm'
)

results = evaluator.evaluate(test_dataset)
print(results)
```

### Step 5: Save and Submit
- Your model is saved in `./models/my_submission/final_model/`
- Include evaluation results
- Document any modifications you made

## 📝 Next Steps

1. **Experiment with Different Models**
   - `bert-base-cased`
   - `bert-large-uncased`
   - `roberta-base`
   - `distilbert-base-uncased` (faster)

2. **Try Different Datasets**
   - WikiText-103 (larger)
   - Your own domain-specific data
   - Multi-lingual datasets

3. **Advanced Techniques**
   - Mixed precision training (FP16)
   - Distributed training
   - Hyperparameter tuning
   - Model ensembling

## 🤝 Contributing

Feel free to improve this codebase:
1. Add new tasks (NER, QA, etc.)
2. Implement additional models
3. Add visualization tools
4. Improve documentation

## 📄 License

This project is for educational purposes as part of the Inter IIT Tech NLP Selection Camp.

---

**Good luck with your NLP project! 🚀**

For questions or issues, check the logs in `./models/<your_model>/logs/` or review the error messages carefully.

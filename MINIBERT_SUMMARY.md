# MiniBERT Implementation Summary

## Overview
This project implements BERT from scratch for the Inter IIT Tech NLP Selection Camp bootcamp, meeting all requirements from the problem statement.

## ✅ Requirements Met

### 1. Model Implementation (from scratch)
**File:** `src/mini_bert/model.py`

- ✅ Multi-layer Transformer encoder (4 layers, configurable)
- ✅ Multi-head self-attention (4 heads)
- ✅ Position-wise feed-forward networks
- ✅ Input embeddings: Token + Position + Segment
- ✅ Special tokens: `[CLS]`, `[SEP]`, `[MASK]`
- ✅ MLM head with weight tying to token embeddings
- ✅ NSP head (binary classifier on `[CLS]`)
- ✅ No pretrained BERT used (all from `nn.Linear`, `nn.LayerNorm`, etc.)

**Architecture Details:**
```
Input: [CLS] Sentence A [SEP] Sentence B [SEP]
  ↓
Embeddings (sum of token, position, segment embeddings)
  ↓
4× Transformer Encoder Layers:
  - Multi-head self-attention (4 heads, 64 dim each)
  - Add & Norm (residual + layer normalization)
  - Feed-forward (256 → 512 → 256, GELU activation)
  - Add & Norm
  ↓
Output Heads:
  - MLM: Dense → GELU → LayerNorm → Linear(vocab_size)
  - NSP: Linear(hidden_size, 2) on [CLS] token
```

### 2. Training Procedure
**File:** `src/mini_bert/train_scratch.py`

#### Masked Language Modeling (MLM):
- ✅ 15% of tokens masked per sequence
- ✅ 80/10/10 masking strategy:
  - 80%: Replace with `[MASK]`
  - 10%: Replace with random token
  - 10%: Keep original (unchanged)
- ✅ Cross-entropy loss on masked tokens only (ignore_index=-100)

#### Next Sentence Prediction (NSP):
- ✅ Sentence pair creation:
  - 50% positive pairs (consecutive sentences from corpus)
  - 50% negative pairs (random non-consecutive sentences)
- ✅ Binary classification on `[CLS]` token
- ✅ Cross-entropy loss

#### Joint Training:
- ✅ Combined loss: `Loss = MLM_loss + NSP_loss`
- ✅ AdamW optimizer with weight decay
- ✅ Gradient clipping (max_norm=1.0)

### 3. Dataset
**File:** `src/mini_bert/dataset.py`

- ✅ WikiText-2 from HuggingFace (`wikitext-2-raw-v1`)
- ✅ Training split: ~2M tokens
- ✅ Validation split for evaluation
- ✅ Sentence segmentation using nltk (with fallback)
- ✅ Automatic tokenization using WordPiece (bert-base-uncased vocab)
- ✅ Proper attention masking for padding tokens

### 4. Demonstrated Results
**File:** `src/mini_bert/evaluate_mini.py` and `demo_infer.py`

#### Evaluation Metrics:
- ✅ MLM perplexity (exp of average loss per masked token)
- ✅ NSP accuracy (binary classification accuracy)
- ✅ Sample-by-sample loss tracking

#### Inference Demonstrations:
- ✅ Masked token predictions with top-K candidates and probabilities
- ✅ NSP probability for sentence pairs
- ✅ Multiple example sentences showing learned representations

## 📁 Project Structure

```
src/mini_bert/
├── __init__.py           # Package init
├── model.py              # MiniBERT architecture (Transformer encoder)
├── dataset.py            # MLM + NSP dataset preparation
├── train_scratch.py      # Training script with joint loss
├── evaluate_mini.py      # Comprehensive evaluation metrics
└── demo_infer.py         # Inference examples
```

## 🚀 How to Run

### Training
```powershell
cd src/mini_bert
python train_scratch.py
```

**Configuration** (edit in `train_scratch.py`):
- `epochs=1` (increase to 3 for better results)
- `batch_size=16` (reduce to 4-8 if out of memory)
- `max_length=128` (sequence length)
- `lr=5e-4` (learning rate)
- `train_samples=5000` (use `None` for full dataset)

**Training time:**
- CPU: ~30-60 min/epoch
- GPU: ~5-10 min/epoch

### Evaluation
```powershell
python evaluate_mini.py
```

**Output:**
- MLM loss and perplexity
- NSP accuracy
- Sample masked token predictions
- Sample NSP predictions with confidence

### Quick Demo
```powershell
python demo_infer.py
```

## 📊 Expected Results

After 1-3 epochs on WikiText-2:

| Metric | Expected Range | Interpretation |
|--------|----------------|----------------|
| MLM Loss | 3-5 | Lower is better |
| MLM Perplexity | 20-150 | Lower is better (exp of loss) |
| NSP Accuracy | 60-75% | Above 50% shows learning |
| NSP Loss | 0.5-0.8 | Lower is better |

**Note:** These results are from a small model (4 layers, 256 hidden) trained on limited data. Full BERT-base (12 layers, 768 hidden) on full Wikipedia achieves much lower perplexity.

## 🔑 Key Implementation Notes

### Attention Mechanism
```python
# Scaled dot-product attention
scores = Q @ K.T / sqrt(d_k)
# Apply mask (padding tokens get -10000)
scores = scores + attention_mask
probs = softmax(scores)
output = probs @ V
```

### Masking Strategy
```python
# Select 15% of tokens
mask_prob = 0.15
masked_positions = bernoulli(mask_prob)

# Apply 80/10/10 rule
for pos in masked_positions:
    r = random()
    if r < 0.8:
        input_ids[pos] = [MASK]
    elif r < 0.9:
        input_ids[pos] = random_token()
    # else: keep original (10%)
```

### NSP Pair Creation
```python
sentences = split_into_sentences(corpus)
for i in range(len(sentences) - 1):
    # Positive pair
    pairs.append((sentences[i], sentences[i+1], label=1))
    
    # Negative pair
    random_sentence = random.choice(sentences)
    pairs.append((sentences[i], random_sentence, label=0))
```

## 🎓 Learning Outcomes

This implementation demonstrates understanding of:

1. **Transformer Architecture**: Self-attention, multi-head attention, position encodings
2. **BERT Training Objectives**: MLM for bidirectional context, NSP for sentence relationships
3. **PyTorch Deep Learning**: Custom models, dataloaders, training loops, optimization
4. **NLP Preprocessing**: Tokenization, special tokens, attention masks
5. **Evaluation Metrics**: Perplexity, accuracy, probability distributions

## 📚 References

- Devlin et al. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. [https://arxiv.org/abs/1810.04805](https://arxiv.org/abs/1810.04805)
- Vaswani et al. (2017). Attention Is All You Need. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)

## 🤝 Submission Notes

**For bootcamp submission:**
- ✅ All code is original implementation (no `transformers.BertModel`)
- ✅ Uses only PyTorch primitives (`nn.Linear`, `nn.LayerNorm`, etc.)
- ✅ Tokenization uses existing WordPiece (explicitly allowed in requirements)
- ✅ Trained on WikiText-2 as specified
- ✅ Demonstrates both MLM and NSP
- ✅ Shows learned representations via inference examples
- ✅ Complete documentation and README

**Model checkpoint:** `models/mini_bert/mini_bert.pt` (~50MB)

---

**Contact:** As per bootcamp requirements  
**Deadline:** 8th November EOD  
**Submission form:** https://forms.gle/TBykDdAqxco3LGfD6

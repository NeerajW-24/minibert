# Quick Start Guide for BERT Fine-tuning

## For Beginners - Simple 5-Step Process

### Step 1: Install Dependencies (5 minutes)
```powershell
# Open PowerShell in this directory
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Run Training (30 minutes - 2 hours)
```powershell
cd src
python train.py
```

This will automatically:
- Download WikiText-2 dataset
- Fine-tune BERT model
- Save trained model to `models/` folder

### Step 3: Evaluate Model (5 minutes)
```powershell
python evaluate.py
```

This will show you the perplexity score.

### Step 4: Check Results
Look in the `models/bert_mlm_wikitext/final_model/` folder for your trained model.

### Step 5: Submit
Your model and results are ready!

---

## Common Commands

### Check if GPU is available
```powershell
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Monitor training
```powershell
# In another terminal
tensorboard --logdir=models/bert_mlm_wikitext/logs
```

### Quick test
```python
from transformers import pipeline

# Load your model
mlm = pipeline('fill-mask', model='./models/bert_mlm_wikitext/final_model')
result = mlm("The quick brown [MASK] jumps over the lazy dog.")
print(result)
```

---

## If You Get Errors

### "Out of Memory"
Edit `src/train.py` line 182:
```python
batch_size=4,  # Change from 8 to 4 or even 2
```

### "Dataset not found"
Make sure you have internet connection for first run.

### "CUDA error"
You don't have a GPU. Training will use CPU (slower but works).

---

## Need Different Task?

### For Text Classification (e.g., sentiment analysis)
Edit `src/train.py` line 255:
```python
fine_tuner = BERTFineTuner(
    model_name='bert-base-uncased',
    task='classification',  # Changed from 'mlm'
    num_labels=2,  # Binary classification
    output_dir='./models/bert_classifier'
)
```

Then change dataset loading around line 262.

---

## Expected Output

### During Training:
```
Step   | Loss
-------|-------
100    | 3.45
200    | 2.98
500    | 2.34
1000   | 1.89
```

### After Evaluation:
```
Perplexity: 18.52
Average Loss: 2.92
```

Lower perplexity = better model!

---

**That's it! You're ready to go.** 🎉

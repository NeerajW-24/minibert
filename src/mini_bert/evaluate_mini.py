"""Comprehensive evaluation for MiniBERT: MLM perplexity and NSP accuracy."""
import math
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from .model import MiniBertModel, MiniBertConfig
from .dataset import MlmNspDataset, load_wikitext_texts


def evaluate_mini_bert(
    model_path='../models/mini_bert/mini_bert.pt',
    batch_size=16,
    max_length=128,
    val_samples=1000,
):
    """
    Evaluate MiniBERT on validation set.
    
    Returns:
        dict with mlm_loss, mlm_perplexity, nsp_accuracy, nsp_loss
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    cfg_dict = checkpoint['config']
    cfg = MiniBertConfig(**cfg_dict)
    model = MiniBertModel(cfg).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded: {cfg.num_hidden_layers} layers, {cfg.hidden_size} hidden")
    
    # Prepare validation data
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    print("\nLoading WikiText-2 validation split...")
    val_texts = load_wikitext_texts('validation')
    if val_samples:
        val_texts = val_texts[:val_samples]
    
    val_ds = MlmNspDataset(val_texts, tokenizer, max_length=max_length)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    print(f"Validation dataset: {len(val_ds)} examples\n")
    
    # Evaluate
    total_mlm_loss = 0.0
    total_nsp_loss = 0.0
    total_mlm_tokens = 0
    correct_nsp = 0
    total_nsp = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(
                input_ids=batch['input_ids'],
                token_type_ids=batch['token_type_ids'],
                attention_mask=batch['attention_mask'],
                mlm_labels=batch['mlm_labels'],
                nsp_labels=batch['nsp_labels'],
            )
            
            # MLM metrics
            if outputs['mlm_loss'] is not None:
                # Count masked tokens
                masked_tokens = (batch['mlm_labels'] != -100).sum().item()
                total_mlm_loss += outputs['mlm_loss'].item() * masked_tokens
                total_mlm_tokens += masked_tokens
            
            # NSP metrics
            if outputs['nsp_loss'] is not None:
                total_nsp_loss += outputs['nsp_loss'].item() * batch['nsp_labels'].size(0)
                preds = torch.argmax(outputs['nsp_logits'], dim=-1)
                correct_nsp += (preds == batch['nsp_labels']).sum().item()
                total_nsp += batch['nsp_labels'].size(0)
    
    # Compute final metrics
    avg_mlm_loss = total_mlm_loss / max(total_mlm_tokens, 1)
    mlm_perplexity = math.exp(avg_mlm_loss) if avg_mlm_loss < 20 else float('inf')
    avg_nsp_loss = total_nsp_loss / max(total_nsp, 1)
    nsp_accuracy = correct_nsp / max(total_nsp, 1)
    
    results = {
        'mlm_loss': avg_mlm_loss,
        'mlm_perplexity': mlm_perplexity,
        'mlm_tokens_evaluated': total_mlm_tokens,
        'nsp_loss': avg_nsp_loss,
        'nsp_accuracy': nsp_accuracy,
        'nsp_samples_evaluated': total_nsp,
    }
    
    return results


def print_results(results):
    """Pretty print evaluation results."""
    print("\n" + "="*60)
    print("MiniBERT Evaluation Results")
    print("="*60)
    print(f"\n📊 Masked Language Modeling (MLM):")
    print(f"  Loss:        {results['mlm_loss']:.4f}")
    print(f"  Perplexity:  {results['mlm_perplexity']:.4f}")
    print(f"  Tokens eval: {results['mlm_tokens_evaluated']:,}")
    
    print(f"\n🔗 Next Sentence Prediction (NSP):")
    print(f"  Loss:        {results['nsp_loss']:.4f}")
    print(f"  Accuracy:    {results['nsp_accuracy']:.2%}")
    print(f"  Samples:     {results['nsp_samples_evaluated']:,}")
    
    print("\n" + "="*60)
    
    # Interpretation
    print("\n💡 Interpretation:")
    if results['mlm_perplexity'] < 100:
        print("  ✅ MLM perplexity is good! Model learned language patterns.")
    else:
        print("  ⚠️  High perplexity - consider training longer or with more data.")
    
    if results['nsp_accuracy'] > 0.6:
        print("  ✅ NSP accuracy is above random (50%) - model understands sentence relationships.")
    elif results['nsp_accuracy'] > 0.55:
        print("  ⚠️  NSP slightly above random - may need more training.")
    else:
        print("  ❌ NSP at or below random - model hasn't learned NSP task yet.")
    print()


def sample_predictions(model_path='../models/mini_bert/mini_bert.pt', num_samples=5):
    """Show sample masked token predictions and NSP examples."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    cfg = MiniBertConfig(**checkpoint['config'])
    model = MiniBertModel(cfg).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    
    print("\n" + "="*60)
    print("Sample Predictions")
    print("="*60)
    
    # MLM examples
    print("\n🎭 Masked Language Modeling Examples:")
    mlm_examples = [
        ("The capital of France is Paris", None),
        ("Machine learning is a branch of artificial intelligence", None),
        ("The quick brown fox jumps over the lazy dog", None),
    ]
    
    for i, (text_a, text_b) in enumerate(mlm_examples[:num_samples], 1):
        enc = tokenizer(text_a, text_b, truncation=True, max_length=64, 
                       padding='max_length', return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        
        # Find a word token to mask
        special = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}
        candidates = [j for j, tid in enumerate(input_ids[0].tolist()) if tid not in special]
        if not candidates:
            continue
        
        pos = candidates[len(candidates)//2]
        original_token = tokenizer.decode([input_ids[0, pos].item()]).strip()
        input_ids[0, pos] = tokenizer.mask_token_id
        
        with torch.no_grad():
            out = model(input_ids=input_ids, 
                       token_type_ids=enc['token_type_ids'].to(device),
                       attention_mask=enc['attention_mask'].to(device))
            logits = out['mlm_logits'][0, pos]
            probs = torch.softmax(logits, dim=-1)
            topk = torch.topk(probs, k=3)
        
        masked_text = tokenizer.decode(input_ids[0]).replace('[PAD]', '').strip()
        print(f"\n{i}. Input: {masked_text}")
        print(f"   Original: {original_token}")
        print(f"   Predictions:")
        for rank, (idx, score) in enumerate(zip(topk.indices, topk.values), 1):
            pred_token = tokenizer.decode([idx]).strip()
            print(f"      {rank}. {pred_token:15s} ({score:.3f})")
    
    # NSP examples
    print("\n\n🔗 Next Sentence Prediction Examples:")
    nsp_examples = [
        ("The weather is nice today", "Let's go for a walk", "likely next"),
        ("Python is a programming language", "Many developers use it for data science", "likely next"),
        ("The cat is sleeping", "Quantum mechanics is fascinating", "unlikely next"),
        ("I love reading books", "The Eiffel Tower is in Paris", "unlikely next"),
    ]
    
    for i, (sent_a, sent_b, expected) in enumerate(nsp_examples[:num_samples], 1):
        enc = tokenizer(sent_a, sent_b, truncation=True, max_length=64,
                       padding='max_length', return_tensors='pt')
        
        with torch.no_grad():
            out = model(
                input_ids=enc['input_ids'].to(device),
                token_type_ids=enc['token_type_ids'].to(device),
                attention_mask=enc['attention_mask'].to(device)
            )
            probs = torch.softmax(out['nsp_logits'], dim=-1)
            pred = torch.argmax(probs, dim=-1).item()
        
        is_next_prob = float(probs[0, 1])
        prediction = "IS NEXT" if pred == 1 else "NOT NEXT"
        
        print(f"\n{i}. Sentence A: {sent_a}")
        print(f"   Sentence B: {sent_b}")
        print(f"   Expected: {expected}")
        print(f"   Prediction: {prediction} (confidence: {is_next_prob:.2%})")
    
    print("\n" + "="*60 + "\n")


def main():
    """Run full evaluation suite."""
    import sys
    from pathlib import Path
    
    # Resolve model path (fix: use src/models/mini_bert/mini_bert.pt)
    model_path = Path(__file__).resolve().parent.parent / 'models' / 'mini_bert' / 'mini_bert.pt'
    if not model_path.exists():
        print(f"❌ Model not found at {model_path}")
        print("Please train MiniBERT first:")
        print("  cd src")
        print("  python -m mini_bert.train_scratch")
        sys.exit(1)
    
    print("Starting MiniBERT Evaluation...\n")
    
    # Compute metrics
    results = evaluate_mini_bert(str(model_path), batch_size=16)
    print_results(results)
    
    # Show sample predictions
    sample_predictions(str(model_path), num_samples=3)
    
    print("✅ Evaluation complete!")


if __name__ == '__main__':
    main()

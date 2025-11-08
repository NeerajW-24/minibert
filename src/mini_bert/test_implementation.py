"""Quick test to verify MiniBERT implementation works end-to-end."""
import sys
from pathlib import Path
import torch

print("="*60)
print("MiniBERT Implementation Test")
print("="*60)

# Test 1: Import modules
print("\n1. Testing imports...")
try:
    from mini_bert.model import MiniBertModel, MiniBertConfig
    from mini_bert.dataset import MlmNspDataset, load_wikitext_texts
    print("   ✅ All modules imported successfully")
except Exception as e:
    print(f"   ❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Model creation
print("\n2. Testing model creation...")
try:
    cfg = MiniBertConfig(
        vocab_size=30522,
        hidden_size=128,  # smaller for quick test
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=256,
    )
    model = MiniBertModel(cfg)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"   ✅ Model created: {param_count:,} parameters")
except Exception as e:
    print(f"   ❌ Model creation failed: {e}")
    sys.exit(1)

# Test 3: Forward pass
print("\n3. Testing forward pass...")
try:
    batch_size = 2
    seq_len = 16
    input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.zeros_like(input_ids)
    attention_mask = torch.ones_like(input_ids)
    mlm_labels = torch.full_like(input_ids, -100)
    mlm_labels[:, :3] = torch.randint(0, cfg.vocab_size, (batch_size, 3))
    nsp_labels = torch.randint(0, 2, (batch_size,))
    
    outputs = model(input_ids, token_type_ids, attention_mask, mlm_labels, nsp_labels)
    
    assert outputs['mlm_logits'].shape == (batch_size, seq_len, cfg.vocab_size)
    assert outputs['nsp_logits'].shape == (batch_size, 2)
    assert outputs['loss'] is not None
    print(f"   ✅ Forward pass successful")
    print(f"      MLM logits: {outputs['mlm_logits'].shape}")
    print(f"      NSP logits: {outputs['nsp_logits'].shape}")
    print(f"      Loss: {outputs['loss'].item():.4f}")
except Exception as e:
    print(f"   ❌ Forward pass failed: {e}")
    sys.exit(1)

# Test 4: Dataset creation
print("\n4. Testing dataset creation...")
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    
    # Small test corpus
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is a branch of artificial intelligence.",
        "Python is a popular programming language.",
    ]
    
    dataset = MlmNspDataset(texts, tokenizer, max_length=32)
    sample = dataset[0]
    
    assert 'input_ids' in sample
    assert 'mlm_labels' in sample
    assert 'nsp_labels' in sample
    print(f"   ✅ Dataset created: {len(dataset)} pairs")
    print(f"      Sample keys: {list(sample.keys())}")
except Exception as e:
    print(f"   ❌ Dataset creation failed: {e}")
    sys.exit(1)

# Test 5: Training step simulation
print("\n5. Testing training step...")
try:
    from torch.optim import AdamW
    optimizer = AdamW(model.parameters(), lr=1e-4)
    
    # Simulate one training step - properly handle tensor dimensions
    batch = {}
    for k, v in sample.items():
        if v.dim() == 0:  # scalar
            batch[k] = v.unsqueeze(0)
        elif v.dim() == 1:  # 1D tensor
            batch[k] = v.unsqueeze(0)
        else:  # already has batch dimension
            batch[k] = v[:1]
    
    outputs = model(
        input_ids=batch['input_ids'],
        token_type_ids=batch['token_type_ids'],
        attention_mask=batch['attention_mask'],
        mlm_labels=batch['mlm_labels'],
        nsp_labels=batch['nsp_labels'],
    )
    loss = outputs['loss']
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    print(f"   ✅ Training step successful")
    print(f"      Loss: {loss.item():.4f}")
except Exception as e:
    print(f"   ❌ Training step failed: {e}")
    sys.exit(1)

# Test 6: Model save/load
print("\n6. Testing model save/load...")
try:
    test_path = Path(__file__).parent / 'test_model.pt'
    
    # Save
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': vars(cfg),
    }, test_path)
    
    # Load
    checkpoint = torch.load(test_path)
    cfg_loaded = MiniBertConfig(**checkpoint['config'])
    model_loaded = MiniBertModel(cfg_loaded)
    model_loaded.load_state_dict(checkpoint['model_state_dict'])
    
    # Cleanup
    test_path.unlink()
    
    print(f"   ✅ Model save/load successful")
except Exception as e:
    print(f"   ❌ Model save/load failed: {e}")
    sys.exit(1)

print("\n" + "="*60)
print("✅ All tests passed! MiniBERT implementation is working.")
print("="*60)
print("\nNext steps:")
print("1. Train: python train_scratch.py")
print("2. Evaluate: python evaluate_mini.py")
print("3. Demo: python demo_infer.py")
print()

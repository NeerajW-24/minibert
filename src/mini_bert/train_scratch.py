"""Train MiniBERT from scratch on WikiText-2 with MLM + NSP."""
import math
import os
from pathlib import Path
import time
import random
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer

from .model import MiniBertModel, MiniBertConfig
from .dataset import MlmNspDataset, load_wikitext_texts


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    epochs=1,
    batch_size=16,
    max_length=128,
    lr=5e-4,
    weight_decay=0.01,
    save_dir="../models/mini_bert",
    train_samples=5000,
    val_samples=1000,
):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

    print("Loading WikiText-2...")
    train_texts = load_wikitext_texts('train')
    val_texts = load_wikitext_texts('validation')

    # limit for speed
    if train_samples:
        train_texts = train_texts[:train_samples]
    if val_samples:
        val_texts = val_texts[:val_samples]

    train_ds = MlmNspDataset(train_texts, tokenizer, max_length=max_length)
    val_ds = MlmNspDataset(val_texts, tokenizer, max_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    config = MiniBertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=512,
        max_position_embeddings=max_length,
    )
    model = MiniBertModel(config).to(device)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def run_epoch(loader, train_mode=True):
        model.train(train_mode)
        total_mlm, total_nsp, total = 0.0, 0.0, 0
        correct_nsp, count_nsp = 0, 0
        for batch in tqdm(loader, desc='train' if train_mode else 'eval'):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(
                input_ids=batch['input_ids'],
                token_type_ids=batch['token_type_ids'],
                attention_mask=batch['attention_mask'],
                mlm_labels=batch['mlm_labels'],
                nsp_labels=batch['nsp_labels'],
            )
            loss = outputs['loss']
            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            # stats
            if outputs['mlm_loss'] is not None:
                total_mlm += outputs['mlm_loss'].item()
            if outputs['nsp_loss'] is not None:
                total_nsp += outputs['nsp_loss'].item()
                preds = torch.argmax(outputs['nsp_logits'], dim=-1)
                correct_nsp += (preds == batch['nsp_labels']).sum().item()
                count_nsp += batch['nsp_labels'].size(0)
            total += 1
        avg_mlm = total_mlm / max(total, 1)
        avg_nsp = total_nsp / max(total, 1)
        nsp_acc = correct_nsp / max(count_nsp, 1)
        return avg_mlm, avg_nsp, nsp_acc

    for epoch in range(1, epochs + 1):
        mlm_tr, nsp_tr, acc_tr = run_epoch(train_loader, True)
        mlm_va, nsp_va, acc_va = run_epoch(val_loader, False)
        print(f"Epoch {epoch} | MLM(train/val): {mlm_tr:.3f}/{mlm_va:.3f} | NSP(train/val acc): {acc_tr:.3f}/{acc_va:.3f}")

    # save
    save_path = Path(__file__).resolve().parent / '..' / 'models' / 'mini_bert'
    save_path = save_path.resolve()
    save_path.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': vars(config),
    }, str(save_path / 'mini_bert.pt'))
    print(f"Saved to {save_path / 'mini_bert.pt'}")


if __name__ == '__main__':
    train()

"""Demo inference for MiniBERT: masked token fill + NSP accuracy check."""
import torch
from transformers import AutoTokenizer
from .model import MiniBertModel, MiniBertConfig

MODEL_REL_PATH = '../models/mini_bert/mini_bert.pt'

def load_model(device=None):
    device = device or (torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load(MODEL_REL_PATH, map_location=device)
    cfg_dict = checkpoint['config']
    cfg = MiniBertConfig(**cfg_dict)
    model = MiniBertModel(cfg).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, device


def masked_prediction(model, tokenizer, text_a, text_b=None, max_length=64):
    enc = tokenizer(
        text_a,
        text_b,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors='pt'
    )
    input_ids = enc['input_ids']
    token_type_ids = enc['token_type_ids']
    attention_mask = enc['attention_mask']
    # create a single mask: pick a non-special token
    special = {tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id}
    candidate_positions = [i for i, tid in enumerate(input_ids[0].tolist()) if tid not in special]
    if not candidate_positions:
        return None
    pos = candidate_positions[len(candidate_positions)//2]
    original_id = input_ids[0, pos].item()
    input_ids[0, pos] = tokenizer.mask_token_id
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )
        logits = out['mlm_logits'][0, pos]
        probs = torch.softmax(logits, dim=-1)
        topk = torch.topk(probs, k=5)
    preds = [(tokenizer.decode([i]).strip(), float(p)) for i, p in zip(topk.indices, topk.values)]
    return {
        'masked_position': pos,
        'original_token': tokenizer.decode([original_id]).strip(),
        'predictions': preds,
    }


def nsp_forward(model, tokenizer, sent_a, sent_b, max_length=64):
    enc = tokenizer(
        sent_a,
        sent_b,
        truncation=True,
        max_length=max_length,
        padding='max_length',
        return_tensors='pt'
    )
    with torch.no_grad():
        out = model(
            input_ids=enc['input_ids'],
            token_type_ids=enc['token_type_ids'],
            attention_mask=enc['attention_mask'],
        )
        probs = torch.softmax(out['nsp_logits'], dim=-1)
        pred = torch.argmax(probs, dim=-1).item()
        return {'is_next_prob': float(probs[0,1]), 'prediction_label': pred}

if __name__ == '__main__':
    tok = AutoTokenizer.from_pretrained('bert-base-uncased')
    model, device = load_model()
    mp = masked_prediction(model, tok, "The capital of France is Paris", None)
    print(mp)
    nsp = nsp_forward(model, tok, "The sky is blue", "It often looks gray during storms")
    print(nsp)

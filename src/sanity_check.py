"""Minimal sanity checks for the NLP project.
Run to quickly validate environment, tokenizer, model forward pass, and evaluation logic.
"""
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM


def main():
    print("== Sanity Check ==")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model_name = 'bert-base-uncased'
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"Loading model: {model_name}")
    model = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
    model.eval()

    sentence = "The capital of France is [MASK]."
    encoded = tokenizer(sentence, return_tensors='pt')
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits

    mask_index = (encoded['input_ids'][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0].item()
    probs = torch.softmax(logits[0, mask_index], dim=-1)
    topk = torch.topk(probs, k=5)

    print("Input:", sentence)
    print("Top 5 predictions for [MASK]:")
    for rank, (idx, score) in enumerate(zip(topk.indices.tolist(), topk.values.tolist()), start=1):
        print(f"{rank}. {tokenizer.decode([idx]):15s} (score={score:.4f})")

    print("Sanity check completed successfully.")


if __name__ == "__main__":
    main()

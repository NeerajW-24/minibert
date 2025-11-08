"""Dataset preparation for MLM + NSP for MiniBERT."""
import random
from typing import List, Dict
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer

# Try to use nltk for better sentence splitting
try:
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading nltk punkt tokenizer (first time only)...")
        nltk.download('punkt', quiet=True)
    from nltk.tokenize import sent_tokenize
    USE_NLTK = True
except ImportError:
    USE_NLTK = False
    print("Warning: nltk not found, using basic sentence splitting. Install nltk for better results.")

MASK_TOKEN = "[MASK]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using nltk if available, else basic period split."""
    if USE_NLTK:
        return sent_tokenize(text)
    else:
        # Fallback: basic split
        return [s.strip() for s in text.split('.') if s.strip()]

class MlmNspDataset(Dataset):
    def __init__(
        self,
        texts: List[str],
        tokenizer: AutoTokenizer,
        max_length: int = 128,
        mlm_prob: float = 0.15,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mlm_prob = mlm_prob
        # Segment into sentences using nltk or fallback
        sentences = []
        for t in texts:
            sents = split_into_sentences(t)
            sentences.extend([s for s in sents if len(s.strip()) > 5])  # filter very short
        
        print(f"Extracted {len(sentences)} sentences from {len(texts)} texts")
        
        # Build positive and negative pairs
        self.pairs = []
        for i in range(len(sentences) - 1):
            a = sentences[i]
            b_pos = sentences[i + 1]
            # Negative: random sentence not following a
            b_neg = random.choice(sentences)
            while b_neg == b_pos and len(sentences) > 2:
                b_neg = random.choice(sentences)
            self.pairs.append((a, b_pos, 1))
            self.pairs.append((a, b_neg, 0))

    def __len__(self):
        return len(self.pairs)

    def mask_tokens(self, input_ids: torch.Tensor, special_ids: set):
        labels = input_ids.clone()
        # decide which tokens to mask
        probability_matrix = torch.full(labels.shape, self.mlm_prob)
        mask_positions = torch.bernoulli(probability_matrix).bool()
        # do not mask special tokens
        for sid in special_ids:
            mask_positions &= input_ids != sid
        # apply 80/10/10 rule
        rand = torch.rand(labels.shape)
        # 80% replace with [MASK]
        mask_token_id = self.tokenizer.convert_tokens_to_ids(MASK_TOKEN)
        input_ids[mask_positions & (rand < 0.8)] = mask_token_id
        # 10% replace with random token
        random_token_mask = mask_positions & (rand >= 0.8) & (rand < 0.9)
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[random_token_mask] = random_words[random_token_mask]
        # 10% keep original (no change)
        # labels for non-masked tokens set to -100
        labels[~mask_positions] = -100
        return input_ids, labels

    def __getitem__(self, idx):
        a, b, is_next = self.pairs[idx]
        # construct sequence: [CLS] A [SEP] B [SEP]
        encoded = self.tokenizer(
            a,
            b,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        input_ids = encoded['input_ids'].squeeze(0)
        token_type_ids = encoded['token_type_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        special_ids = set([
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.pad_token_id,
        ])
        masked_input, mlm_labels = self.mask_tokens(input_ids.clone(), special_ids)
        return {
            'input_ids': masked_input,
            'token_type_ids': token_type_ids,
            'attention_mask': attention_mask,
            'mlm_labels': mlm_labels,
            'nsp_labels': torch.tensor(is_next, dtype=torch.long),
        }


def load_wikitext_texts(split='train'):
    ds = load_dataset('wikitext', 'wikitext-2-raw-v1')[split]
    return [x['text'] for x in ds if len(x['text'].strip()) > 0]

if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    texts = load_wikitext_texts('train')[:200]  # small subset for speed
    dataset = MlmNspDataset(texts, tokenizer)
    sample = dataset[0]
    print(sample['input_ids'][:30])
    print(sample['mlm_labels'][:30])
    print(sample['nsp_labels'])

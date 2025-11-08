"""
Data loading and preprocessing utilities for NLP tasks
"""
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NLPDataLoader:
    """
    Data loader for various NLP tasks using HuggingFace datasets
    """
    
    def __init__(self, model_name='bert-base-uncased', max_length=128):
        """
        Initialize data loader
        
        Args:
            model_name: Name of the pre-trained model for tokenizer
            max_length: Maximum sequence length for tokenization
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_length = max_length
        logger.info(f"Initialized tokenizer: {model_name}")
    
    def load_wikitext_dataset(self, dataset_version='wikitext-2-raw-v1'):
        """
        Load WikiText dataset for language modeling
        
        Args:
            dataset_version: Version of WikiText dataset
            
        Returns:
            Dictionary with train, validation, and test datasets
        """
        logger.info(f"Loading {dataset_version} dataset...")
        dataset = load_dataset('wikitext', dataset_version)
        logger.info(f"Dataset loaded: {dataset}")
        return dataset
    
    def load_custom_dataset(self, dataset_name, config_name=None):
        """
        Load any HuggingFace dataset
        
        Args:
            dataset_name: Name of the dataset on HuggingFace
            config_name: Optional configuration name
            
        Returns:
            Loaded dataset
        """
        logger.info(f"Loading dataset: {dataset_name}")
        if config_name:
            dataset = load_dataset(dataset_name, config_name)
        else:
            dataset = load_dataset(dataset_name)
        return dataset
    
    def tokenize_function(self, examples, text_column='text'):
        """
        Tokenize text examples
        
        Args:
            examples: Batch of examples
            text_column: Name of the text column
            
        Returns:
            Tokenized examples
        """
        return self.tokenizer(
            examples[text_column],
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors=None
        )
    
    def prepare_mlm_dataset(self, dataset, text_column='text'):
        """
        Prepare dataset for Masked Language Modeling
        
        Args:
            dataset: HuggingFace dataset
            text_column: Name of the text column
            
        Returns:
            Processed dataset ready for MLM
        """
        logger.info("Tokenizing dataset for MLM...")
        
        # Filter out empty texts
        dataset = dataset.filter(lambda example: len(example[text_column].strip()) > 0)
        
        # Tokenize
        tokenized_dataset = dataset.map(
            lambda examples: self.tokenize_function(examples, text_column),
            batched=True,
            remove_columns=dataset['train'].column_names
        )
        
        logger.info("Dataset tokenization complete")
        return tokenized_dataset
    
    def prepare_classification_dataset(self, dataset, text_column='text', label_column='label'):
        """
        Prepare dataset for text classification
        
        Args:
            dataset: HuggingFace dataset
            text_column: Name of the text column
            label_column: Name of the label column
            
        Returns:
            Processed dataset ready for classification
        """
        logger.info("Tokenizing dataset for classification...")
        
        def tokenize_with_labels(examples):
            tokenized = self.tokenizer(
                examples[text_column],
                padding='max_length',
                truncation=True,
                max_length=self.max_length
            )
            tokenized['labels'] = examples[label_column]
            return tokenized
        
        tokenized_dataset = dataset.map(
            tokenize_with_labels,
            batched=True
        )
        
        logger.info("Dataset tokenization complete")
        return tokenized_dataset
    
    def create_dataloader(self, dataset, batch_size=8, shuffle=True):
        """
        Create PyTorch DataLoader
        
        Args:
            dataset: Tokenized dataset
            batch_size: Batch size
            shuffle: Whether to shuffle data
            
        Returns:
            DataLoader object
        """
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )


def main():
    """
    Example usage
    """
    # Initialize data loader
    data_loader = NLPDataLoader(model_name='bert-base-uncased', max_length=128)
    
    # Load WikiText dataset
    dataset = data_loader.load_wikitext_dataset('wikitext-2-raw-v1')
    
    # Prepare for MLM
    tokenized_dataset = data_loader.prepare_mlm_dataset(dataset)
    
    # Print sample
    logger.info(f"Sample tokenized example: {tokenized_dataset['train'][0]}")
    
    # Create DataLoader
    train_dataloader = data_loader.create_dataloader(
        tokenized_dataset['train'],
        batch_size=8,
        shuffle=True
    )
    
    logger.info(f"DataLoader created with {len(train_dataloader)} batches")


if __name__ == '__main__':
    main()

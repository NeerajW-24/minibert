"""
Evaluation script for fine-tuned BERT models
Supports MLM perplexity and classification metrics
"""
import torch
import numpy as np
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling
)
from torch.utils.data import DataLoader
from datasets import load_dataset
from tqdm import tqdm
import argparse
import os
from pathlib import Path
import logging
import math
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BERTEvaluator:
    """
    Evaluate fine-tuned BERT models
    """
    
    def __init__(self, model_path, task='mlm'):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to fine-tuned model
            task: Type of task ('mlm' or 'classification')
        """
        self.model_path = model_path
        self.task = task
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)

            # Load model based on task
            if task == 'mlm':
                self.model = AutoModelForMaskedLM.from_pretrained(model_path)
                logger.info(f"Loaded MLM model from {model_path}")
            elif task == 'classification':
                self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
                logger.info(f"Loaded classification model from {model_path}")
            else:
                raise ValueError(f"Unsupported task: {task}")
        except Exception as e:
            logger.error(
                "Failed to load model/tokenizer from '%s'. If this is a local path, make sure it exists and contains a saved model (config.json, tokenizer.json, pytorch_model.bin).",
                model_path,
            )
            raise
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Using device: {self.device}")
    
    def prepare_test_data(self, dataset_name, config=None, text_column='text', label_column='label', max_length=128):
        """
        Prepare test dataset
        
        Args:
            dataset_name: Name of dataset
            config: Dataset configuration
            text_column: Name of text column
            label_column: Name of label column (for classification)
            max_length: Maximum sequence length
            
        Returns:
            Tokenized test dataset
        """
        logger.info(f"Loading test dataset: {dataset_name}")
        
        if config:
            dataset = load_dataset(dataset_name, config)
        else:
            dataset = load_dataset(dataset_name)
        
        def tokenize_function(examples):
            if self.task == 'mlm':
                texts = [text for text in examples[text_column] if len(text.strip()) > 0]
                if not texts:
                    return {'input_ids': [], 'attention_mask': []}
                return self.tokenizer(
                    texts,
                    padding='max_length',
                    truncation=True,
                    max_length=max_length,
                    return_special_tokens_mask=True
                )
            else:  # classification
                tokenized = self.tokenizer(
                    examples[text_column],
                    padding='max_length',
                    truncation=True,
                    max_length=max_length
                )
                if label_column in examples:
                    tokenized['labels'] = examples[label_column]
                return tokenized
        
        logger.info("Tokenizing test dataset...")
        if self.task == 'mlm':
            tokenized_dataset = dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=dataset['test'].column_names
            )
        else:
            tokenized_dataset = dataset.map(
                tokenize_function,
                batched=True
            )
        
        return tokenized_dataset['test']
    
    def evaluate_mlm(self, test_dataset, batch_size=8):
        """
        Evaluate MLM model using perplexity
        
        Args:
            test_dataset: Test dataset
            batch_size: Batch size for evaluation
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("Evaluating MLM model...")
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=0.15
        )
        
        # Create dataloader
        dataloader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            collate_fn=data_collator
        )
        
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(**batch)
                loss = outputs.loss

                # Count only masked tokens (labels != -100) for accurate NLL/token
                token_count = (batch['labels'] != -100).sum().item()
                if token_count == 0:
                    continue

                # Accumulate total negative log-likelihood across tokens
                total_loss += loss.item() * token_count
                total_tokens += token_count
        
        # Calculate perplexity
        if total_tokens == 0:
            avg_loss = float('inf')
            perplexity = float('inf')
        else:
            avg_loss = total_loss / total_tokens
            perplexity = math.exp(avg_loss)
        
        results = {
            'perplexity': perplexity,
            'average_loss': avg_loss
        }
        
        logger.info(f"Perplexity: {perplexity:.4f}")
        logger.info(f"Average Loss: {avg_loss:.4f}")
        
        return results
    
    def evaluate_classification(self, test_dataset, batch_size=8):
        """
        Evaluate classification model
        
        Args:
            test_dataset: Test dataset
            batch_size: Batch size for evaluation
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("Evaluating classification model...")
        
        # Create dataloader
        dataloader = DataLoader(
            test_dataset,
            batch_size=batch_size
        )
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                # Extract labels
                labels = batch.pop('labels')
                
                # Move batch to device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(**batch)
                logits = outputs.logits
                
                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted'
        )
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1 Score: {f1:.4f}")
        
        # Detailed classification report
        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(all_labels, all_predictions))
        
        return results
    
    def evaluate(self, test_dataset, batch_size=8):
        """
        Universal evaluate method
        
        Args:
            test_dataset: Test dataset
            batch_size: Batch size for evaluation
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.task == 'mlm':
            return self.evaluate_mlm(test_dataset, batch_size)
        elif self.task == 'classification':
            return self.evaluate_classification(test_dataset, batch_size)
        else:
            raise ValueError(f"Unsupported task: {self.task}")
    
    def predict(self, texts, batch_size=8):
        """
        Make predictions on new texts
        
        Args:
            texts: List of text strings
            batch_size: Batch size for prediction
            
        Returns:
            Predictions
        """
        if self.task != 'classification':
            raise NotImplementedError("Prediction only supported for classification tasks")
        
        logger.info(f"Making predictions on {len(texts)} texts...")
        
        # Tokenize
        encodings = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        )
        
        # Create dataloader
        dataset = torch.utils.data.TensorDataset(
            encodings['input_ids'],
            encodings['attention_mask']
        )
        dataloader = DataLoader(dataset, batch_size=batch_size)
        
        all_predictions = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                input_ids, attention_mask = batch
                input_ids = input_ids.to(self.device)
                attention_mask = attention_mask.to(self.device)
                
                # Forward pass
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                
                # Get predictions and probabilities
                predictions = torch.argmax(logits, dim=-1)
                probabilities = torch.softmax(logits, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        return {
            'predictions': all_predictions,
            'probabilities': all_probabilities
        }


def main():
    """
    Example evaluation
    """
    parser = argparse.ArgumentParser(description="Evaluate BERT models")
    parser.add_argument(
        "--task", choices=["mlm", "classification"], default="mlm",
        help="Task type"
    )
    parser.add_argument(
        "--model_path", default=None,
        help="Path to local model directory or Hugging Face model id"
    )
    args = parser.parse_args()

    # Resolve model path
    chosen_model = args.model_path
    if chosen_model is None:
        # Prefer project root models dir
        project_root = Path(__file__).resolve().parent.parent
        candidates = [
            project_root / "models" / "bert_mlm_wikitext" / "final_model",
            Path(__file__).resolve().parent / "models" / "bert_mlm_wikitext" / "final_model",
        ]
        for p in candidates:
            if p.is_dir():
                chosen_model = str(p)
                logger.info(f"Found local model at: {chosen_model}")
                break
        if chosen_model is None:
            # Fallback to base model for demo
            chosen_model = "bert-base-uncased"
            logger.warning(
                "No local fine-tuned model found. Falling back to '%s'. Run 'python train.py' to create a local model.",
                chosen_model,
            )

    # Evaluate model
    evaluator = BERTEvaluator(model_path=chosen_model, task=args.task)
    
    # Prepare test data
    test_dataset = evaluator.prepare_test_data(
        dataset_name='wikitext',
        config='wikitext-2-raw-v1'
    )
    
    # Evaluate
    results = evaluator.evaluate(test_dataset, batch_size=8)
    
    logger.info(f"Evaluation results: {results}")


if __name__ == '__main__':
    main()

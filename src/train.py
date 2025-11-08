"""
BERT Fine-tuning script for various NLP tasks
Supports Masked Language Modeling, Text Classification, and more
"""
import torch
import torch.nn as nn
from transformers import (
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)
from datasets import load_dataset
import numpy as np
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BERTFineTuner:
    """
    Fine-tune BERT for various NLP tasks
    """
    
    def __init__(
        self,
        model_name='bert-base-uncased',
        task='mlm',  # 'mlm' or 'classification'
        num_labels=2,
        output_dir='./models/fine_tuned'
    ):
        """
        Initialize BERT fine-tuner
        
        Args:
            model_name: Pre-trained model name
            task: Type of task ('mlm' or 'classification')
            num_labels: Number of labels for classification
            output_dir: Directory to save fine-tuned model
        """
        self.model_name = model_name
        self.task = task
        self.num_labels = num_labels
        self.output_dir = output_dir
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Initialize model based on task
        if task == 'mlm':
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
            logger.info(f"Loaded {model_name} for Masked Language Modeling")
        elif task == 'classification':
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels
            )
            logger.info(f"Loaded {model_name} for Classification with {num_labels} labels")
        else:
            raise ValueError(f"Unsupported task: {task}")
        
        # Check for GPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        logger.info(f"Using device: {self.device}")
    
    def prepare_mlm_data(self, dataset_name='wikitext', config='wikitext-2-raw-v1', max_length=128):
        """
        Prepare data for Masked Language Modeling
        
        Args:
            dataset_name: Name of dataset
            config: Dataset configuration
            max_length: Maximum sequence length
            
        Returns:
            Tokenized dataset
        """
        logger.info(f"Loading dataset: {dataset_name}/{config}")
        dataset = load_dataset(dataset_name, config)
        
        def tokenize_function(examples):
            # Filter out empty texts
            texts = [text for text in examples['text'] if len(text.strip()) > 0]
            if not texts:
                return {'input_ids': [], 'attention_mask': []}
            
            return self.tokenizer(
                texts,
                padding='max_length',
                truncation=True,
                max_length=max_length,
                return_special_tokens_mask=True
            )
        
        logger.info("Tokenizing dataset...")
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset['train'].column_names
        )
        
        return tokenized_dataset
    
    def prepare_classification_data(self, dataset_name, text_column='text', label_column='label', max_length=128):
        """
        Prepare data for text classification
        
        Args:
            dataset_name: Name of dataset
            text_column: Name of text column
            label_column: Name of label column
            max_length: Maximum sequence length
            
        Returns:
            Tokenized dataset
        """
        logger.info(f"Loading dataset: {dataset_name}")
        dataset = load_dataset(dataset_name)
        
        def tokenize_function(examples):
            tokenized = self.tokenizer(
                examples[text_column],
                padding='max_length',
                truncation=True,
                max_length=max_length
            )
            tokenized['labels'] = examples[label_column]
            return tokenized
        
        logger.info("Tokenizing dataset...")
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True
        )
        
        return tokenized_dataset
    
    def train_mlm(
        self,
        train_dataset,
        eval_dataset=None,
        epochs=3,
        batch_size=8,
        learning_rate=2e-5,
        mlm_probability=0.15,
        save_steps=500,
        eval_steps=500
    ):
        """
        Train model for Masked Language Modeling
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            mlm_probability: Probability of masking tokens
            save_steps: Save checkpoint every N steps
            eval_steps: Evaluate every N steps
        """
        logger.info("Starting MLM training...")
        
        # Data collator for MLM
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=mlm_probability
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            save_steps=save_steps,
            eval_steps=eval_steps if eval_dataset else None,
            evaluation_strategy="steps" if eval_dataset else "no",
            logging_dir=f'{self.output_dir}/logs',
            logging_steps=100,
            save_total_limit=2,
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss" if eval_dataset else None,
            warmup_steps=500,
            weight_decay=0.01,
            push_to_hub=False,
        )
        
        # Initialize Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )
        
        # Train
        logger.info("Training started...")
        trainer.train()
        
        # Save final model
        final_model_path = f'{self.output_dir}/final_model'
        trainer.save_model(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        logger.info(f"Model saved to {final_model_path}")
        
        return trainer
    
    def train_classification(
        self,
        train_dataset,
        eval_dataset=None,
        epochs=3,
        batch_size=8,
        learning_rate=2e-5,
        save_steps=500,
        eval_steps=500
    ):
        """
        Train model for text classification
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            save_steps: Save checkpoint every N steps
            eval_steps: Evaluate every N steps
        """
        logger.info("Starting classification training...")
        
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            accuracy = (predictions == labels).mean()
            return {'accuracy': accuracy}
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            save_steps=save_steps,
            eval_steps=eval_steps if eval_dataset else None,
            evaluation_strategy="steps" if eval_dataset else "no",
            logging_dir=f'{self.output_dir}/logs',
            logging_steps=100,
            save_total_limit=2,
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="accuracy" if eval_dataset else None,
            warmup_steps=500,
            weight_decay=0.01,
            push_to_hub=False,
        )
        
        # Initialize Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics if eval_dataset else None,
        )
        
        # Train
        logger.info("Training started...")
        trainer.train()
        
        # Save final model
        final_model_path = f'{self.output_dir}/final_model'
        trainer.save_model(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        logger.info(f"Model saved to {final_model_path}")
        
        return trainer
    
    def train(self, train_dataset, eval_dataset=None, **kwargs):
        """
        Universal train method that dispatches to task-specific training
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            **kwargs: Additional training arguments
        """
        if self.task == 'mlm':
            return self.train_mlm(train_dataset, eval_dataset, **kwargs)
        elif self.task == 'classification':
            return self.train_classification(train_dataset, eval_dataset, **kwargs)
        else:
            raise ValueError(f"Unsupported task: {self.task}")


def main():
    """
    Example: Fine-tune BERT for Masked Language Modeling on WikiText-2
    """
    # Initialize fine-tuner
    fine_tuner = BERTFineTuner(
        model_name='bert-base-uncased',
        task='mlm',
        output_dir='./models/bert_mlm_wikitext'
    )
    
    # Prepare data
    tokenized_dataset = fine_tuner.prepare_mlm_data(
        dataset_name='wikitext',
        config='wikitext-2-raw-v1',
        max_length=128
    )
    
    # Train
    trainer = fine_tuner.train(
        train_dataset=tokenized_dataset['train'],
        eval_dataset=tokenized_dataset['validation'],
        epochs=3,
        batch_size=8,
        learning_rate=2e-5
    )
    
    logger.info("Training complete!")


if __name__ == '__main__':
    main()

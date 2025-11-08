"""
Utility functions for the NLP project
"""
import torch
from datetime import datetime
import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any


def get_device():
    """Get the best available device (GPU/CPU)"""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save_config(config: Dict[str, Any], output_dir: str):
    """
    Save configuration to JSON file
    
    Args:
        config: Configuration dictionary
        output_dir: Output directory
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    config_path = os.path.join(output_dir, 'config.json')
    
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Configuration saved to {config_path}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from JSON file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config


def plot_training_history(log_dir: str, output_path: str = None):
    """
    Plot training history from TensorBoard logs
    
    Args:
        log_dir: Directory containing training logs
        output_path: Path to save the plot
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator
        
        ea = event_accumulator.EventAccumulator(log_dir)
        ea.Reload()
        
        # Get training loss
        train_loss = [(s.step, s.value) for s in ea.Scalars('loss')]
        
        # Plot
        plt.figure(figsize=(10, 6))
        steps, losses = zip(*train_loss)
        plt.plot(steps, losses, label='Training Loss')
        plt.xlabel('Steps')
        plt.ylabel('Loss')
        plt.title('Training History')
        plt.legend()
        plt.grid(True)
        
        if output_path:
            plt.savefig(output_path)
            print(f"Plot saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error plotting training history: {e}")


def count_parameters(model):
    """
    Count trainable parameters in a model
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_gpu_memory():
    """Print GPU memory usage"""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            print(f"GPU {i}:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved: {reserved:.2f} GB")
    else:
        print("CUDA not available")


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable format
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def create_submission_file(
    model_path: str,
    results: Dict[str, float],
    output_path: str = 'submission.json'
):
    """
    Create submission file with results
    
    Args:
        model_path: Path to trained model
        results: Evaluation results
        output_path: Path to save submission file
    """
    submission = {
        'model_path': model_path,
        'results': results,
        # Use standard library datetime for a valid timestamp
        'timestamp': datetime.utcnow().isoformat() + 'Z'
    }
    
    with open(output_path, 'w') as f:
        json.dump(submission, f, indent=2)
    
    print(f"Submission file created: {output_path}")


def print_model_info(model):
    """
    Print model information
    
    Args:
        model: PyTorch model
    """
    print("=" * 50)
    print("Model Information")
    print("=" * 50)
    print(f"Model type: {type(model).__name__}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Device: {next(model.parameters()).device}")
    print("=" * 50)


def print_dataset_info(dataset):
    """
    Print dataset information
    
    Args:
        dataset: HuggingFace dataset
    """
    print("=" * 50)
    print("Dataset Information")
    print("=" * 50)
    print(f"Dataset: {dataset}")
    if hasattr(dataset, 'column_names'):
        print(f"Columns: {dataset.column_names}")
    print(f"Number of examples: {len(dataset)}")
    print("=" * 50)


if __name__ == '__main__':
    # Test utilities
    device = get_device()
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print_gpu_memory()

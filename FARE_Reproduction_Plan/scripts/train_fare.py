"""
FARE Training Script
Paper: Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings

This script trains FARE (Fine-tuning for Adversarially Robust Embeddings) 
on CLIP vision encoders using unsupervised adversarial training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import argparse
import os
import time
from tqdm import tqdm
import yaml

# Import local modules
from src.models.clip_model import CLIPModel, load_clip_from_openai
from src.models.fare_vision_encoder import FAREVisionEncoder
from src.training.fare_trainer import FARETrainer
from src.training.pgd_attack import PGDAttacker
from src.utils.checkpoint import save_checkpoint, load_checkpoint
from src.utils.metrics import compute_embedding_distances


def parse_args():
    parser = argparse.ArgumentParser(description="Train FARE models")
    
    # Configuration
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')
    
    # Training control
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs from config')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Override batch size from config')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device index')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import numpy as np
    np.random.seed(seed)


def create_dataset(config):
    """
    Create ImageNet dataset for training
    
    Args:
        config: Configuration dictionary
    
    Returns:
        DataLoader for ImageNet training
    """
    normalize = transforms.Normalize(
        mean=config['dataset'].get('normalize_mean', [0.48145466, 0.4578275, 0.40821073]),
        std=config['dataset'].get('normalize_std', [0.26862954, 0.26130258, 0.27577711])
    )
    
    train_transform = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize
    ])
    
    # ImageNet training data
    imagenet_path = config['dataset']['root']
    train_dir = os.path.join(imagenet_path, 'train')
    
    from torchvision.datasets import ImageFolder
    train_dataset = ImageFolder(train_dir, transform=train_transform)
    
    batch_size = config['training']['batch_size']
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True
    )
    
    return train_loader


def create_model(config, device):
    """
    Create and initialize FARE model
    
    Args:
        config: Configuration dictionary
        device: Device to load model on
    
    Returns:
        original_clip: Frozen original CLIP model
        fare_model: Trainable FARE model
    """
    # Load original CLIP (frozen)
    architecture = config['model']['architecture']
    pretrained_source = config['model'].get('pretrained_source', 'openai')
    
    print(f"Loading {architecture} from {pretrained_source}...")
    original_clip = load_clip_from_openai(architecture, device)
    original_clip.eval()
    
    # Freeze original model
    for param in original_clip.parameters():
        param.requires_grad = False
    
    # Initialize FARE model (trainable copy)
    fare_model = FAREVisionEncoder(
        original_clip=original_clip,
        config=config
    )
    fare_model.train()
    
    return original_clip, fare_model


def train_fare(config, train_loader, original_clip, fare_model, device, output_dir):
    """
    Main training loop for FARE
    
    Args:
        config: Configuration dictionary
        train_loader: DataLoader for training
        original_clip: Frozen original CLIP
        fare_model: Trainable FARE model
        device: Device
        output_dir: Output directory
    """
    # Initialize trainer
    trainer = FARETrainer(
        original_clip=original_clip,
        trainable_model=fare_model,
        config=config,
        device=device
    )
    
    epochs = config['training']['epochs']
    print(f"\n{'='*60}")
    print(f"Starting FARE Training")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {config['training']['batch_size']}")
    print(f"  Learning Rate: {config['optimizer']['lr']}")
    print(f"  Epsilon: {config['training']['epsilon']}")
    print(f"  PGD Steps: {config['training']['pgd_steps']}")
    print(f"{'='*60}\n")
    
    # Training loop
    global_step = 0
    best_loss = float('inf')
    
    for epoch in range(epochs):
        fare_model.train()
        epoch_losses = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)
            
            # Compute FARE loss and perform training step
            loss = trainer.train_step(images, labels)
            epoch_losses.append(loss)
            
            global_step += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss:.4f}',
                'lr': f'{trainer.get_lr():.2e}'
            })
            
            # Periodic checkpointing
            if global_step % config['logging'].get('save_interval', 1000) == 0:
                checkpoint_path = os.path.join(
                    output_dir, 
                    f'fare_step_{global_step}.pt'
                )
                trainer.save_checkpoint(checkpoint_path)
        
        # Epoch summary
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Average Loss: {avg_loss:.4f}")
        print(f"  Final LR: {trainer.get_lr():.2e}")
        
        # Save epoch checkpoint
        epoch_path = os.path.join(
            output_dir, 
            f'fare_epoch_{epoch+1}.pt'
        )
        trainer.save_checkpoint(epoch_path)
        
        # Track best
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(output_dir, 'fare_best.pt')
            trainer.save_checkpoint(best_path)
            print(f"  New best model saved!")
    
    return trainer


def main():
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command line args
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
    
    # Save config
    config_path = os.path.join(args.output_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    # Create dataset
    print("\nLoading ImageNet dataset...")
    train_loader = create_dataset(config)
    print(f"  Training samples: {len(train_loader.dataset)}")
    print(f"  Batches per epoch: {len(train_loader)}")
    
    # Create model
    original_clip, fare_model = create_model(config, device)
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        fare_model = load_checkpoint(args.resume, fare_model, device)
    
    # Train
    start_time = time.time()
    trainer = train_fare(
        config, 
        train_loader, 
        original_clip, 
        fare_model, 
        device, 
        os.path.join(args.output_dir, 'checkpoints')
    )
    training_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"Training completed in {training_time/60:.1f} minutes")
    print(f"Models saved to: {os.path.join(args.output_dir, 'checkpoints')}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
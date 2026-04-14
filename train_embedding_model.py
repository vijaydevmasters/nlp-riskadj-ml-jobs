"""
Embedding Model Training Script

Fine-tunes BioClinical-ModernBERT-large for medical evidence retrieval
using LoRA (Low-Rank Adaptation) with triplet contrastive learning.

Design Decisions:
- LoRA over QLoRA: Model is 350M params, quantization unnecessary
- TripletMarginLoss: Simple, proven, interpretable margin
- Full shuffle for training: Prevents order memorization
- Early stopping on val loss when --val-file is provided, otherwise on train loss
"""

import argparse
import json
import logging
import os
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

# Disable torch compilation for compatibility
import torch._dynamo
torch._dynamo.config.disable = True


@dataclass
class TrainingConfig:
    """Training configuration with sensible defaults"""
    
    # Model
    model_name: str = "./models_nexus"
    max_length: int = 128
    
    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = None
    
    # Training
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Loss
    margin: float = 0.3
    
    # Early stopping
    patience: int = 3
    min_delta: float = 0.0001
    
    # Checkpointing
    output_dir: str = "./trained_model"
    save_every_n_epochs: int = 1
    
    # Device
    use_fp16: bool = True
    
    # Debug
    debug_mode: bool = False
    
    def __post_init__(self):
        if self.lora_target_modules is None:
            # ModernBERT attention and FFN layers
            self.lora_target_modules = ['Wqkv', 'out_proj', 'Wi', 'Wo']


class TripletDataset(Dataset):
    """Dataset for triplet training"""
    
    def __init__(self, triplet_file: str, tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.triplets = []
        
        with open(triplet_file, 'r') as f:
            for line in f:
                if line.strip():
                    self.triplets.append(json.loads(line))
    
    def __len__(self):
        return len(self.triplets)
    
    def __getitem__(self, idx):
        triplet = self.triplets[idx]
        return {
            'anchor': triplet['anchor']['text'],
            'positive': triplet['positive']['text'],
            'negative': triplet['negative']['text'],
            'combination_type': triplet.get('combination_type', 'unknown'),
            'difficulty': triplet.get('difficulty', 'unknown')
        }
    
    def get_stats(self) -> Dict:
        """Get dataset statistics"""
        combo_counts = {}
        diff_counts = {}
        
        for t in self.triplets:
            combo = t.get('combination_type', 'unknown')
            diff = t.get('difficulty', 'unknown')
            combo_counts[combo] = combo_counts.get(combo, 0) + 1
            diff_counts[diff] = diff_counts.get(diff, 0) + 1
        
        return {
            'total': len(self.triplets),
            'combinations': combo_counts,
            'difficulties': diff_counts
        }


class TripletCollator:
    """Collate triplets into batches"""
    
    def __init__(self, tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, batch):
        anchors = [item['anchor'] for item in batch]
        positives = [item['positive'] for item in batch]
        negatives = [item['negative'] for item in batch]
        
        anchor_enc = self.tokenizer(
            anchors, padding=True, truncation=True,
            max_length=self.max_length, return_tensors='pt'
        )
        positive_enc = self.tokenizer(
            positives, padding=True, truncation=True,
            max_length=self.max_length, return_tensors='pt'
        )
        negative_enc = self.tokenizer(
            negatives, padding=True, truncation=True,
            max_length=self.max_length, return_tensors='pt'
        )
        
        return {
            'anchor_input_ids': anchor_enc['input_ids'],
            'anchor_attention_mask': anchor_enc['attention_mask'],
            'positive_input_ids': positive_enc['input_ids'],
            'positive_attention_mask': positive_enc['attention_mask'],
            'negative_input_ids': negative_enc['input_ids'],
            'negative_attention_mask': negative_enc['attention_mask']
        }


class EmbeddingModel(nn.Module):
    """Wrapper for embedding extraction with mean pooling"""
    
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model
    
    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state
        
        # Mean pooling
        mask_expanded = attention_mask.unsqueeze(-1).float()
        sum_embeddings = (token_embeddings * mask_expanded).sum(dim=1)
        sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
        
        return sum_embeddings / sum_mask


class TripletTrainer:
    """Main trainer class"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logging.getLogger(__name__)
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_pos_sim': [],
            'train_neg_sim': [],
            'val_pos_sim': [],
            'val_neg_sim': [],
            'learning_rates': []
        }
        
        # Early stopping (tracks best val loss when val data exists, else best train loss)
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.best_epoch = 0
        
        # Set seeds
        self._set_seeds(42)
    
    def _set_seeds(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def setup(self):
        """Initialize model, tokenizer, and optimizer"""
        self.logger.info("="*60)
        self.logger.info("Setting up training...")
        self.logger.info("="*60)
        
        # Load tokenizer
        self.logger.info(f"Loading tokenizer: {self.config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Debug: Tokenizer info
        if self.config.debug_mode:
            self._debug_tokenizer()
        
        # Load base model
        self.logger.info(f"Loading base model: {self.config.model_name}")
        base_model = AutoModel.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16 if self.config.use_fp16 else torch.float32,
            trust_remote_code=True
        )
        
        # Configure LoRA
        self.logger.info("Configuring LoRA adapters...")
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.lora_target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION
        )
        
        # Apply LoRA
        peft_model = get_peft_model(base_model, lora_config)
        self.model = EmbeddingModel(peft_model).to(self.device)
        
        # Log parameter counts
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
        
        # Debug: Model info
        if self.config.debug_mode:
            self._debug_model()
        
        # Create output directory
        os.makedirs(self.config.output_dir, exist_ok=True)
    
    def _debug_tokenizer(self):
        """Print tokenizer debug info"""
        self.logger.info("\n" + "="*60)
        self.logger.info("🔍 DEBUG: TOKENIZER")
        self.logger.info("="*60)
        self.logger.info(f"Class: {self.tokenizer.__class__.__name__}")
        self.logger.info(f"Vocab size: {self.tokenizer.vocab_size:,}")
        self.logger.info(f"Max length: {self.tokenizer.model_max_length}")
        self.logger.info(f"PAD: {self.tokenizer.pad_token} (ID: {self.tokenizer.pad_token_id})")
        
        # Test tokenization
        test = "Patient has diabetes mellitus type 2."
        tokens = self.tokenizer(test, return_tensors='pt')
        self.logger.info(f"\nTest: '{test}'")
        self.logger.info(f"Tokens: {tokens['input_ids'][0].tolist()[:15]}...")
        self.logger.info(f"Decoded: {self.tokenizer.decode(tokens['input_ids'][0])}")
        self.logger.info("="*60 + "\n")
    
    def _debug_model(self):
        """Print model debug info"""
        self.logger.info("\n" + "="*60)
        self.logger.info("🔍 DEBUG: MODEL")
        self.logger.info("="*60)
        
        lora_params = []
        for name, param in self.model.named_parameters():
            if 'lora' in name.lower() and param.requires_grad:
                lora_params.append((name, param.shape))
        
        self.logger.info(f"LoRA layers: {len(lora_params)}")
        for name, shape in lora_params[:5]:
            self.logger.info(f"  {name}: {shape}")
        if len(lora_params) > 5:
            self.logger.info(f"  ... and {len(lora_params) - 5} more")
        self.logger.info("="*60 + "\n")
    
    def load_data(self, train_file: str, val_file: Optional[str] = None):
        """Load training and optionally validation data"""
        self.logger.info("Loading datasets...")
        
        # Create training dataset
        train_dataset = TripletDataset(train_file, self.tokenizer, self.config.max_length)
        train_stats = train_dataset.get_stats()
        self.logger.info(f"Training: {train_stats['total']:,} triplets")
        
        if self.config.debug_mode:
            self._debug_dataset(train_dataset, "Training")
        
        # Create collator
        collator = TripletCollator(self.tokenizer, self.config.max_length)
        
        # Training dataloader
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=2,
            pin_memory=True
        )
        self.logger.info(f"Train batches: {len(self.train_loader):,}")
        
        # Validation dataloader (optional)
        if val_file is not None:
            val_dataset = TripletDataset(val_file, self.tokenizer, self.config.max_length)
            val_stats = val_dataset.get_stats()
            self.logger.info(f"Validation: {val_stats['total']:,} triplets")
            
            if self.config.debug_mode:
                self._debug_dataset(val_dataset, "Validation")
            
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size * 2,
                shuffle=False,
                collate_fn=collator,
                num_workers=2,
                pin_memory=True
            )
            self.logger.info(f"Val batches: {len(self.val_loader):,}")
            self.has_val = True
        else:
            self.val_loader = None
            self.has_val = False
            self.logger.info("No validation file provided — early stopping will use train loss")
    
    def _debug_dataset(self, dataset: TripletDataset, name: str):
        """Print dataset debug info"""
        self.logger.info(f"\n🔍 DEBUG: {name} Dataset")
        self.logger.info("-"*40)
        
        stats = dataset.get_stats()
        self.logger.info(f"Combinations: {stats['combinations']}")
        self.logger.info(f"Difficulties: {stats['difficulties']}")
        
        # Sample triplet
        sample = dataset[0]
        self.logger.info(f"\nSample triplet:")
        self.logger.info(f"  Anchor: {sample['anchor'][:80]}...")
        self.logger.info(f"  Positive: {sample['positive'][:80]}...")
        self.logger.info(f"  Negative: {sample['negative'][:80]}...")
        self.logger.info(f"  Type: {sample['combination_type']}, Difficulty: {sample['difficulty']}")
    
    def train(self):
        """Main training loop"""
        self.logger.info("\n" + "="*60)
        self.logger.info("Starting training...")
        self.logger.info("="*60)
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Setup scheduler
        total_steps = len(self.train_loader) * self.config.num_epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        self.logger.info(f"Total steps: {total_steps:,}")
        self.logger.info(f"Warmup steps: {warmup_steps:,}")
        self.logger.info(f"Early stopping patience: {self.config.patience}")
        self.logger.info(f"Early stopping metric: {'val loss' if self.has_val else 'train loss'}")
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if self.config.use_fp16 else None
        
        # Training loop
        for epoch in range(self.config.num_epochs):
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            self.logger.info("="*60)
            
            # Train epoch
            train_metrics = self._train_epoch(optimizer, scheduler, scaler, epoch)
            
            # Validate only if val data is available
            val_metrics = self._validate() if self.has_val else None
            
            # Log metrics
            self._log_epoch(epoch, train_metrics, val_metrics, scheduler.get_last_lr()[0])
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_pos_sim'].append(train_metrics['pos_sim'])
            self.history['train_neg_sim'].append(train_metrics['neg_sim'])
            self.history['learning_rates'].append(scheduler.get_last_lr()[0])
            if val_metrics is not None:
                self.history['val_loss'].append(val_metrics['loss'])
                self.history['val_pos_sim'].append(val_metrics['pos_sim'])
                self.history['val_neg_sim'].append(val_metrics['neg_sim'])
            
            # Early stopping: use val loss when available, else train loss
            monitor_loss = val_metrics['loss'] if val_metrics is not None else train_metrics['loss']
            monitor_label = "Val" if val_metrics is not None else "Train"
            
            if monitor_loss < self.best_loss - self.config.min_delta:
                self.best_loss = monitor_loss
                self.patience_counter = 0
                self.best_epoch = epoch + 1
                self._save_checkpoint('best', epoch)
                self.logger.info(f"  New best model! {monitor_label} loss: {monitor_loss:.4f}")
            else:
                self.patience_counter += 1
                self.logger.warning(
                    f"  No improvement. Patience: {self.patience_counter}/{self.config.patience}"
                )
            
            # Save checkpoint periodically
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self._save_checkpoint(f'epoch_{epoch + 1}', epoch)
            
            # Plot every 3 epochs
            if (epoch + 1) % 3 == 0:
                self._plot_training_curves(epoch + 1)
            
            # Check early stopping
            if self.patience_counter >= self.config.patience:
                self.logger.info(f"\nEarly stopping triggered at epoch {epoch + 1}")
                self.logger.info(f"   Best epoch: {self.best_epoch} with {monitor_label} loss: {self.best_loss:.4f}")
                break
        
        # Final save and plot
        self._save_checkpoint('final', epoch)
        self._plot_training_curves(epoch + 1, final=True)
        self._save_training_history()

        # Merge best LoRA into base and save self-contained model
        self._save_merged_model()
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info("Training complete!")
        self.logger.info(f"Best model at epoch {self.best_epoch} — "
                         f"{'val' if self.has_val else 'train'} loss: {self.best_loss:.4f}")
        self.logger.info(f"LoRA-only checkpoint : {os.path.join(self.config.output_dir, 'best')}")
        self.logger.info(f"Self-contained model : {os.path.join(self.config.output_dir, 'merged')}")
        self.logger.info("="*60)
    
    def _train_epoch(self, optimizer, scheduler, scaler, epoch: int) -> Dict:
        """Train one epoch"""
        self.model.train()
        
        total_loss = 0
        total_pos_sim = 0
        total_neg_sim = 0
        num_batches = 0
        
        progress = tqdm(self.train_loader, desc=f"Training")
        
        for batch_idx, batch in enumerate(progress):
            # Move to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Debug first batch
            if self.config.debug_mode and epoch == 0 and batch_idx == 0:
                self._debug_batch(batch)
            
            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(enabled=self.config.use_fp16):
                # Get embeddings
                anchor_emb = self.model(
                    batch['anchor_input_ids'],
                    batch['anchor_attention_mask']
                )
                positive_emb = self.model(
                    batch['positive_input_ids'],
                    batch['positive_attention_mask']
                )
                negative_emb = self.model(
                    batch['negative_input_ids'],
                    batch['negative_attention_mask']
                )
                
                # Normalize embeddings
                anchor_emb = F.normalize(anchor_emb, p=2, dim=1)
                positive_emb = F.normalize(positive_emb, p=2, dim=1)
                negative_emb = F.normalize(negative_emb, p=2, dim=1)
                
                # Compute similarities
                pos_sim = F.cosine_similarity(anchor_emb, positive_emb)
                neg_sim = F.cosine_similarity(anchor_emb, negative_emb)
                
                # Triplet margin loss
                # Loss = max(0, margin - pos_sim + neg_sim)
                loss = F.relu(self.config.margin - pos_sim + neg_sim).mean()
            
            # Backward pass
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                optimizer.step()
            
            scheduler.step()
            optimizer.zero_grad()
            
            # Track metrics
            total_loss += loss.item()
            total_pos_sim += pos_sim.mean().item()
            total_neg_sim += neg_sim.mean().item()
            num_batches += 1
            
            # Update progress bar
            progress.set_postfix({
                'loss': f'{loss.item():.4f}',
                'pos': f'{pos_sim.mean().item():.3f}',
                'neg': f'{neg_sim.mean().item():.3f}'
            })
        
        return {
            'loss': total_loss / num_batches,
            'pos_sim': total_pos_sim / num_batches,
            'neg_sim': total_neg_sim / num_batches
        }
    
    def _validate(self) -> Dict:
        """Validate model"""
        self.model.eval()
        
        total_loss = 0
        total_pos_sim = 0
        total_neg_sim = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                with torch.cuda.amp.autocast(enabled=self.config.use_fp16):
                    anchor_emb = self.model(
                        batch['anchor_input_ids'],
                        batch['anchor_attention_mask']
                    )
                    positive_emb = self.model(
                        batch['positive_input_ids'],
                        batch['positive_attention_mask']
                    )
                    negative_emb = self.model(
                        batch['negative_input_ids'],
                        batch['negative_attention_mask']
                    )
                    
                    anchor_emb = F.normalize(anchor_emb, p=2, dim=1)
                    positive_emb = F.normalize(positive_emb, p=2, dim=1)
                    negative_emb = F.normalize(negative_emb, p=2, dim=1)
                    
                    pos_sim = F.cosine_similarity(anchor_emb, positive_emb)
                    neg_sim = F.cosine_similarity(anchor_emb, negative_emb)
                    
                    loss = F.relu(self.config.margin - pos_sim + neg_sim).mean()
                
                total_loss += loss.item()
                total_pos_sim += pos_sim.mean().item()
                total_neg_sim += neg_sim.mean().item()
                num_batches += 1
        
        return {
            'loss': total_loss / num_batches,
            'pos_sim': total_pos_sim / num_batches,
            'neg_sim': total_neg_sim / num_batches
        }
    
    def _debug_batch(self, batch: Dict):
        """Debug first batch"""
        self.logger.info("\n🔍 DEBUG: FIRST BATCH")
        self.logger.info("-"*40)
        
        for key, value in batch.items():
            self.logger.info(f"{key}: shape={value.shape}, dtype={value.dtype}")
        
        # Decode first sample
        anchor_ids = batch['anchor_input_ids'][0].cpu().tolist()
        self.logger.info(f"\nFirst anchor decoded: {self.tokenizer.decode(anchor_ids)[:100]}...")
        
        # Test forward pass
        with torch.no_grad():
            emb = self.model(
                batch['anchor_input_ids'][:1],
                batch['anchor_attention_mask'][:1]
            )
            self.logger.info(f"Embedding shape: {emb.shape}")
            self.logger.info(f"Embedding stats: mean={emb.mean().item():.4f}, std={emb.std().item():.4f}")
    
    def _log_epoch(self, epoch: int, train: Dict, val: Optional[Dict], lr: float):
        """Log epoch results"""
        msg = (
            f"Epoch {epoch + 1}: "
            f"Train Loss={train['loss']:.4f}, "
            f"Train Margin={train['pos_sim'] - train['neg_sim']:.3f}"
        )
        if val is not None:
            msg += (
                f", Val Loss={val['loss']:.4f}, "
                f"Val Margin={val['pos_sim'] - val['neg_sim']:.3f}"
            )
        msg += f", LR={lr:.2e}"
        self.logger.info(msg)
    
    def _save_merged_model(self):
        """Merge best LoRA adapters into the base model and save full weights.

        The merged model is completely self-contained: no HuggingFace or PEFT
        dependency at inference time.  Just use AutoModel.from_pretrained on
        the merged directory.
        """
        best_lora_dir = os.path.join(self.config.output_dir, 'best')
        merged_dir = os.path.join(self.config.output_dir, 'merged')

        if not os.path.isdir(best_lora_dir):
            self.logger.warning(
                "No 'best' checkpoint found — skipping merged model save."
            )
            return

        self.logger.info("\n" + "="*60)
        self.logger.info("Merging LoRA adapters into base model...")
        self.logger.info("="*60)

        # Load a fresh base model from local cache (no internet required after
        # the initial training download).
        base_model = AutoModel.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16 if self.config.use_fp16 else torch.float32,
            trust_remote_code=True
        )

        # Load the best LoRA weights on top
        peft_model = PeftModel.from_pretrained(base_model, best_lora_dir)

        # Fuse LoRA into base weights and drop the adapter scaffolding
        merged_model = peft_model.merge_and_unload()

        # Save full model weights + tokenizer
        os.makedirs(merged_dir, exist_ok=True)
        merged_model.save_pretrained(merged_dir)
        self.tokenizer.save_pretrained(merged_dir)

        # Copy training metadata alongside
        best_meta = os.path.join(best_lora_dir, 'training_metadata.json')
        if os.path.exists(best_meta):
            import shutil
            shutil.copy2(best_meta, os.path.join(merged_dir, 'training_metadata.json'))

        self.logger.info(f"Merged model saved to: {merged_dir}")
        self.logger.info("Inference usage:")
        self.logger.info(f"  model = AutoModel.from_pretrained('{merged_dir}', trust_remote_code=True)")
        self.logger.info(f"  tokenizer = AutoTokenizer.from_pretrained('{merged_dir}')")
        self.logger.info("="*60)

    def _save_checkpoint(self, name: str, epoch: int):
        """Save model checkpoint"""
        checkpoint_dir = os.path.join(self.config.output_dir, name)
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save LoRA weights
        self.model.model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)
        
        # Save config and metrics
        metadata = {
            'epoch': epoch + 1,
            'train_loss': self.history['train_loss'][-1] if self.history['train_loss'] else None,
            'val_loss': self.history['val_loss'][-1] if self.history['val_loss'] else None,
            'best_loss': self.best_loss,
            'early_stopping_metric': 'val_loss' if self.has_val else 'train_loss',
            'config': vars(self.config)
        }
        
        with open(os.path.join(checkpoint_dir, 'training_metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        self.logger.info(f"Saved checkpoint: {checkpoint_dir}")
    
    def _plot_training_curves(self, epoch: int, final: bool = False):
        """Plot and save training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        epochs_range = range(1, len(self.history['train_loss']) + 1)
        
        has_val = len(self.history['val_loss']) > 0
        
        # Loss
        ax1 = axes[0, 0]
        ax1.plot(epochs_range, self.history['train_loss'], 'b-', label='Train Loss', marker='o')
        if has_val:
            ax1.plot(epochs_range, self.history['val_loss'], 'r-', label='Val Loss', marker='s')
        ax1.axhline(y=self.best_loss, color='g', linestyle='--',
                    label=f"Best {'Val' if has_val else 'Train'}: {self.best_loss:.4f}")
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss' + (' & Validation Loss' if has_val else ''))
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Similarities
        ax2 = axes[0, 1]
        ax2.plot(epochs_range, self.history['train_pos_sim'], 'b-', label='Train Pos Sim', marker='o')
        ax2.plot(epochs_range, self.history['train_neg_sim'], 'b--', label='Train Neg Sim', marker='o')
        if has_val:
            ax2.plot(epochs_range, self.history['val_pos_sim'], 'r-', label='Val Pos Sim', marker='s')
            ax2.plot(epochs_range, self.history['val_neg_sim'], 'r--', label='Val Neg Sim', marker='s')
        ax2.axhline(y=self.config.margin, color='g', linestyle=':', label=f'Target Margin: {self.config.margin}')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Cosine Similarity')
        ax2.set_title('Positive & Negative Similarities')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Margin (pos - neg)
        ax3 = axes[1, 0]
        train_margin = [p - n for p, n in zip(self.history['train_pos_sim'], self.history['train_neg_sim'])]
        ax3.plot(epochs_range, train_margin, 'b-', label='Train Margin', marker='o')
        if has_val:
            val_margin = [p - n for p, n in zip(self.history['val_pos_sim'], self.history['val_neg_sim'])]
            ax3.plot(epochs_range, val_margin, 'r-', label='Val Margin', marker='s')
        ax3.axhline(y=self.config.margin, color='g', linestyle='--', label=f'Target: {self.config.margin}')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Margin (Pos - Neg)')
        ax3.set_title('Actual Margin vs Target')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Learning rate
        ax4 = axes[1, 1]
        ax4.plot(epochs_range, self.history['learning_rates'], 'g-', marker='o')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Learning Rate')
        ax4.set_title('Learning Rate Schedule')
        ax4.set_yscale('log')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(f'Training Progress - Epoch {epoch}', fontsize=14)
        plt.tight_layout()
        
        # Save
        suffix = 'final' if final else f'epoch_{epoch}'
        plot_path = os.path.join(self.config.output_dir, f'training_curves_{suffix}.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Saved training curves: {plot_path}")
    
    def _save_training_history(self):
        """Save training history to JSON"""
        history_path = os.path.join(self.config.output_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        self.logger.info(f"Saved training history: {history_path}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Train embedding model with LoRA')
    
    # Data
    parser.add_argument('--train-file', required=True, help='Training triplets JSONL file')
    parser.add_argument('--val-file', default=None, help='Validation triplets JSONL file (optional; if omitted, train loss is used for early stopping)')
    parser.add_argument('--output-dir', default='./trained_model', help='Output directory')
    
    # Training
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--margin', type=float, default=0.3, help='Triplet margin')
    
    # LoRA
    parser.add_argument('--lora-rank', type=int, default=16, help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=32, help='LoRA alpha')
    parser.add_argument('--lora-dropout', type=float, default=0.1, help='LoRA dropout')
    
    # Early stopping
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience')
    
    # Options
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--no-fp16', action='store_true', help='Disable FP16')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(args.output_dir, 'training.log') 
                              if os.path.exists(args.output_dir) 
                              else 'training.log')
        ]
    )
    
    # Create config
    config = TrainingConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        margin=args.margin,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        patience=args.patience,
        output_dir=args.output_dir,
        debug_mode=args.debug,
        use_fp16=not args.no_fp16
    )
    
    # Log config
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("Embedding Model Training")
    logger.info("="*60)
    logger.info(f"Model: {config.model_name}")
    logger.info(f"Train file: {args.train_file}")
    logger.info(f"Val file: {args.val_file if args.val_file else 'None (using train loss for early stopping)'}")
    logger.info(f"Output: {config.output_dir}")
    logger.info(f"Batch size: {config.batch_size}")
    logger.info(f"Epochs: {config.num_epochs}")
    logger.info(f"Learning rate: {config.learning_rate}")
    logger.info(f"Margin: {config.margin}")
    logger.info(f"LoRA rank: {config.lora_rank}")
    logger.info(f"Patience: {config.patience}")
    logger.info(f"Debug mode: {config.debug_mode}")
    
    # Create and run trainer
    trainer = TripletTrainer(config)
    trainer.setup()
    trainer.load_data(args.train_file, args.val_file if args.val_file else None)
    trainer.train()


if __name__ == "__main__":
    main()

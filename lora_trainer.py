"""
LoRA Fine-tuning for BioClinical-ModernBERT-large
Enhanced with evidence-aware training and adaptive strategies
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

# PEFT imports for LoRA
try:
    from peft import (
        LoraConfig, 
        get_peft_model, 
        TaskType, 
        PeftModel
    )
except ImportError:
    raise ImportError("Please install PEFT: pip install peft")

from config import CONFIG


@dataclass
class ModernBERTLoRAConfig:
    """Enhanced LoRA configuration for ModernBERT with evidence-aware training"""
    model_name: str = CONFIG.EMBEDDING_MODEL
    
    # LoRA parameters optimized for ModernBERT architecture
    lora_r: int = 24  # Higher rank for ModernBERT's complex attention patterns
    lora_alpha: int = 48  # Alpha = 2 * r is a good starting point
    lora_dropout: float = 0.1
    target_modules: list = None  # Will auto-detect ModernBERT modules
    
    # Training parameters adjusted for small dataset
    learning_rate: float = 5e-5  # Lower LR for stability
    batch_size: int = 12  # Balanced for T4 GPU
    gradient_accumulation_steps: int = 3  # Effective batch = 36
    num_epochs: int = 25  # More epochs since we have few parameters
    warmup_ratio: float = 0.1
    
    # ModernBERT can handle longer sequences efficiently
    max_length: int = 384  # Increased from 256, ModernBERT handles this well
    
    # Loss parameters
    margin: float = 0.3  # Triplet loss margin
    temperature: float = 0.05  # InfoNCE temperature
    use_multiple_negatives: bool = True
    window_type_weight: float = 0.05
    
    # Evidence-aware training parameters (NEW)
    evidence_consistency_weight: float = 0.1  # Weight for evidence consistency
    adaptive_margins: bool = True  # Use different margins for different difficulties
    validate_evidence_consistency: bool = True  # Check evidence_id matching
    log_triplet_types: bool = True  # Track triplet difficulty distribution
    
    # Curriculum learning (NEW)
    use_curriculum: bool = False  # Enable curriculum learning
    curriculum_stages: list = None  # Will be set if curriculum enabled
    
    # Training optimizations
    mixed_precision: bool = True
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    adam_epsilon: float = 1e-6
    
    # Checkpointing
    eval_every_n_steps: int = 100
    save_every_n_epochs: int = 2
    output_dir: str = "./lora_modernbert"
    
    # Early stopping
    early_stopping_patience: int = 5  # Stop if no improvement for N epochs
    early_stopping_min_delta: float = 0.0001  # Minimum improvement threshold
    
    # ModernBERT specific
    trust_remote_code: bool = True  # Required for custom ModernBERT implementation


class TripletDataset(Dataset):
    """Enhanced dataset for triplet training with metadata support"""
    
    def __init__(self, triplet_file: str, max_length: int = 384, 
                 validate_evidence: bool = True):
        self.triplets = []
        self.max_length = max_length
        self.validate_evidence = validate_evidence
        
        # Statistics
        self.stats = defaultdict(int)
        
        with open(triplet_file, 'r') as f:
            for line in f:
                if line.strip():
                    triplet = json.loads(line)
                    
                    # Validate evidence consistency if enabled
                    if validate_evidence:
                        anchor_eid = triplet['anchor'].get('evidence_id', '')
                        positive_eid = triplet['positive'].get('evidence_id', '')
                        
                        if anchor_eid and positive_eid and anchor_eid != positive_eid:
                            logging.warning(f"Evidence mismatch: {anchor_eid} != {positive_eid}")
                            self.stats['evidence_mismatches'] += 1
                            continue  # Skip this triplet
                    
                    self.triplets.append(triplet)
                    
                    # Track triplet types
                    triplet_type = triplet.get('triplet_type', 'unknown')
                    self.stats[f'type_{triplet_type}'] += 1
        
        logging.info(f"Loaded {len(self.triplets)} triplets from {triplet_file}")
        
        # Log statistics
        if self.stats:
            logging.info("Triplet statistics:")
            for key, value in sorted(self.stats.items()):
                logging.info(f"  {key}: {value}")
    
    def __len__(self):
        return len(self.triplets)
    
    def __getitem__(self, idx):
        triplet = self.triplets[idx]
        return {
            'anchor': triplet['anchor'],
            'positive': triplet['positive'],
            'negative': triplet['negative'],
            'triplet_type': triplet.get('triplet_type', 'unknown')
        }


class ModernBERTContrastiveLoss(nn.Module):
    """Enhanced contrastive loss with evidence awareness and adaptive margins"""
    
    def __init__(self, margin: float = 0.3, temperature: float = 0.05,
                 use_multiple_negatives: bool = True, 
                 window_type_weight: float = 0.05,
                 evidence_consistency_weight: float = 0.1,
                 adaptive_margins: bool = True):
        super().__init__()
        self.margin = margin
        self.temperature = max(temperature, 0.01)  # Prevent too small values
        self.use_multiple_negatives = use_multiple_negatives
        self.window_type_weight = window_type_weight
        self.evidence_consistency_weight = evidence_consistency_weight
        self.adaptive_margins = adaptive_margins
        
        # Margin values for different difficulties
        self.margin_map = {
            'easy': 0.5,
            'medium': 0.3,
            'hard': 0.2,
            'cross_window': 0.15,
            'unknown': 0.3
        }
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, 
                negative: torch.Tensor, metadata: Optional[Dict] = None) -> Dict:
        
        # L2 normalize embeddings for cosine similarity
        anchor = F.normalize(anchor, p=2, dim=1)
        positive = F.normalize(positive, p=2, dim=1)
        negative = F.normalize(negative, p=2, dim=1)
        
        batch_size = anchor.size(0)
        device = anchor.device
        
        # Get adaptive margins if enabled
        if self.adaptive_margins and metadata and 'triplet_type' in metadata:
            margins = self._get_adaptive_margins(metadata['triplet_type'], device)
        else:
            margins = torch.full((batch_size,), self.margin, device=device)
        
        # Standard triplet loss with adaptive margins
        pos_sim = F.cosine_similarity(anchor, positive)
        neg_sim = F.cosine_similarity(anchor, negative)
        
        # Use per-sample margins
        triplet_loss = F.relu(margins - pos_sim + neg_sim + 1e-8)
        
        losses = {'triplet': triplet_loss.mean()}
        
        # InfoNCE loss with in-batch negatives
        if self.use_multiple_negatives and batch_size > 1:
            # Compute similarities with temperature scaling
            pos_sim_scaled = (anchor * positive).sum(dim=1) / self.temperature
            
            # All negative similarities (including in-batch)
            neg_sims_scaled = torch.mm(anchor, negative.t()) / self.temperature
            
            # Concatenate positive and negative similarities
            logits = torch.cat([pos_sim_scaled.unsqueeze(1), neg_sims_scaled], dim=1)
            
            # Labels (positive is always at index 0)
            labels = torch.zeros(batch_size, dtype=torch.long, device=device)
            
            # InfoNCE loss with label smoothing for robustness
            infonce_loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
            
            losses['infonce'] = infonce_loss
            
            # Weighted combination
            losses['total'] = 0.6 * losses['triplet'] + 0.4 * infonce_loss
        else:
            losses['total'] = losses['triplet']
        
        # Window type penalty (if metadata provided)
        if metadata and self.window_type_weight > 0 and 'anchor_window_type' in metadata:
            window_penalty = self._calculate_window_penalty(metadata)
            if window_penalty is not None:
                losses['window_penalty'] = window_penalty.mean()
                losses['total'] = losses['total'] + self.window_type_weight * window_penalty.mean()
        
        # Evidence consistency bonus (NEW)
        if metadata and self.evidence_consistency_weight > 0 and 'anchor_evidence_id' in metadata:
            evidence_bonus = self._calculate_evidence_bonus(metadata, device)
            if evidence_bonus is not None:
                losses['evidence_bonus'] = evidence_bonus.mean()
                losses['total'] = losses['total'] - self.evidence_consistency_weight * evidence_bonus.mean()
        
        # Track additional metrics
        if metadata:
            losses['pos_sim_mean'] = pos_sim.mean()
            losses['neg_sim_mean'] = neg_sim.mean()
            losses['margin_mean'] = margins.mean()
        
        return losses
    
    def _get_adaptive_margins(self, triplet_types: List[str], device: torch.device) -> torch.Tensor:
        """Get adaptive margins based on triplet difficulty"""
        margins = []
        for triplet_type in triplet_types:
            margin = self.margin_map.get(triplet_type, self.margin)
            margins.append(margin)
        
        return torch.tensor(margins, device=device, dtype=torch.float32)
    
    def _calculate_window_penalty(self, metadata: Dict) -> Optional[torch.Tensor]:
        """Penalty for window type mismatches"""
        if not metadata or 'anchor_window_type' not in metadata:
            return None
        
        batch_size = len(metadata['anchor_window_type'])
        penalties = []
        
        for i in range(batch_size):
            penalty = 0.0
            # Penalize if positive has different window type but negative has same
            if (metadata['anchor_window_type'][i] != metadata['positive_window_type'][i] and
                metadata['anchor_window_type'][i] == metadata['negative_window_type'][i]):
                penalty = 0.5
            penalties.append(penalty)
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        return torch.tensor(penalties, device=device, dtype=torch.float32)
    
    def _calculate_evidence_bonus(self, metadata: Dict, device: torch.device) -> Optional[torch.Tensor]:
        """Bonus for evidence consistency"""
        if not metadata or 'anchor_evidence_id' not in metadata:
            return None
        
        batch_size = len(metadata['anchor_evidence_id'])
        bonuses = []
        
        for i in range(batch_size):
            anchor_eid = metadata['anchor_evidence_id'][i]
            positive_eid = metadata['positive_evidence_id'][i]
            negative_eid = metadata['negative_evidence_id'][i]
            
            bonus = 0.0
            
            # Reward if anchor and positive share evidence_id
            if anchor_eid and positive_eid and anchor_eid == positive_eid:
                bonus += 1.0
            
            # Extra reward if negative has different evidence_id
            if anchor_eid and negative_eid and anchor_eid != negative_eid:
                bonus += 0.5
            
            bonuses.append(bonus)
        
        return torch.tensor(bonuses, device=device, dtype=torch.float32)


class CurriculumScheduler:
    """Manage curriculum learning stages"""
    
    def __init__(self, total_epochs: int, stages: Optional[List[Dict]] = None):
        self.total_epochs = total_epochs
        self.current_epoch = 0
        
        # Default curriculum stages
        self.stages = stages or [
            {'epochs': 0.3, 'difficulty': 'easy', 'description': 'Easy triplets only'},
            {'epochs': 0.5, 'difficulty': 'medium', 'description': 'Easy + Medium triplets'},
            {'epochs': 0.7, 'difficulty': 'hard', 'description': 'All except cross-window'},
            {'epochs': 1.0, 'difficulty': 'all', 'description': 'All triplet types'}
        ]
    
    def get_stage(self, epoch: int) -> Dict:
        """Get current curriculum stage"""
        progress = epoch / self.total_epochs
        
        for stage in self.stages:
            if progress <= stage['epochs']:
                return stage
        
        return self.stages[-1]
    
    def filter_triplets_by_stage(self, triplets: List, stage: Dict) -> List:
        """Filter triplets based on curriculum stage"""
        difficulty = stage['difficulty']
        
        if difficulty == 'all':
            return triplets
        
        filtered = []
        allowed_types = {'easy'}
        
        if difficulty in ['medium', 'hard']:
            allowed_types.add('medium')
        if difficulty == 'hard':
            allowed_types.add('hard')
        
        for triplet in triplets:
            if triplet.get('triplet_type', 'unknown') in allowed_types:
                filtered.append(triplet)
        
        return filtered


class ModernBERTLoRATrainer:
    """Enhanced LoRA trainer with evidence-aware training"""
    
    def __init__(self, config: ModernBERTLoRAConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logging.getLogger(__name__)
        
        # Training statistics
        self.training_stats = defaultdict(list)
        
        # GPU information
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            self.logger.info(f"GPU: {gpu_name} with {gpu_memory:.1f}GB memory")
            
            # Set memory fraction to avoid OOM
            torch.cuda.set_per_process_memory_fraction(0.95)
        
        # Load tokenizer
        self.logger.info(f"Loading tokenizer: {config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            trust_remote_code=config.trust_remote_code
        )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Setup model with LoRA
        self.logger.info("Setting up ModernBERT with LoRA adapters...")
        self.model = self._setup_lora_model()
        
        # Setup optimizer (only LoRA parameters)
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),
            eps=config.adam_epsilon
        )
        
        # Loss function with enhancements
        self.criterion = ModernBERTContrastiveLoss(
            margin=config.margin,
            temperature=config.temperature,
            use_multiple_negatives=config.use_multiple_negatives,
            window_type_weight=config.window_type_weight,
            evidence_consistency_weight=config.evidence_consistency_weight,
            adaptive_margins=config.adaptive_margins
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler() if config.mixed_precision else None
        
        # Curriculum scheduler if enabled
        self.curriculum = CurriculumScheduler(config.num_epochs) if config.use_curriculum else None
        
        # Log configuration
        self._log_configuration()
    
    def _log_configuration(self):
        """Log detailed configuration"""
        self.logger.info(f"\n{'='*50}")
        self.logger.info("Enhanced ModernBERT LoRA Configuration:")
        self.logger.info(f"  LoRA rank (r): {self.config.lora_r}")
        self.logger.info(f"  LoRA alpha: {self.config.lora_alpha}")
        self.logger.info(f"  Dropout: {self.config.lora_dropout}")
        self.logger.info(f"  Learning rate: {self.config.learning_rate}")
        self.logger.info(f"  Batch size: {self.config.batch_size}")
        self.logger.info(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
        self.logger.info(f"  Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        self.logger.info(f"  Max sequence length: {self.config.max_length}")
        self.logger.info(f"  Epochs: {self.config.num_epochs}")
        
        self.logger.info("\nEvidence-Aware Features:")
        self.logger.info(f"  Evidence consistency weight: {self.config.evidence_consistency_weight}")
        self.logger.info(f"  Adaptive margins: {self.config.adaptive_margins}")
        self.logger.info(f"  Validate evidence: {self.config.validate_evidence_consistency}")
        self.logger.info(f"  Curriculum learning: {self.config.use_curriculum}")
        self.logger.info(f"{'='*50}\n")
    
    def _setup_lora_model(self):
        """Setup ModernBERT model with LoRA adapters"""
        
        # Load base ModernBERT model
        self.logger.info(f"Loading base model: {self.config.model_name}")
        base_model = AutoModel.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float32,  # Load in FP32 for stability
            trust_remote_code=self.config.trust_remote_code
        )
        
        # Find target modules specific to ModernBERT
        target_modules = self._find_modernbert_target_modules(base_model)
        
        # Create LoRA configuration
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",  # Don't train biases
            task_type=TaskType.FEATURE_EXTRACTION,
            inference_mode=False
        )
        
        # Apply LoRA to model
        self.logger.info("Applying LoRA adapters to model...")
        model = get_peft_model(base_model, lora_config)
        
        # Move to device
        model.to(self.device)
        
        # Print trainable parameters info
        self._print_trainable_parameters(model)
        
        return model
    
    def _find_modernbert_target_modules(self, model):
        """Find target modules specific to ModernBERT architecture"""
        target_modules = set()
        linear_modules = []
        
        # First, collect all Linear module names to understand structure
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                linear_modules.append(name)
        
        # Log some examples to understand naming convention
        if linear_modules:
            self.logger.info(f"Sample Linear modules in model: {linear_modules[:5]}")
        
        # ModernBERT typically uses these patterns
        modernbert_patterns = [
            'Wqkv',      # Combined QKV projection (ModernBERT specific)
            'out_proj',  # Output projection
            'Wi',        # MLP input
            'Wo',        # MLP output
            'q_proj',    # Query projection (if separate)
            'k_proj',    # Key projection (if separate)
            'v_proj',    # Value projection (if separate)
            'dense',     # Dense layers
            'query',     # Alternative query name
            'key',       # Alternative key name
            'value',     # Alternative value name
        ]
        
        # Find actual module names
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                # Get the last component of the module name
                parts = name.split('.')
                if parts:
                    module_name = parts[-1]
                    
                    # Check if this module matches our patterns
                    for pattern in modernbert_patterns:
                        if pattern.lower() in module_name.lower():
                            target_modules.add(module_name)
                            break
                    
                    # Also check for attention and MLP patterns
                    if any(key in name.lower() for key in ['attention', 'mlp', 'self_attn']):
                        if module_name not in ['', 'weight', 'bias'] and len(module_name) > 1:
                            target_modules.add(module_name)
        
        # Convert to list
        target_modules = list(target_modules)
        
        # If no modules found, use conservative defaults
        if not target_modules:
            self.logger.warning("Could not auto-detect ModernBERT modules, using defaults")
            # Try common patterns
            target_modules = ['dense', 'query', 'key', 'value', 'output.dense']
        
        self.logger.info(f"Target modules for LoRA: {target_modules}")
        return target_modules
    
    def _print_trainable_parameters(self, model):
        """Print information about trainable parameters"""
        trainable_params = 0
        all_param = 0
        
        for _, param in model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
        
        trainable_percentage = 100 * trainable_params / all_param
        
        self.logger.info(f"\nParameter Statistics:")
        self.logger.info(f"  Total parameters: {all_param:,}")
        self.logger.info(f"  Trainable parameters: {trainable_params:,}")
        self.logger.info(f"  Trainable percentage: {trainable_percentage:.2f}%")
        
        # Log which modules are being trained
        self.logger.info("\nTrainable modules (top 10):")
        param_counts = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                param_counts.append((name, param.numel()))
        
        for name, count in sorted(param_counts, key=lambda x: x[1], reverse=True)[:10]:
            self.logger.info(f"  - {name}: {count:,} params")
    
    def train(self, train_file: str, val_file: str):
        """Main training loop with enhancements"""
        
        # Create datasets with validation
        train_dataset = TripletDataset(
            train_file, 
            self.config.max_length,
            validate_evidence=self.config.validate_evidence_consistency
        )
        val_dataset = TripletDataset(
            val_file, 
            self.config.max_length,
            validate_evidence=self.config.validate_evidence_consistency
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=self._collate_fn,
            persistent_workers=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size * 2,  # Larger batch for validation
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=self._collate_fn,
            persistent_workers=True
        )
        
        # Setup learning rate scheduler
        total_steps = (len(train_loader) * self.config.num_epochs) // self.config.gradient_accumulation_steps
        warmup_steps = int(total_steps * self.config.warmup_ratio)
        
        scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        self.logger.info(f"\nStarting Enhanced LoRA training:")
        self.logger.info(f"  Total training steps: {total_steps}")
        self.logger.info(f"  Warmup steps: {warmup_steps}")
        self.logger.info(f"  Training samples: {len(train_dataset)}")
        self.logger.info(f"  Validation samples: {len(val_dataset)}")
        
        # Training loop
        best_val_loss = float('inf')
        epochs_without_improvement = 0
        global_step = 0
        
        for epoch in range(self.config.num_epochs):
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            
            # Log curriculum stage if enabled
            if self.curriculum:
                stage = self.curriculum.get_stage(epoch)
                self.logger.info(f"Curriculum Stage: {stage['description']}")
            
            self.logger.info(f"{'='*50}")
            
            # Training phase
            train_metrics = self._train_epoch(train_loader, scheduler, epoch, global_step)
            
            # Clear cache before validation
            torch.cuda.empty_cache()
            
            # Validation phase
            val_metrics = self._validate(val_loader)
            
            # Store statistics
            for key, value in train_metrics.items():
                self.training_stats[f'train_{key}'].append(value)
            for key, value in val_metrics.items():
                self.training_stats[f'val_{key}'].append(value)
            
            # Log metrics
            self._log_epoch_metrics(epoch + 1, train_metrics, val_metrics)
            
            # Save best model and early stopping check
            if val_metrics['loss'] < (best_val_loss - self.config.early_stopping_min_delta):
                best_val_loss = val_metrics['loss']
                epochs_without_improvement = 0
                self._save_model("best")
                self.logger.info(f"  ✓ New best model saved (val_loss: {val_metrics['loss']:.4f})")
            else:
                epochs_without_improvement += 1
                self.logger.info(f"  ⚠ No improvement for {epochs_without_improvement} epoch(s)")
                
                # Early stopping check
                if epochs_without_improvement >= self.config.early_stopping_patience:
                    self.logger.info(f"\n{'='*50}")
                    self.logger.info(f"⏹ Early stopping triggered after {epoch + 1} epochs")
                    self.logger.info(f"No improvement for {self.config.early_stopping_patience} consecutive epochs")
                    self.logger.info(f"Best validation loss: {best_val_loss:.4f}")
                    self.logger.info(f"{'='*50}")
                    break
            
            # Periodic checkpoint
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self._save_model(f"epoch_{epoch + 1}")
                self.logger.info(f"  ✓ Checkpoint saved for epoch {epoch + 1}")
            
            global_step += len(train_loader) // self.config.gradient_accumulation_steps
        
        # Save final model
        self._save_model("final")
        
        # Save training statistics
        self._save_training_stats()
        
        self.logger.info(f"\n{'='*50}")
        self.logger.info("✅ Enhanced LoRA Training Complete!")
        self.logger.info(f"Best validation loss: {best_val_loss:.4f}")
        self.logger.info(f"Model saved to: {self.config.output_dir}")
        self.logger.info(f"{'='*50}")
    
    def _train_epoch(self, train_loader, scheduler, epoch, global_step):
        """Enhanced training for one epoch"""
        self.model.train()
        
        total_loss = 0
        total_triplet_loss = 0
        total_infonce_loss = 0
        total_evidence_bonus = 0
        num_batches = 0
        num_skipped = 0
        
        # Track triplet types seen
        triplet_type_counts = defaultdict(int)
        
        progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(progress_bar):
            try:
                # Move batch to device
                batch = self._move_to_device(batch)
                
                # Track triplet types
                if 'triplet_types' in batch:
                    for t in batch['triplet_types']:
                        triplet_type_counts[t] += 1
                
                # Forward pass with mixed precision
                with torch.cuda.amp.autocast(enabled=self.config.mixed_precision):
                    # Get embeddings
                    anchor_emb = self._get_embeddings(batch['anchor_ids'], batch['anchor_mask'])
                    positive_emb = self._get_embeddings(batch['positive_ids'], batch['positive_mask'])
                    negative_emb = self._get_embeddings(batch['negative_ids'], batch['negative_mask'])
                    
                    # Calculate losses with metadata
                    losses = self.criterion(anchor_emb, positive_emb, negative_emb, batch.get('metadata'))
                    loss = losses['total'] / self.config.gradient_accumulation_steps
                
                # Check for NaN/Inf
                if torch.isnan(loss) or torch.isinf(loss):
                    self.logger.warning(f"NaN/Inf loss detected at batch {batch_idx}, skipping")
                    num_skipped += 1
                    continue
                
                # Backward pass
                if self.config.mixed_precision and self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                
                # Gradient accumulation and optimizer step
                if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                    if self.config.mixed_precision and self.scaler:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 
                            self.config.max_grad_norm
                        )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 
                            self.config.max_grad_norm
                        )
                        self.optimizer.step()
                    
                    scheduler.step()
                    self.optimizer.zero_grad()
                    
                    # Periodic memory cleanup
                    if (batch_idx + 1) % 50 == 0:
                        torch.cuda.empty_cache()
                
                # Track metrics
                total_loss += losses['total'].item()
                total_triplet_loss += losses.get('triplet', torch.tensor(0)).item()
                if 'infonce' in losses:
                    total_infonce_loss += losses['infonce'].item()
                if 'evidence_bonus' in losses:
                    total_evidence_bonus += losses['evidence_bonus'].item()
                num_batches += 1
                
                # Update progress bar
                postfix = {
                    'loss': f"{losses['total'].item():.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.2e}",
                }
                if 'pos_sim_mean' in losses:
                    postfix['pos_sim'] = f"{losses['pos_sim_mean'].item():.3f}"
                    postfix['neg_sim'] = f"{losses['neg_sim_mean'].item():.3f}"
                
                progress_bar.set_postfix(postfix)
                
                # Periodic logging
                if (global_step + batch_idx) % self.config.eval_every_n_steps == 0 and batch_idx > 0:
                    avg_loss = total_loss / num_batches
                    self.logger.info(
                        f"  Step {global_step + batch_idx}: avg_loss = {avg_loss:.4f}"
                    )
                    
            except RuntimeError as e:
                if "out of memory" in str(e):
                    self.logger.warning(f"OOM at batch {batch_idx}, clearing cache and skipping")
                    torch.cuda.empty_cache()
                    num_skipped += 1
                    continue
                else:
                    raise e
        
        if num_skipped > 0:
            self.logger.warning(f"Skipped {num_skipped} batches due to errors")
        
        # Log triplet type distribution
        if triplet_type_counts and self.config.log_triplet_types:
            self.logger.info("Triplet types seen this epoch:")
            for t, count in sorted(triplet_type_counts.items()):
                self.logger.info(f"  {t}: {count}")
        
        metrics = {
            'loss': total_loss / max(num_batches, 1),
            'triplet_loss': total_triplet_loss / max(num_batches, 1),
            'infonce_loss': total_infonce_loss / max(num_batches, 1) if total_infonce_loss > 0 else 0,
            'evidence_bonus': total_evidence_bonus / max(num_batches, 1) if total_evidence_bonus > 0 else 0,
        }
        
        return metrics
    
    def _validate(self, val_loader):
        """Enhanced validation loop"""
        self.model.eval()
        total_loss = 0
        total_pos_sim = 0
        total_neg_sim = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                batch = self._move_to_device(batch)
                
                with torch.cuda.amp.autocast(enabled=self.config.mixed_precision):
                    # Get embeddings
                    anchor_emb = self._get_embeddings(batch['anchor_ids'], batch['anchor_mask'])
                    positive_emb = self._get_embeddings(batch['positive_ids'], batch['positive_mask'])
                    negative_emb = self._get_embeddings(batch['negative_ids'], batch['negative_mask'])
                    
                    # Calculate loss
                    losses = self.criterion(anchor_emb, positive_emb, negative_emb, batch.get('metadata'))
                
                if not (torch.isnan(losses['total']) or torch.isinf(losses['total'])):
                    total_loss += losses['total'].item()
                    if 'pos_sim_mean' in losses:
                        total_pos_sim += losses['pos_sim_mean'].item()
                        total_neg_sim += losses['neg_sim_mean'].item()
                    num_batches += 1
        
        metrics = {
            'loss': total_loss / max(num_batches, 1),
            'pos_sim': total_pos_sim / max(num_batches, 1),
            'neg_sim': total_neg_sim / max(num_batches, 1),
        }
        
        return metrics
    
    def _get_embeddings(self, input_ids, attention_mask):
        """Get embeddings using mean pooling (optimal for ModernBERT)"""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Mean pooling over sequence length
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        # Sum masked embeddings
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        
        # Clamp to avoid division by zero
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        
        # Calculate mean
        embeddings = sum_embeddings / sum_mask
        
        return embeddings
    
    def _move_to_device(self, batch):
        """Move batch tensors to device"""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
    
    def _collate_fn(self, batch):
        """Enhanced collate function with metadata extraction"""
        anchors = [item['anchor'] for item in batch]
        positives = [item['positive'] for item in batch]
        negatives = [item['negative'] for item in batch]
        triplet_types = [item.get('triplet_type', 'unknown') for item in batch]
        
        # Extract texts
        anchor_texts = [a['text'] for a in anchors]
        positive_texts = [p['text'] for p in positives]
        negative_texts = [n['text'] for n in negatives]
        
        # Tokenize with ModernBERT's tokenizer
        anchor_tokens = self.tokenizer(
            anchor_texts,
            truncation=True,
            max_length=self.config.max_length,
            padding='longest',  # Important for ModernBERT
            return_tensors='pt',
            return_attention_mask=True
        )
        
        positive_tokens = self.tokenizer(
            positive_texts,
            truncation=True,
            max_length=self.config.max_length,
            padding='longest',
            return_tensors='pt',
            return_attention_mask=True
        )
        
        negative_tokens = self.tokenizer(
            negative_texts,
            truncation=True,
            max_length=self.config.max_length,
            padding='longest',
            return_tensors='pt',
            return_attention_mask=True
        )
        
        # Enhanced metadata extraction
        metadata = {
            'anchor_window_type': [a.get('window_type', 'unknown') for a in anchors],
            'positive_window_type': [p.get('window_type', 'unknown') for p in positives],
            'negative_window_type': [n.get('window_type', 'unknown') for n in negatives],
            'anchor_dx': [a['dx_code'] for a in anchors],
            'positive_dx': [p['dx_code'] for p in positives],
            'negative_dx': [n['dx_code'] for n in negatives],
            'anchor_evidence_id': [a.get('evidence_id', '') for a in anchors],
            'positive_evidence_id': [p.get('evidence_id', '') for p in positives],
            'negative_evidence_id': [n.get('evidence_id', '') for n in negatives],
            'triplet_type': triplet_types
        }
        
        return {
            'anchor_ids': anchor_tokens['input_ids'],
            'anchor_mask': anchor_tokens['attention_mask'],
            'positive_ids': positive_tokens['input_ids'],
            'positive_mask': positive_tokens['attention_mask'],
            'negative_ids': negative_tokens['input_ids'],
            'negative_mask': negative_tokens['attention_mask'],
            'metadata': metadata,
            'triplet_types': triplet_types
        }
    
    def _log_epoch_metrics(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        """Log detailed epoch metrics"""
        self.logger.info(f"\n📊 Epoch {epoch} Results:")
        self.logger.info(f"  Train Loss: {train_metrics['loss']:.4f}")
        if 'triplet_loss' in train_metrics:
            self.logger.info(f"  Train Triplet Loss: {train_metrics['triplet_loss']:.4f}")
        if 'infonce_loss' in train_metrics and train_metrics['infonce_loss'] > 0:
            self.logger.info(f"  Train InfoNCE Loss: {train_metrics['infonce_loss']:.4f}")
        if 'evidence_bonus' in train_metrics and train_metrics['evidence_bonus'] > 0:
            self.logger.info(f"  Train Evidence Bonus: {train_metrics['evidence_bonus']:.4f}")
        
        self.logger.info(f"  Val Loss: {val_metrics['loss']:.4f}")
        if 'pos_sim' in val_metrics:
            self.logger.info(f"  Val Pos Similarity: {val_metrics['pos_sim']:.3f}")
            self.logger.info(f"  Val Neg Similarity: {val_metrics['neg_sim']:.3f}")
            margin = val_metrics['pos_sim'] - val_metrics['neg_sim']
            self.logger.info(f"  Val Margin: {margin:.3f}")
    
    def _save_model(self, checkpoint_name):
        """Save LoRA model checkpoint with metadata"""
        output_dir = os.path.join(self.config.output_dir, checkpoint_name)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save LoRA adapters (small file)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save enhanced configuration
        config_dict = {
            'model_name': self.config.model_name,
            'lora_r': self.config.lora_r,
            'lora_alpha': self.config.lora_alpha,
            'lora_dropout': self.config.lora_dropout,
            'learning_rate': self.config.learning_rate,
            'batch_size': self.config.batch_size,
            'gradient_accumulation_steps': self.config.gradient_accumulation_steps,
            'num_epochs': self.config.num_epochs,
            'max_length': self.config.max_length,
            'margin': self.config.margin,
            'temperature': self.config.temperature,
            'evidence_consistency_weight': self.config.evidence_consistency_weight,
            'adaptive_margins': self.config.adaptive_margins,
            'training_stats': dict(self.training_stats) if checkpoint_name == 'final' else {}
        }
        
        with open(os.path.join(output_dir, 'lora_config.json'), 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        self.logger.info(f"  ✓ Saved LoRA checkpoint to {output_dir}")
    
    def _save_training_stats(self):
        """Save training statistics for analysis"""
        stats_file = os.path.join(self.config.output_dir, 'training_stats.json')
        
        with open(stats_file, 'w') as f:
            json.dump(dict(self.training_stats), f, indent=2)
        
        self.logger.info(f"  ✓ Saved training statistics to {stats_file}")
    
    @staticmethod
    def load_for_inference(checkpoint_path: str, base_model_name: str = None):
        """Load LoRA model for inference"""
        from peft import PeftModel
        
        # Load config
        with open(os.path.join(checkpoint_path, 'lora_config.json'), 'r') as f:
            config = json.load(f)
        
        base_model_name = base_model_name or config['model_name']
        
        # Load base model
        base_model = AutoModel.from_pretrained(
            base_model_name,
            trust_remote_code=True
        )
        
        # Load LoRA adapters
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        
        # Merge and unload for faster inference
        model = model.merge_and_unload()
        
        return model


def main():
    """Main entry point"""
    import argparse
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    parser = argparse.ArgumentParser(description='Enhanced LoRA fine-tuning for BioClinical-ModernBERT')
    parser.add_argument('--train-file', required=True, help='Training triplets JSONL file')
    parser.add_argument('--val-file', required=True, help='Validation triplets JSONL file')
    parser.add_argument('--output-dir', default='./lora_modernbert', help='Output directory')
    parser.add_argument('--epochs', type=int, default=25, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=12, help='Batch size per GPU')
    parser.add_argument('--grad-accum', type=int, default=3, help='Gradient accumulation steps')
    parser.add_argument('--learning-rate', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--max-length', type=int, default=384, help='Maximum sequence length')
    parser.add_argument('--lora-r', type=int, default=24, help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=48, help='LoRA alpha scaling')
    parser.add_argument('--margin', type=float, default=0.3, help='Triplet loss margin')
    parser.add_argument('--temperature', type=float, default=0.05, help='InfoNCE temperature')
    parser.add_argument('--evidence-weight', type=float, default=0.1, help='Evidence consistency weight')
    parser.add_argument('--adaptive-margins', action='store_true', help='Use adaptive margins')
    parser.add_argument('--validate-evidence', action='store_true', help='Validate evidence consistency')
    parser.add_argument('--curriculum', action='store_true', help='Use curriculum learning')
    parser.add_argument('--no-mixed-precision', action='store_true', help='Disable mixed precision')
    
    args = parser.parse_args()
    
    # Create configuration
    config = ModernBERTLoRAConfig(
        model_name=CONFIG.EMBEDDING_MODEL,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_epochs=args.epochs,
        max_length=args.max_length,
        margin=args.margin,
        temperature=args.temperature,
        evidence_consistency_weight=args.evidence_weight,
        adaptive_margins=args.adaptive_margins,
        validate_evidence_consistency=args.validate_evidence,
        use_curriculum=args.curriculum,
        output_dir=args.output_dir,
        mixed_precision=not args.no_mixed_precision
    )
    
    logging.info("🚀 Starting Enhanced ModernBERT LoRA Fine-tuning")
    logging.info(f"Model: {config.model_name}")
    logging.info(f"Effective batch size: {config.batch_size * config.gradient_accumulation_steps}")
    
    # Initialize trainer and start training
    trainer = ModernBERTLoRATrainer(config)
    trainer.train(args.train_file, args.val_file)


if __name__ == "__main__":
    main()

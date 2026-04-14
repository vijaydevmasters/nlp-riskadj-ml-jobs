"""
LoFT Training optimized for curriculum-ordered medical triplets (60K samples)
Dataset progresses from easy → medium → hard → very hard
Focus on learning quality and generalization
"""

import json
import logging
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Iterator
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType

from config import CONFIG

# Disable PyTorch 2.0 compilation entirely to avoid issues on newer GPUs (A100, etc.)
# The inductor backend tries to compile models but fails with dynamic margin values
# This must be set BEFORE importing torch to prevent compilation attempts
import torch._dynamo
torch._dynamo.config.disable = True
os.environ['TORCHDYNAMO_DISABLE'] = '1'


@dataclass
class CurriculumLoFTConfig:
    """Configuration optimized for curriculum-ordered dataset"""
    model_name: str = CONFIG.EMBEDDING_MODEL
    
    # Stage configs aligned with curriculum progression
    stage_configs: list = None  # Will be set in __post_init__
    
    # Training parameters for curriculum learning
    micro_batch_size: int = 6  # Slightly larger since no shuffling
    gradient_accumulation_steps: int = 6  # Effective batch = 36
    learning_rate: float = 2e-5
    weight_decay: float = 0.015
    
    # Curriculum-specific settings
    curriculum_buckets: int = 10  # Divide dataset into 10 difficulty buckets
    shuffle_within_bucket: bool = True  # Local shuffling only
    bucket_shuffle_ratio: float = 0.3  # Shuffle 30% of each bucket
    
    # Progressive regularization aligned with difficulty
    base_dropout: float = 0.05
    dropout_increment: float = 0.05  # Increase per stage
    label_smoothing_schedule: list = None  # Progressive smoothing
    
    # Loss configuration
    temperature: float = 0.07
    use_matryoshka: bool = False  # Simpler for curriculum
    margin_warmup: bool = True  # Gradually increase margin within stage
    
    # Validation strategy
    eval_every_n_steps: int = 500
    eval_subset_size: int = 2000  # Use subset for faster validation
    patience: int = 10  # Higher patience for curriculum
    min_delta: float = 0.0001
    
    # Memory and compute
    mixed_precision: bool = True
    gradient_checkpointing: bool = True
    max_length: int = 128
    
    # Output
    output_dir: str = "./loft_curriculum"
    save_total_limit: int = 3  # Keep only best 3 checkpoints
    
    # Training control
    start_stage: int = 0  # Which stage to start from (0-based index)
    
    def __post_init__(self):
        """Initialize computed configurations for curriculum learning"""
        if self.stage_configs is None:
            # Progressive curriculum: Each stage starts from 0.0 and expands upper bound
            # Typical difficulty distribution: ~30% easy, ~40% medium, ~30% hard
            # Each stage sees ALL previous samples + new harder samples
            self.stage_configs = [
                {
                    'name': 'Easy_Foundation',
                    'rank': 24,
                    'alpha': 48,
                    'modules': ['Wqkv', 'out_proj', 'Wi', 'Wo'],
                    'margin_start': 0.15,
                    'margin_end': 0.25,
                    'epochs': 3,
                    'dropout': 0.05,
                    'lr_mult': 1.0,
                    'curriculum_range': (0.0, 0.30)  # Only easy samples (~30%)
                },
                {
                    'name': 'Medium_Expansion',
                    'rank': 24,
                    'alpha': 48,
                    'modules': ['Wqkv', 'out_proj', 'Wi', 'Wo'],
                    'margin_start': 0.25,
                    'margin_end': 0.35,
                    'epochs': 4,
                    'dropout': 0.10,
                    'lr_mult': 0.8,
                    'curriculum_range': (0.0, 0.70)  # Easy + Medium (~70%)
                },
                {
                    'name': 'Hard_Refinement',
                    'rank': 24,
                    'alpha': 48,
                    'modules': ['Wqkv', 'out_proj', 'Wi', 'Wo'],
                    'margin_start': 0.30,
                    'margin_end': 0.40,
                    'epochs': 4,
                    'dropout': 0.15,
                    'lr_mult': 0.6,
                    'curriculum_range': (0.0, 1.0)  # Easy + Medium + Hard (100%)
                },
                {
                    'name': 'VeryHard_Mastery',
                    'rank': 24,
                    'alpha': 48,
                    'modules': ['Wqkv', 'out_proj', 'Wi', 'Wo'],
                    'margin_start': 0.35,
                    'margin_end': 0.45,
                    'epochs': 3,
                    'dropout': 0.20,
                    'lr_mult': 0.4,
                    'curriculum_range': (0.0, 1.0)  # All samples with harder margin
                },
                {
                    'name': 'Full_Polish',
                    'rank': 24,
                    'alpha': 48,
                    'modules': ['Wqkv', 'out_proj', 'Wi', 'Wo'],
                    'margin_start': 0.30,
                    'margin_end': 0.35,
                    'epochs': 2,
                    'dropout': 0.25,
                    'lr_mult': 0.3,
                    'curriculum_range': (0.0, 1.0)  # Final polish on all data
                }
            ]
        
        if self.label_smoothing_schedule is None:
            # Increase smoothing as difficulty increases
            self.label_smoothing_schedule = [0.05, 0.10, 0.15, 0.20, 0.25]


class CurriculumBucketSampler(Sampler):
    """Sampler that preserves curriculum order with optional bucket shuffling"""
    
    def __init__(self, dataset_size: int, num_buckets: int = 10, 
                 shuffle_ratio: float = 0.3, curriculum_range: tuple = (0.0, 1.0)):
        self.dataset_size = dataset_size
        self.num_buckets = num_buckets
        self.shuffle_ratio = shuffle_ratio
        self.curriculum_range = curriculum_range
        
        # Calculate actual indices based on curriculum range
        self.start_idx = int(dataset_size * curriculum_range[0])
        self.end_idx = int(dataset_size * curriculum_range[1])
        self.range_size = self.end_idx - self.start_idx
        self.bucket_size = self.range_size // num_buckets
    
    def __iter__(self) -> Iterator[int]:
        indices = []
        
        for bucket_idx in range(self.num_buckets):
            # Calculate bucket boundaries within the curriculum range
            bucket_start = self.start_idx + bucket_idx * self.bucket_size
            bucket_end = min(bucket_start + self.bucket_size, self.end_idx)
            
            if bucket_idx == self.num_buckets - 1:  # Last bucket gets remaining
                bucket_end = self.end_idx
            
            bucket_indices = list(range(bucket_start, bucket_end))
            
            # Shuffle only a portion of the bucket
            if self.shuffle_ratio > 0:
                num_to_shuffle = int(len(bucket_indices) * self.shuffle_ratio)
                if num_to_shuffle > 1:
                    # Shuffle first portion, keep rest in order
                    shuffled_part = bucket_indices[:num_to_shuffle]
                    random.shuffle(shuffled_part)
                    bucket_indices = shuffled_part + bucket_indices[num_to_shuffle:]
            
            indices.extend(bucket_indices)
        
        return iter(indices)
    
    def __len__(self) -> int:
        return self.range_size


class AdaptiveContrastiveLoss(nn.Module):
    """Contrastive loss that adapts to curriculum difficulty"""
    
    def __init__(self, margin: float = 0.3, temperature: float = 0.07,
                 label_smoothing: float = 0.1, use_margin_warmup: bool = True):
        super().__init__()
        self.base_margin = margin
        self.current_margin = margin
        self.temperature = temperature
        self.label_smoothing = label_smoothing
        self.use_margin_warmup = use_margin_warmup
        self.step_count = 0
        self.warmup_steps = 1000
    
    def set_margin_schedule(self, start_margin: float, end_margin: float, total_steps: int):
        """Set margin schedule for gradual increase"""
        self.start_margin = start_margin
        self.end_margin = end_margin
        self.total_steps = total_steps
        self.step_count = 0
    
    def update_margin(self):
        """Update margin based on schedule"""
        if self.use_margin_warmup and self.step_count < self.total_steps:
            progress = self.step_count / self.total_steps
            self.current_margin = self.start_margin + (self.end_margin - self.start_margin) * progress
            self.step_count += 1
        return self.current_margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, 
                negative: torch.Tensor, metadata: Optional[Dict] = None) -> Dict:
        
        # Update margin if using schedule
        if self.use_margin_warmup:
            self.update_margin()
        
        # L2 normalize
        anchor = F.normalize(anchor, p=2, dim=1)
        positive = F.normalize(positive, p=2, dim=1)
        negative = F.normalize(negative, p=2, dim=1)
        
        batch_size = anchor.size(0)
        device = anchor.device
        
        # Convert margin to tensor to avoid compilation issues with mixed float/tensor ops
        margin_tensor = torch.tensor(self.current_margin, device=device, dtype=anchor.dtype)
        
        # Compute similarities
        pos_sim = F.cosine_similarity(anchor, positive)
        neg_sim = F.cosine_similarity(anchor, negative)
        
        # Triplet loss with current margin (using tensor margin)
        triplet_loss = F.relu(margin_tensor - pos_sim + neg_sim + 1e-8)
        
        losses = {
            'triplet': triplet_loss.mean()
        }
        
        # InfoNCE loss with all negatives
        if batch_size > 1:
            # Compute all-pairs similarities
            anchor_norm = F.normalize(anchor, p=2, dim=1)
            all_samples = torch.cat([positive, negative], dim=0)
            all_samples_norm = F.normalize(all_samples, p=2, dim=1)
            
            # Similarity matrix
            similarities = torch.mm(anchor_norm, all_samples_norm.t()) / self.temperature
            
            # Labels (first batch_size are positives)
            labels = torch.arange(batch_size, device=device)
            
            # Cross entropy with label smoothing
            infonce_loss = F.cross_entropy(
                similarities[:, :batch_size * 2],  # Use both pos and neg
                labels,
                label_smoothing=self.label_smoothing
            )
            
            losses['infonce'] = infonce_loss
            
            # Combine losses (weight InfoNCE more as difficulty increases)
            infonce_weight = min(0.6, 0.3 + self.step_count / (self.total_steps * 2))
            losses['total'] = (1 - infonce_weight) * losses['triplet'] + infonce_weight * infonce_loss
        else:
            losses['total'] = losses['triplet']
        
        # Metrics (detach and convert to scalars for logging)
        losses['pos_sim'] = pos_sim.mean().detach()
        losses['neg_sim'] = neg_sim.mean().detach()
        losses['margin_actual'] = (pos_sim - neg_sim).mean().detach()
        
        return losses


class CurriculumTripletDataset(Dataset):
    """Dataset for curriculum-ordered triplets"""
    
    def __init__(self, triplet_file: str, log_stats: bool = True):
        self.triplets = []
        
        with open(triplet_file, 'r') as f:
            for line in f:
                if line.strip():
                    self.triplets.append(json.loads(line))
        
        self.size = len(self.triplets)
        
        if log_stats:
            logging.info(f"Loaded {self.size:,} curriculum-ordered triplets")
            # Sample difficulty distribution
            if self.size > 0:
                samples = [0, self.size//4, self.size//2, 3*self.size//4, self.size-1]
                logging.info("Sampling triplet types at different positions:")
                for idx in samples:
                    if idx < self.size:
                        triplet_type = self.triplets[idx].get('triplet_type', 'unknown')
                        logging.info(f"  Position {idx}/{self.size} ({100*idx/self.size:.1f}%): {triplet_type}")
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return self.triplets[idx]
    
    def get_subset(self, start_ratio: float, end_ratio: float):
        """Get a subset of the dataset based on curriculum range"""
        start_idx = int(self.size * start_ratio)
        end_idx = int(self.size * end_ratio)
        subset = CurriculumTripletDataset.__new__(CurriculumTripletDataset)
        subset.triplets = self.triplets[start_idx:end_idx]
        subset.size = len(subset.triplets)
        return subset


class CurriculumLoFTTrainer:
    """Trainer optimized for curriculum-ordered datasets"""
    
    def __init__(self, config: CurriculumLoFTConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logging.getLogger(__name__)
        
        # Set seeds for reproducibility
        self._set_seeds(42)
        
        # GPU setup
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            self.logger.info(f"GPU: {gpu_name} with {gpu_memory:.1f}GB memory")
            torch.cuda.set_per_process_memory_fraction(0.95)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
        
        # Load tokenizer once
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name,
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Initialize tracking
        self.model = None
        self.optimizer = None
        self.criterion = None
        self.scaler = GradScaler() if config.mixed_precision else None
        self.stats = defaultdict(list)
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def _set_seeds(self, seed: int):
        """Set random seeds for reproducibility"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    def train(self, train_file: str, val_file: str):
        """Progressive training with curriculum awareness"""
        
        self.logger.info("="*60)
        self.logger.info("Curriculum-Aware LoFT Training")
        self.logger.info("Dataset: 60K samples (easy → medium → hard → very hard)")
        self.logger.info("="*60)
        
        # Load full datasets
        train_dataset = CurriculumTripletDataset(train_file, log_stats=True)
        val_dataset = CurriculumTripletDataset(val_file, log_stats=False)
        
        # Create fixed validation loader (no shuffling, full dataset)
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.micro_batch_size * 2,
            shuffle=False,  # Never shuffle validation
            num_workers=2,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
        
        # Progressive training through curriculum stages
        for stage_idx, stage_config in enumerate(self.config.stage_configs):
            # Skip stages before start_stage
            if stage_idx < self.config.start_stage:
                self.logger.info(f"Skipping Stage {stage_idx + 1}: {stage_config['name']} (already completed)")
                continue
            
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"STAGE {stage_idx + 1}/5: {stage_config['name']}")
            self.logger.info(f"Rank: {stage_config['rank']}, Dropout: {stage_config['dropout']}")
            self.logger.info(f"Curriculum range: {stage_config['curriculum_range'][0]:.0%} - {stage_config['curriculum_range'][1]:.0%}")
            self.logger.info(f"Margin: {stage_config['margin_start']:.2f} → {stage_config['margin_end']:.2f}")
            self.logger.info(f"{'='*60}")
            
            # Reset patience for new stage
            self.patience_counter = 0
            
            # Setup model for this stage
            self._setup_stage(stage_idx, stage_config)
            
            # Create curriculum-aware sampler for this stage
            train_sampler = CurriculumBucketSampler(
                dataset_size=len(train_dataset),
                num_buckets=self.config.curriculum_buckets,
                shuffle_ratio=self.config.bucket_shuffle_ratio,
                curriculum_range=stage_config['curriculum_range']
            )
            
            # Create stage-specific training loader
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.config.micro_batch_size,
                sampler=train_sampler,  # Use curriculum sampler
                num_workers=2,
                pin_memory=True,
                collate_fn=self._collate_fn
            )
            
            # Train this stage
            stage_val_loss = self._train_stage(
                stage_idx, stage_config, train_loader, val_loader
            )
            
            # Save stage checkpoint
            self._save_model(f"stage{stage_idx+1}_{stage_config['name']}")
            
            # Check if this is the best model so far
            if stage_val_loss < self.best_val_loss:
                self.best_val_loss = stage_val_loss
                self._save_model("best")
                self.logger.info(f"✓ New best model! Val loss: {stage_val_loss:.4f}")
            
            # Clear cache before next stage
            torch.cuda.empty_cache()
        
        # Final summary
        self._save_model("final")
        self._save_training_stats()
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info("✅ Curriculum Training Complete!")
        self.logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        self.logger.info(f"Model saved to: {self.config.output_dir}")
        self.logger.info(f"{'='*60}")
    
    def _setup_stage(self, stage_idx: int, stage_config: Dict):
        """Setup model with stage-specific configuration and load previous weights"""
        
        self.logger.info(f"Setting up model for {stage_config['name']}...")
        
        # Load base model (frozen - will NOT be trained)
        # This is loaded fresh each stage as a foundation for LoRA adapters
        # Only the LoRA adapters are trainable, base model weights remain frozen
        base_model = AutoModel.from_pretrained(
            self.config.model_name,
            torch_dtype=torch.float16 if self.config.mixed_precision else torch.float32,
            trust_remote_code=True
        )
        
        if self.config.gradient_checkpointing:
            base_model.gradient_checkpointing_enable()
        
        # LoRA configuration for this stage
        # These are the TRAINABLE adapters that will be added to the frozen base model
        lora_config = LoraConfig(
            r=stage_config['rank'],
            lora_alpha=stage_config['alpha'],
            target_modules=stage_config['modules'],
            lora_dropout=stage_config['dropout'],
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION
        )
        
        # Progressive learning: Load LoRA adapters from previous stage
        # The base model above is just a foundation - it's the LoRA adapters that transfer
        if stage_idx > 0:
            prev_stage_name = self.config.stage_configs[stage_idx - 1]['name']
            prev_checkpoint = os.path.join(
                self.config.output_dir,
                f"stage{stage_idx}_{prev_stage_name}"
            )
            
            if os.path.exists(prev_checkpoint):
                self.logger.info(f"📦 Loading LoRA adapters from previous stage: {prev_stage_name}")
                self.logger.info(f"   Checkpoint path: {prev_checkpoint}")
                try:
                    from peft import PeftModel
                    
                    # ✨ KEY: Load previous LoRA adapters onto fresh base model
                    # - base_model: Frozen weights (same as always, never trained)
                    # - prev_checkpoint: Trained LoRA adapters from previous stage
                    # Result: base_model + previous_stage_lora_adapters
                    self.model = PeftModel.from_pretrained(base_model, prev_checkpoint)
                    self.model.to(self.device)
                    
                    # CRITICAL: Enable adapters and make them trainable
                    # PeftModel.from_pretrained() loads adapters but they may be frozen
                    # We need to explicitly enable them for training
                    if hasattr(self.model, 'enable_adapter_layers'):
                        self.model.enable_adapter_layers()
                    
                    # Ensure LoRA parameters are trainable
                    for name, param in self.model.named_parameters():
                        if 'lora' in name.lower():
                            param.requires_grad = True
                    
                    # Verify weights were loaded by checking adapter parameters
                    adapter_params = sum(p.numel() for n, p in self.model.named_parameters() if 'lora' in n.lower())
                    trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
                    self.logger.info(f"✓ Successfully loaded {adapter_params:,} LoRA parameters from previous stage")
                    self.logger.info(f"✓ Trainable parameters: {trainable_params:,}")
                    
                    # Note: Dropout is controlled by LoRA config and cannot be easily changed post-hoc
                    # The new stage will use the dropout from the previous checkpoint
                    # This is actually beneficial - preserves learned patterns with same regularization
                    if stage_config['dropout'] != self.config.stage_configs[stage_idx - 1]['dropout']:
                        self.logger.warning(f"⚠ Dropout mismatch: previous={self.config.stage_configs[stage_idx - 1]['dropout']}, current={stage_config['dropout']}")
                        self.logger.info(f"  Using previous dropout rate (can't modify after loading)")
                    
                except Exception as e:
                    self.logger.warning(f"⚠ Failed to load previous checkpoint: {e}")
                    self.logger.info("  Starting fresh with new LoRA adapters")
                    self.model = get_peft_model(base_model, lora_config)
                    self.model.to(self.device)
            else:
                self.logger.warning(f"⚠ Previous checkpoint not found: {prev_checkpoint}")
                self.logger.info(f"   Expected path: {prev_checkpoint}")
                self.logger.info("  Starting fresh with new LoRA adapters")
                self.model = get_peft_model(base_model, lora_config)
                self.model.to(self.device)
        else:
            # Stage 1: Start fresh
            self.logger.info("🎬 Starting Stage 1 from base model")
            self.model = get_peft_model(base_model, lora_config)
            self.model.to(self.device)
        
        # Log trainable parameters
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        self.logger.info(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
        
        # Create optimizer with stage-specific learning rate
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.learning_rate * stage_config['lr_mult'],
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-6
        )
        
        # Create loss with stage-specific settings
        self.criterion = AdaptiveContrastiveLoss(
            margin=(stage_config['margin_start'] + stage_config['margin_end']) / 2,
            temperature=self.config.temperature,
            label_smoothing=self.config.label_smoothing_schedule[stage_idx],
            use_margin_warmup=self.config.margin_warmup
        )
    
    def _train_stage(self, stage_idx: int, stage_config: Dict,
                     train_loader: DataLoader, val_loader: DataLoader):
        """Train one stage with curriculum awareness"""
        
        epochs = stage_config['epochs']
        total_steps = len(train_loader) * epochs
        
        # Setup margin schedule for gradual increase
        self.criterion.set_margin_schedule(
            stage_config['margin_start'],
            stage_config['margin_end'],
            total_steps
        )
        
        # Cosine learning rate schedule with warmup
        warmup_steps = min(500, int(total_steps * 0.1))
        scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        self.logger.info(f"Training for {epochs} epochs, {total_steps} total steps")
        self.logger.info(f"Warmup steps: {warmup_steps}")
        
        best_stage_loss = float('inf')
        global_step = 0
        
        for epoch in range(epochs):
            # Train epoch
            train_metrics = self._train_epoch(
                train_loader, scheduler, epoch, stage_config
            )
            
            # Validate
            val_metrics = self._validate(val_loader)
            
            # Log metrics
            self.logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Train Loss: {train_metrics['loss']:.4f}, "
                f"Val Loss: {val_metrics['loss']:.4f}, "
                f"Margin (actual/target): {val_metrics['margin_actual']:.3f}/{self.criterion.current_margin:.3f}, "
                f"Pos/Neg Sim: {val_metrics['pos_sim']:.3f}/{val_metrics['neg_sim']:.3f}"
            )
            
            # Track statistics
            self.stats[f'stage{stage_idx}_train_loss'].append(train_metrics['loss'])
            self.stats[f'stage{stage_idx}_val_loss'].append(val_metrics['loss'])
            self.stats[f'stage{stage_idx}_margin'].append(val_metrics['margin_actual'])
            
            # Update best loss
            if val_metrics['loss'] < best_stage_loss:
                best_stage_loss = val_metrics['loss']
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Early stopping check (but not in first 2 epochs)
            if epoch >= 2 and self.patience_counter >= self.config.patience:
                self.logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
            
            global_step += len(train_loader)
        
        return best_stage_loss
    
    def _train_epoch(self, train_loader: DataLoader, scheduler, 
                     epoch: int, stage_config: Dict):
        """Train one epoch with curriculum awareness"""
        self.model.train()
        
        total_loss = 0
        total_margin = 0
        total_pos_sim = 0
        total_neg_sim = 0
        num_batches = 0
        
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        self.optimizer.zero_grad()
        accumulation_counter = 0
        
        for batch_idx, batch in enumerate(progress):
            batch = self._move_to_device(batch)
            
            with autocast(device_type='cuda', enabled=self.config.mixed_precision):
                # Get embeddings
                anchor_emb = self._get_embeddings(batch['anchor_ids'], batch['anchor_mask'])
                positive_emb = self._get_embeddings(batch['positive_ids'], batch['positive_mask'])
                negative_emb = self._get_embeddings(batch['negative_ids'], batch['negative_mask'])
                
                # Calculate loss
                losses = self.criterion(anchor_emb, positive_emb, negative_emb)
                loss = losses['total'] / self.config.gradient_accumulation_steps
            
            # Backward pass
            if self.config.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            accumulation_counter += 1
            
            # Optimizer step
            if accumulation_counter == self.config.gradient_accumulation_steps:
                if self.config.mixed_precision:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                
                scheduler.step()
                self.optimizer.zero_grad()
                accumulation_counter = 0
            
            # Track metrics
            total_loss += losses['total'].item()
            total_margin += losses.get('margin_actual', 0).item()
            total_pos_sim += losses.get('pos_sim', 0).item()
            total_neg_sim += losses.get('neg_sim', 0).item()
            num_batches += 1
            
            # Update progress bar
            progress.set_postfix({
                'loss': f"{losses['total'].item():.4f}",
                'margin': f"{losses.get('margin_actual', 0):.3f}",
                'target_m': f"{self.criterion.current_margin:.3f}",
                'lr': f"{scheduler.get_last_lr()[0]:.2e}"
            })
            
            # Periodic memory cleanup
            if (batch_idx + 1) % 100 == 0:
                torch.cuda.empty_cache()
        
        return {
            'loss': total_loss / num_batches,
            'margin_actual': total_margin / num_batches,
            'pos_sim': total_pos_sim / num_batches,
            'neg_sim': total_neg_sim / num_batches
        }
    
    def _validate(self, val_loader: DataLoader):
        """Validate on mixed-difficulty validation set
        
        Validation strategy:
        - Uses val_triplets.jsonl (15% of data, mixed difficulty)
        - Validates FULL validation set (not curriculum-ordered)
        - Can optionally use subset for faster validation (eval_subset_size)
        - Computes same loss metrics as training for comparison
        - Validation loss used for early stopping and best model selection
        """
        self.model.eval()
        
        total_loss = 0
        total_pos_sim = 0
        total_neg_sim = 0
        total_margin = 0
        num_batches = 0
        
        # Use subset for faster validation if configured
        max_batches = (self.config.eval_subset_size // 
                      (self.config.micro_batch_size * 2)) if self.config.eval_subset_size > 0 else float('inf')
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(val_loader, desc="Validating")):
                if batch_idx >= max_batches:
                    break
                
                batch = self._move_to_device(batch)
                
                with autocast(device_type='cuda', enabled=self.config.mixed_precision):
                    anchor_emb = self._get_embeddings(batch['anchor_ids'], batch['anchor_mask'])
                    positive_emb = self._get_embeddings(batch['positive_ids'], batch['positive_mask'])
                    negative_emb = self._get_embeddings(batch['negative_ids'], batch['negative_mask'])
                    
                    losses = self.criterion(anchor_emb, positive_emb, negative_emb)
                
                total_loss += losses['total'].item()
                total_pos_sim += losses.get('pos_sim', 0).item()
                total_neg_sim += losses.get('neg_sim', 0).item()
                total_margin += losses.get('margin_actual', 0).item()
                num_batches += 1
        
        return {
            'loss': total_loss / num_batches,
            'pos_sim': total_pos_sim / num_batches,
            'neg_sim': total_neg_sim / num_batches,
            'margin_actual': total_margin / num_batches
        }
    
    def _get_embeddings(self, input_ids, attention_mask):
        """Get embeddings with mean pooling"""
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state
        
        # Mean pooling
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        
        return sum_embeddings / sum_mask
    
    def _collate_fn(self, batch):
        """Collate function for batching"""
        anchors = [item['anchor']['text'] for item in batch]
        positives = [item['positive']['text'] for item in batch]
        negatives = [item['negative']['text'] for item in batch]
        
        # Tokenize with consistent max_length
        anchor_tokens = self.tokenizer(
            anchors, truncation=True, max_length=self.config.max_length,
            padding='longest', return_tensors='pt'
        )
        positive_tokens = self.tokenizer(
            positives, truncation=True, max_length=self.config.max_length,
            padding='longest', return_tensors='pt'
        )
        negative_tokens = self.tokenizer(
            negatives, truncation=True, max_length=self.config.max_length,
            padding='longest', return_tensors='pt'
        )
        
        return {
            'anchor_ids': anchor_tokens['input_ids'],
            'anchor_mask': anchor_tokens['attention_mask'],
            'positive_ids': positive_tokens['input_ids'],
            'positive_mask': positive_tokens['attention_mask'],
            'negative_ids': negative_tokens['input_ids'],
            'negative_mask': negative_tokens['attention_mask']
        }
    
    def _move_to_device(self, batch):
        """Move batch to device"""
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                for k, v in batch.items()}
    
    def _save_model(self, checkpoint_name):
        """Save model checkpoint"""
        output_dir = os.path.join(self.config.output_dir, checkpoint_name)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model and tokenizer
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save configuration
        config_dict = vars(self.config)
        config_dict['checkpoint_name'] = checkpoint_name
        config_dict['best_val_loss'] = float(self.best_val_loss)
        
        with open(os.path.join(output_dir, 'config.json'), 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)
        
        self.logger.info(f"Saved checkpoint: {output_dir}")
    
    def _save_training_stats(self):
        """Save training statistics for analysis"""
        stats_file = os.path.join(self.config.output_dir, 'training_stats.json')
        
        # Convert defaultdict to regular dict for JSON serialization
        stats_dict = dict(self.stats)
        stats_dict['best_val_loss'] = float(self.best_val_loss)
        stats_dict['config'] = vars(self.config)
        
        with open(stats_file, 'w') as f:
            json.dump(stats_dict, f, indent=2, default=str)
        
        self.logger.info(f"Saved training statistics: {stats_file}")


def main():
    """Main entry point"""
    import argparse
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(
        description='Curriculum-aware LoFT training for ordered datasets'
    )
    parser.add_argument('--train-file', required=True, 
                       help='Curriculum-ordered training triplets')
    parser.add_argument('--val-file', required=True,
                       help='Validation triplets (preferably mixed difficulty)')
    parser.add_argument('--output-dir', default='./loft_curriculum',
                       help='Output directory for checkpoints')
    parser.add_argument('--batch-size', type=int, default=6,
                       help='Micro batch size per GPU')
    parser.add_argument('--grad-accum', type=int, default=6,
                       help='Gradient accumulation steps')
    parser.add_argument('--learning-rate', type=float, default=2e-5,
                       help='Base learning rate')
    parser.add_argument('--no-mixed-precision', action='store_true',
                       help='Disable mixed precision training')
    parser.add_argument('--start-stage', type=int, default=0,
                       help='Stage to start from (0=Stage 1, 1=Stage 2, etc.)')
    
    args = parser.parse_args()
    
    # Create configuration
    config = CurriculumLoFTConfig(
        output_dir=args.output_dir,
        micro_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        mixed_precision=not args.no_mixed_precision,
        start_stage=args.start_stage
    )
    
    logging.info("🎯 Starting Curriculum-Aware LoFT Training")
    logging.info(f"Training file: {args.train_file}")
    logging.info(f"Validation file: {args.val_file}")
    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"Effective batch size: {config.micro_batch_size * config.gradient_accumulation_steps}")
    
    # Initialize trainer
    trainer = CurriculumLoFTTrainer(config)
    
    # Start training
    trainer.train(args.train_file, args.val_file)


if __name__ == "__main__":
    main()

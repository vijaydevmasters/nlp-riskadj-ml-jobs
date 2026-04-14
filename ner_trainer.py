"""
Aggressive Medical Evidence NER Training Script (T4-Only, ModernBERT)
- CUDA-only mixed precision (FP32 params + FP16 autocast + GradScaler)
- DataLoader tuned for 16 vCPU: workers=8, persistent_workers, prefetch_factor=4
- batch_size=6, grad_accum=6 (effective 36) for T4 16GB
- Tokenizer PAD + embedding resize
- Curriculum sampler
- Dice loss excludes 'O'
- Span-level (BIO) F1, page AUROC/AP
"""

import json
import logging
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)

# Silence "tokenizers got forked" warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import (
    AutoModel, AutoTokenizer, AutoConfig,
    get_cosine_schedule_with_warmup
)

# ----------------------------
# Config
# ----------------------------
@dataclass
class NERConfig:
    model_name: str = "thomas-sounack/BioClinical-ModernBERT-large"

    # Training
    learning_rate: float = 3e-5
    batch_size: int = 6                           # tuned for T4 16GB
    gradient_accumulation_steps: int = 6          # eff. batch = 36
    num_epochs: int = 5
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    gradient_clipping: float = 1.0

    # Early stopping
    patience: int = 3
    min_delta: float = 0.005
    early_stopping_metric: str = "evidence_recall"
    min_evidence_precision: float = 0.05

    # Context/precision
    max_length: int = 3072
    gradient_checkpointing: bool = True

    # Class imbalance handling
    focal_alpha: float = 0.9
    focal_gamma: float = 3.0
    class_weights: List[float] = field(default_factory=lambda: [1.0, 200.0, 150.0])

    # Curriculum & sampling
    use_balanced_sampling: bool = True
    curriculum_buckets: int = 10
    bucket_shuffle_ratio: float = 0.3

    # Multi-task: page classification
    use_page_classification: bool = True
    page_loss_weight: float = 0.4
    token_loss_weight: float = 0.6

    # DataLoader / IO
    dataloader_num_workers: int = 8               # tuned for 16 vCPU
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 4                      # requires num_workers > 0
    max_batches_per_epoch: int = 0                # 0 = full epoch
    output_dir: str = "./aggressive_ner_model"

    # Labels
    label2id: Dict[str, int] = field(default_factory=lambda: {
        'O': 0, 'B-EVIDENCE': 1, 'I-EVIDENCE': 2
    })

    def __post_init__(self):
        self.id2label = {v: k for k, v in self.label2id.items()}
        self.num_labels = len(self.label2id)
        self.ignore_index = -100


# ----------------------------
# Losses
# ----------------------------
class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.9, gamma: float = 3.0, ignore_index: int = -100):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, ignore_index=self.ignore_index, reduction='none')
        pt = torch.exp(-ce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()


class FixedDiceLoss(nn.Module):
    """Dice Loss that handles ignore_index and excludes background class (0)."""
    def __init__(self, smooth=1.0, ignore_index=-100):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        valid = targets != self.ignore_index
        if not valid.any():
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)
        inputs = inputs[valid]
        targets = targets[valid]
        probs = F.softmax(inputs, dim=-1)
        one_hot = F.one_hot(targets, num_classes=probs.size(-1)).float()
        inter = (probs * one_hot).sum(dim=0)
        p_sum = probs.sum(dim=0)
        t_sum = one_hot.sum(dim=0)
        dice = (2. * inter + self.smooth) / (p_sum + t_sum + self.smooth)
        return 1 - dice[1:].mean() if dice.numel() > 1 else 1 - dice.mean()


class AggressiveCombinedLoss(nn.Module):
    def __init__(self, alpha=0.9, gamma=3.0, ignore_index=-100, class_weights=None):
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma, ignore_index=ignore_index)
        self.dice = FixedDiceLoss(ignore_index=ignore_index)
        cw = class_weights if class_weights is not None else [1.0, 150.0, 100.0]
        self.register_buffer('class_weights', torch.tensor(cw, dtype=torch.float32))
        self.ignore_index = ignore_index

    def forward(self, logits, labels):
        focal = self.focal(logits, labels)
        dice = self.dice(logits, labels)
        wce = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            weight=self.class_weights,
            ignore_index=self.ignore_index
        )
        return 0.5 * focal + 0.2 * dice + 0.3 * wce


# ----------------------------
# Sampler
# ----------------------------
class AggressiveCurriculumSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, config: NERConfig):
        self.examples = dataset.examples
        self.evidence_indices = [i for i, ex in enumerate(self.examples) if ex['has_evidence']]
        self.no_evidence_indices = [i for i, ex in enumerate(self.examples) if not ex['has_evidence']]
        self.num_samples = len(dataset)
        self.current_epoch = 0
        self.curriculum_buckets = max(1, config.curriculum_buckets)
        self.bucket_shuffle_ratio = config.bucket_shuffle_ratio
        self.evidence_schedule = [(0, 1, 0.7), (1, 3, 0.4), (3, 4, 0.2), (4, 5, 0.1)]
        logging.info(f"Aggressive sampler: {len(self.evidence_indices)} evidence, {len(self.no_evidence_indices)} nonevidence")

    def set_epoch(self, epoch): self.current_epoch = epoch
    def get_evidence_ratio(self):
        for s, e, r in self.evidence_schedule:
            if s <= self.current_epoch < e: return r
        return 0.05

    def __iter__(self):
        if self.num_samples == 0: return iter([])
        er = self.get_evidence_ratio()
        n_e = int(self.num_samples * er)
        n_n = self.num_samples - n_e

        def sample(pool, k, replace=False):
            pool = np.array(pool, dtype=int)
            if len(pool) == 0 or k == 0: return np.array([], dtype=int)
            if len(pool) < k and not replace: replace = True
            return np.random.choice(pool, size=k, replace=replace)

        e = sample(self.evidence_indices, n_e, replace=True)
        n = sample(self.no_evidence_indices, n_n, replace=False)
        all_idx = np.concatenate([e, n]) if len(n) > 0 else e
        if all_idx.size == 0: all_idx = np.arange(self.num_samples, dtype=int)

        bucket = max(1, len(all_idx) // self.curriculum_buckets)
        out = []
        for b in range(self.curriculum_buckets):
            s = b * bucket
            t = len(all_idx) if b == self.curriculum_buckets - 1 else s + bucket
            chunk = all_idx[s:t]
            if len(chunk) > 1 and self.bucket_shuffle_ratio > 0:
                k = max(1, int(len(chunk) * self.bucket_shuffle_ratio))
                head = chunk[:k].copy()
                np.random.shuffle(head)
                chunk = np.concatenate([head, chunk[k:]])
            out.extend(chunk.tolist())
        return iter(out)

    def __len__(self): return self.num_samples


# ----------------------------
# Model
# ----------------------------
class NERModel(nn.Module):
    def __init__(self, config: NERConfig, tokenizer):
        super().__init__()
        self.config = config
        model_config = AutoConfig.from_pretrained(config.model_name)
        # Keep params FP32; AMP handles FP16 compute
        self.bert = AutoModel.from_pretrained(config.model_name, config=model_config)
        if config.gradient_checkpointing:
            self.bert.gradient_checkpointing_enable()

        if config.use_page_classification:
            self.page_dropout = nn.Dropout(0.1)
            self.page_classifier = nn.Linear(self.bert.config.hidden_size, 2)

        self.token_dropout = nn.Dropout(0.1)
        self.token_classifier = nn.Linear(self.bert.config.hidden_size, config.num_labels)

        self.loss_fn = AggressiveCombinedLoss(
            alpha=config.focal_alpha, gamma=config.focal_gamma,
            ignore_index=config.ignore_index, class_weights=config.class_weights
        )
        self.register_buffer('page_weights', torch.tensor([1.0, 10.0], dtype=torch.float32))

        # Resize embeddings if tokenizer grew (PAD added)
        self.bert.resize_token_embeddings(len(tokenizer))

    def forward(self, input_ids, attention_mask, labels: Optional[torch.Tensor] = None,
                page_labels: Optional[torch.Tensor] = None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        result = {}

        if self.config.use_page_classification:
            pooled = self.page_dropout(seq[:, 0])
            page_logits = self.page_classifier(pooled.float())
            result['page_logits'] = page_logits

        token_logits = self.token_classifier(self.token_dropout(seq).float())
        result['token_logits'] = token_logits

        if labels is not None:
            token_loss = self.loss_fn(token_logits.view(-1, self.config.num_labels), labels.view(-1))
            result['token_loss'] = token_loss
            if page_labels is not None and self.config.use_page_classification:
                page_loss = F.cross_entropy(result['page_logits'], page_labels, weight=self.page_weights)
                result['page_loss'] = page_loss
                result['loss'] = self.config.token_loss_weight * token_loss + self.config.page_loss_weight * page_loss
            else:
                result['loss'] = token_loss
        return result


# ----------------------------
# Dataset
# ----------------------------
class BIODataset(Dataset):
    def __init__(self, bio_file: str, tokenizer, config: NERConfig):
        self.tokenizer = tokenizer
        self.config = config
        self.examples = []

        logging.info(f"Loading dataset from {bio_file}")
        with open(bio_file, 'r') as f:
            data = json.load(f)

        for item in tqdm(data, desc="Processing examples"):
            if self._is_valid(item):
                ex = self._process_item(item)
                if ex: self.examples.append(ex)

        logging.info(f"Loaded {len(self.examples)} examples")
        self._log_stats()

    def _is_valid(self, item):
        required = ['tokens', 'bio_labels', 'chart_id', 'page_number']
        if not all(f in item for f in required): return False
        tokens, labels = item['tokens'], item['bio_labels']
        if len(tokens) != len(labels) or len(tokens) == 0: return False
        allowed = min(self.config.max_length, getattr(self.tokenizer, "model_max_length", 8192))
        return len(tokens) <= allowed - 50

    def _process_item(self, item):
        tokens = item['tokens']
        bio_labels = item['bio_labels']
        has_evidence = any(l in ['B-EVIDENCE', 'I-EVIDENCE'] for l in bio_labels)

        tok = self.tokenizer(
            tokens, is_split_into_words=True, truncation=True,
            max_length=min(self.config.max_length, getattr(self.tokenizer, "model_max_length", 8192)),
            padding=False, return_token_type_ids=False
        )
        aligned = self._align_labels(bio_labels, tok.word_ids())
        if not aligned or len(aligned) != len(tok['input_ids']): return None

        return {
            'input_ids': tok['input_ids'],
            'attention_mask': tok['attention_mask'],
            'labels': aligned,
            'page_label': int(has_evidence),
            'chart_id': item['chart_id'],
            'page_number': item['page_number'],
            'has_evidence': has_evidence
        }

    def _align_labels(self, labels, word_ids):
        if not word_ids:
            return None

        aligned = []
        prev = None
        for idx in word_ids:
            if idx is None:
                aligned.append(self.config.ignore_index)
            elif idx != prev:
                lab = labels[idx] if idx < len(labels) else 'O'
                aligned.append(self.config.label2id.get(lab, 0))
            else:
                lab = labels[idx] if idx < len(labels) else 'O'
                if lab == 'B-EVIDENCE':
                    aligned.append(self.config.label2id['I-EVIDENCE'])
                elif lab == 'I-EVIDENCE':
                    aligned.append(self.config.label2id['I-EVIDENCE'])
                else:
                    aligned.append(self.config.label2id['O'])
            prev = idx
        return aligned

    def _log_stats(self):
        n = len(self.examples)
        if n == 0: return
        ev_pages = sum(1 for ex in self.examples if ex['has_evidence'])
        logging.info(f"Evidence pages: {ev_pages}/{n} ({100*ev_pages/n:.1f}%)")
        counts = {k: 0 for k in self.config.label2id}
        for ex in self.examples:
            for lid in ex['labels']:
                if lid != self.config.ignore_index:
                    counts[self.config.id2label[lid]] += 1
        total = sum(counts.values())
        for k,v in counts.items():
            pct = 100*v/total if total>0 else 0
            logging.info(f"{k}: {v:,} ({pct:.2f}%)")

    def __len__(self): return len(self.examples)
    def __getitem__(self, idx): return self.examples[idx]


# ----------------------------
# Metrics helpers
# ----------------------------
def bio_to_spans(seq: List[int], id2label: Dict[int, str]) -> List[Tuple[int, int, str]]:
    spans, start, typ = [], None, None
    for i, lid in enumerate(seq):
        lab = id2label.get(lid, 'O')
        if lab.startswith('B-'):
            if start is not None: spans.append((start, i, typ))
            start, typ = i, lab.split('-', 1)[1]
        elif lab.startswith('I-'):
            pass
        else:
            if start is not None: spans.append((start, i, typ)); start, typ = None, None
    if start is not None: spans.append((start, len(seq), typ))
    return spans

def span_f1(preds_ids: List[List[int]], labels_ids: List[List[int]], id2label: Dict[int, str]):
    tp = fp = fn = 0
    for p, y in zip(preds_ids, labels_ids):
        ps, ys = set(bio_to_spans(p, id2label)), set(bio_to_spans(y, id2label))
        tp += len(ps & ys); fp += len(ps - ys); fn += len(ys - ps)
    prec = tp/(tp+fp) if tp+fp else 0.0
    rec  = tp/(tp+fn) if tp+fn else 0.0
    f1   = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return prec, rec, f1


# ----------------------------
# Trainer
# ----------------------------
class NERTrainer:
    def __init__(self, config: NERConfig):
        self.config = config
        self.device = torch.device("cuda")
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True

        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})

        self.best_metric = 0.0
        self.patience_counter = 0
        self.global_step = 0
        self.current_epoch = 0
        self.total_steps = None

        self.scaler = torch.amp.GradScaler(device="cuda", enabled=True)

        max_len = getattr(self.tokenizer, "model_max_length", 8192)
        self.config.max_length = min(self.config.max_length, max_len)

        eff_bs = self.config.batch_size * self.config.gradient_accumulation_steps
        if eff_bs < 8:  logging.warning(f"Very small effective batch size: {eff_bs}.")
        if eff_bs > 128: logging.warning(f"Very large effective batch size: {eff_bs}.")

    def train(self, train_file: str, val_file: str, test_file: str):
        logging.info("Starting training")

        train_dataset = BIODataset(train_file, self.tokenizer, self.config)
        val_dataset   = BIODataset(val_file,   self.tokenizer, self.config)

        self.model = NERModel(self.config, tokenizer=self.tokenizer).to(self.device)

        train_loader = self._create_dataloader(train_dataset, train=True)
        val_loader   = self._create_dataloader(val_dataset,   train=False)

        self.total_steps = max(1, len(train_loader) * self.config.num_epochs // self.config.gradient_accumulation_steps)

        self.optimizer = torch.optim.AdamW(self.model.parameters(),
                                           lr=self.config.learning_rate,
                                           weight_decay=self.config.weight_decay)
        warmup_steps = int(self.total_steps * self.config.warmup_ratio)
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup_steps, self.total_steps)

        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            torch.cuda.reset_peak_memory_stats()

            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
                if hasattr(train_loader.sampler, 'get_evidence_ratio'):
                    logging.info(f"Epoch {epoch+1}: evidence ratio = {train_loader.sampler.get_evidence_ratio():.1%}")

            train_metrics = self._train_epoch(train_loader)
            val_metrics   = self._validate(val_loader)

            curr = val_metrics.get(self.config.early_stopping_metric, 0.0)
            improved = curr > self.best_metric + self.config.min_delta

            if val_metrics.get('evidence_precision', 1.0) < self.config.min_evidence_precision:
                logging.warning(f"Evidence precision too low: {val_metrics.get('evidence_precision', 0):.3f}")
                improved = False

            if improved:
                self.best_metric = curr
                self.patience_counter = 0
                self._save_model("best")
                status = "NEW BEST"
            else:
                self.patience_counter += 1
                status = f"No improvement ({self.patience_counter}/{self.config.patience})"

            peak = torch.cuda.max_memory_allocated() / 1e9
            logging.info(
                f"Epoch {epoch+1}: "
                f"Loss={train_metrics['loss']:.4f}, "
                f"TknLoss={train_metrics.get('token_loss', 0):.4f}, "
                f"Evidence R/P/F1={val_metrics['evidence_recall']:.3f}/"
                f"{val_metrics['evidence_precision']:.3f}/{val_metrics['evidence_f1']:.3f}, "
                f"Span F1(strict)={val_metrics.get('evidence_span_f1', 0):.3f}, "
                f"Page R/P/F1={val_metrics.get('page_recall', 0):.3f}/"
                f"{val_metrics.get('page_precision', 0):.3f}/{val_metrics.get('page_f1', 0):.3f}, "
                f"Page AUROC/AP={val_metrics.get('page_auroc', 0):.3f}/"
                f"{val_metrics.get('page_ap', 0):.3f}, "
                f"PeakMem={peak:.2f}GB, {status}"
            )

            if self.patience_counter >= self.config.patience:
                logging.info("Early stopping triggered"); break

        test_dataset = BIODataset(test_file, self.tokenizer, self.config)
        test_loader  = self._create_dataloader(test_dataset, train=False)
        test_metrics = self._validate(test_loader)
        logging.info("Final Results:")
        logging.info(f"Evidence Recall: {test_metrics['evidence_recall']:.3f}")
        logging.info(f"Evidence Precision: {test_metrics['evidence_precision']:.3f}")
        logging.info(f"Evidence F1: {test_metrics['evidence_f1']:.3f}")
        logging.info(f"Span F1 (strict): {test_metrics.get('evidence_span_f1', 0):.3f}")
        self._save_model("final")

    def _create_dataloader(self, dataset, train=True):
        def collate_fn(batch):
            input_ids  = [torch.tensor(ex['input_ids'], dtype=torch.long) for ex in batch]
            attention  = [torch.tensor(ex['attention_mask'], dtype=torch.long) for ex in batch]
            labels     = [torch.tensor(ex['labels'], dtype=torch.long) for ex in batch]
            page_labels = torch.tensor([ex['page_label'] for ex in batch], dtype=torch.long)

            input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            attention = torch.nn.utils.rnn.pad_sequence(attention, batch_first=True, padding_value=0)
            labels    = torch.nn.utils.rnn.pad_sequence(labels,    batch_first=True, padding_value=self.config.ignore_index)

            return {'input_ids': input_ids, 'attention_mask': attention, 'labels': labels, 'page_labels': page_labels}

        kwargs = dict(
            batch_size=self.config.batch_size,
            collate_fn=collate_fn,
            num_workers=self.config.dataloader_num_workers,
            pin_memory=self.config.pin_memory,
        )
        if self.config.dataloader_num_workers > 0:
            kwargs.update(
                persistent_workers=self.config.persistent_workers,
                prefetch_factor=self.config.prefetch_factor,
            )

        if train and self.config.use_balanced_sampling:
            sampler = AggressiveCurriculumSampler(dataset, self.config)
            return DataLoader(dataset, sampler=sampler, **kwargs)
        else:
            return DataLoader(dataset, shuffle=bool(train), **kwargs)

    def _train_epoch(self, train_loader):
        self.model.train()
        total_loss = total_token_loss = total_page_loss = 0.0
        num_batches = 0
        accum = 0
        progress = tqdm(train_loader, desc=f"Epoch {self.current_epoch+1}")
        self.optimizer.zero_grad(set_to_none=True)

        for idx, batch in enumerate(progress):
            if self.config.max_batches_per_epoch and (idx + 1) > self.config.max_batches_per_epoch:
                break

            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                outputs = self.model(**batch)
                loss = outputs['loss'] / self.config.gradient_accumulation_steps

            self.scaler.scale(loss).backward()
            accum += 1

            if accum == self.config.gradient_accumulation_steps:
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clipping)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                accum = 0
                self.global_step += 1

                if self.global_step <= (self.total_steps or 0):
                    self.scheduler.step()

                if self.global_step % 100 == 0:
                    logging.info(f"Step {self.global_step}: GradNorm={float(grad_norm):.4f}")

            total_loss += loss.item() * self.config.gradient_accumulation_steps
            if 'token_loss' in outputs: total_token_loss += outputs['token_loss'].item()
            if 'page_loss' in outputs:  total_page_loss  += outputs['page_loss'].item()
            num_batches += 1

            if idx % 10 == 0:
                gpu_mem = torch.cuda.memory_allocated() / 1e9
                progress.set_postfix({
                    'loss': f"{loss.item() * self.config.gradient_accumulation_steps:.4f}",
                    'lr': f"{self.scheduler.get_last_lr()[0]:.2e}",
                    'mem': f"{gpu_mem:.1f}GB"
                })

        metrics = {'loss': total_loss / max(1, num_batches),
                   'token_loss': total_token_loss / max(1, num_batches)}
        if total_page_loss > 0: metrics['page_loss'] = total_page_loss / max(1, num_batches)
        return metrics

    def _validate(self, val_loader):
        self.model.eval()
        all_token_preds, all_token_labels = [], []
        all_page_preds, all_page_probs, all_page_labels = [], [], []
        seq_preds_ids, seq_labels_ids = [], []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                outputs = self.model(**batch)

                token_logits = outputs['token_logits']
                token_preds  = torch.argmax(token_logits, dim=-1).cpu().numpy()
                token_labels = batch['labels'].cpu().numpy()
                attn = batch['attention_mask'].cpu().numpy()

                for p_seq, y_seq, m_seq in zip(token_preds, token_labels, attn):
                    L = int(m_seq.sum())
                    valid = y_seq[:L] != self.config.ignore_index
                    if valid.any():
                        all_token_preds.extend(p_seq[:L][valid]); all_token_labels.extend(y_seq[:L][valid])
                        seq_preds_ids.append(p_seq[:L].tolist()); seq_labels_ids.append(y_seq[:L].tolist())

                if 'page_logits' in outputs:
                    pl = outputs['page_logits']
                    probs = F.softmax(pl, dim=-1)[:, 1]
                    preds = torch.argmax(pl, dim=-1).cpu().numpy()
                    labels = batch['page_labels'].cpu().numpy()
                    all_page_preds.extend(preds); all_page_labels.extend(labels)
                    all_page_probs.extend(probs.detach().cpu().numpy())

        return self._calculate_metrics(all_token_preds, all_token_labels,
                                       all_page_preds, all_page_labels, all_page_probs,
                                       seq_preds_ids, seq_labels_ids)

    def _calculate_metrics(self, token_preds, token_labels,
                           page_preds, page_labels, page_probs,
                           seq_preds_ids, seq_labels_ids):
        metrics = {}
        ev_labels = [1 if l > 0 else 0 for l in token_labels]
        ev_preds  = [1 if p > 0 else 0 for p in token_preds]
        p, r, f1, _ = precision_recall_fscore_support(ev_labels, ev_preds, average='binary', zero_division=0)
        metrics.update({'evidence_precision': p, 'evidence_recall': r, 'evidence_f1': f1})

        if seq_preds_ids and seq_labels_ids:
            ps, rs, f1s = span_f1(seq_preds_ids, seq_labels_ids, self.config.id2label)
            metrics.update({'evidence_span_precision': ps, 'evidence_span_recall': rs, 'evidence_span_f1': f1s})

        if len(page_preds) > 0 and len(page_labels) > 0:
            pp, pr, pf1, _ = precision_recall_fscore_support(page_labels, page_preds, average='binary', zero_division=0)
            metrics.update({'page_precision': pp, 'page_recall': pr, 'page_f1': pf1})
            try:
                if len(set(page_labels)) > 1 and len(page_probs) == len(page_labels):
                    metrics['page_auroc'] = roc_auc_score(page_labels, page_probs)
                    metrics['page_ap'] = average_precision_score(page_labels, page_probs)
            except Exception:
                pass
        return metrics

    def _save_model(self, name):
        out = os.path.join(self.config.output_dir, name)
        os.makedirs(out, exist_ok=True)
        self.model.bert.save_pretrained(out)
        self.tokenizer.save_pretrained(out)
        torch.save({
            'token_classifier': self.model.token_classifier.state_dict(),
            'page_classifier': self.model.page_classifier.state_dict()
                if hasattr(self.model, 'page_classifier') else None,
            'config': self.config
        }, os.path.join(out, 'model_components.pt'))
        torch.save(self.model.state_dict(), os.path.join(out, 'full_state_dict.pt'))


# ----------------------------
# Main
# ----------------------------
def main():
    import argparse
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

    parser = argparse.ArgumentParser()
    parser.add_argument('--train-file', required=True)
    parser.add_argument('--val-file', required=True)
    parser.add_argument('--test-file', required=True)
    parser.add_argument('--output-dir', default='./aggressive_ner_model')
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--learning-rate', type=float, default=3e-5)
    parser.add_argument('--class-weights', nargs=3, type=float, default=[1.0, 200.0, 150.0])
    parser.add_argument('--max-batches-per-epoch', type=int, default=0)
    args = parser.parse_args()

    config = NERConfig(
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        class_weights=args.class_weights,
        max_batches_per_epoch=args.max_batches_per_epoch,
    )

    trainer = NERTrainer(config)
    trainer.train(args.train_file, args.val_file, args.test_file)


if __name__ == "__main__":
    main()

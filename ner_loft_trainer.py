#!/usr/bin/env python
# LoRA++ ModernBERT NER (CUDA-only, AMP) with Top-K Unfreeze + vNER export + manifest
# CLEAN VERSION - minimal error handling, fail fast

import os, json, random, logging, hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from transformers import AutoModel, AutoTokenizer, AutoConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# =====================
# Config
# =====================
@dataclass
class NERConfig:
    model_name: str = "thomas-sounack/BioClinical-ModernBERT-large"

    # Data / loader
    max_length: int = 3072
    dataloader_num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 4
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    max_batches_per_epoch: int = 0  # 0 = full epoch

    # Training
    num_epochs: int = 5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    gradient_clipping: float = 1.0
    gradient_checkpointing: bool = True

    # Early stopping
    patience: int = 3
    min_delta: float = 0.005
    early_stopping_metric: str = "evidence_recall"
    min_evidence_precision: float = 0.05

    # Loss / imbalance
    focal_alpha: float = 0.9
    focal_gamma: float = 3.0
    class_weights: List[float] = field(default_factory=lambda: [1.0, 200.0, 150.0])

    # Multi-task page classification
    use_page_classification: bool = True
    page_loss_weight: float = 0.4
    token_loss_weight: float = 0.6

    # Curriculum sampler
    use_balanced_sampling: bool = True
    curriculum_buckets: int = 10
    bucket_shuffle_ratio: float = 0.3

    # LoRA++ (Auto-detected target modules)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(default_factory=list)
    top_k_unfreeze: int = 8

    # LRs by group
    adapter_lr: float = 1e-4
    head_lr: float = 2e-4
    encoder_lr: float = 1e-5

    # IO
    output_dir: str = "./ner_lora_model"

    # Labels
    label2id: Dict[str, int] = field(default_factory=lambda: {'O': 0, 'B-EVIDENCE': 1, 'I-EVIDENCE': 2})

    def __post_init__(self):
        self.id2label = {v: k for k, v in self.label2id.items()}
        self.num_labels = len(self.label2id)
        self.ignore_index = -100

# =====================
# Module Detection
# =====================
def detect_lora_target_modules(model) -> List[str]:
    """Auto-detect LoRA target modules by inspecting model architecture"""
    attention_modules = set()
    mlp_modules = set()
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            layer_name = name.split('.')[-1]
            if any(x in name.lower() for x in ['attn', 'qkv', 'query', 'key', 'value', 'q_', 'k_', 'v_', 'o_']):
                attention_modules.add(layer_name)
            elif any(x in name.lower() for x in ['mlp', 'ffn', 'wi', 'wo', 'gate', 'up', 'down']):
                mlp_modules.add(layer_name)
    
    # Select target modules in priority order
    target_modules = []
    
    # Attention: prioritize combined qkv, then individual q/k/v, then output
    for candidate in ['Wqkv', 'qkv', 'q_proj', 'k_proj', 'v_proj']:
        if candidate in attention_modules:
            target_modules.append(candidate)
            break
    
    for candidate in ['Wo', 'o_proj', 'out_proj']:
        if candidate in attention_modules and candidate not in target_modules:
            target_modules.append(candidate)
            break
    
    # MLP: add 1-2 modules
    for candidate in ['Wi', 'gate_proj', 'up_proj']:
        if candidate in mlp_modules and len([x for x in target_modules if x in mlp_modules]) < 2:
            target_modules.append(candidate)
    
    if not target_modules:
        raise ValueError(f"Could not detect suitable LoRA target modules. Found attention: {attention_modules}, mlp: {mlp_modules}")
    
    logging.info(f"Auto-detected LoRA target modules: {target_modules}")
    return target_modules

# =====================
# Losses (unchanged)
# =====================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.9, gamma=3.0, ignore_index=-100):
        super().__init__()
        self.alpha, self.gamma, self.ignore_index = alpha, gamma, ignore_index
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, ignore_index=self.ignore_index, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()

class FixedDiceLoss(nn.Module):
    def __init__(self, smooth=1.0, ignore_index=-100):
        super().__init__()
        self.smooth, self.ignore_index = smooth, ignore_index
    def forward(self, inputs, targets):
        valid = targets != self.ignore_index
        if not valid.any():
            return torch.tensor(0.0, device=inputs.device, requires_grad=True)
        inputs, targets = inputs[valid], targets[valid]
        probs = F.softmax(inputs, dim=-1)
        one_hot = F.one_hot(targets, num_classes=probs.size(-1)).float()
        inter = (probs * one_hot).sum(dim=0)
        p_sum, t_sum = probs.sum(dim=0), one_hot.sum(dim=0)
        dice = (2*inter + self.smooth) / (p_sum + t_sum + self.smooth)
        return 1 - dice[1:].mean() if dice.numel() > 1 else 1 - dice.mean()

class AggressiveCombinedLoss(nn.Module):
    def __init__(self, alpha=0.9, gamma=3.0, ignore_index=-100, class_weights=None):
        super().__init__()
        self.focal = FocalLoss(alpha, gamma, ignore_index)
        self.dice = FixedDiceLoss(ignore_index=ignore_index)
        cw = class_weights if class_weights is not None else [1.0,150.0,100.0]
        self.register_buffer('class_weights', torch.tensor(cw, dtype=torch.float32))
        self.ignore_index = ignore_index
    def forward(self, logits, labels):
        focal = self.focal(logits, labels)
        dice = self.dice(logits, labels)
        wce = F.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1),
            weight=self.class_weights, ignore_index=self.ignore_index
        )
        return 0.5*focal + 0.2*dice + 0.3*wce

# =====================
# Sampler (unchanged)
# =====================
class AggressiveCurriculumSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, config: NERConfig):
        self.examples = dataset.examples
        self.evidence_indices = [i for i, ex in enumerate(self.examples) if ex['has_evidence']]
        self.no_evidence_indices = [i for i, ex in enumerate(self.examples) if not ex['has_evidence']]
        self.num_samples = len(dataset)
        self.current_epoch = 0
        self.curriculum_buckets = max(1, config.curriculum_buckets)
        self.bucket_shuffle_ratio = config.bucket_shuffle_ratio
        self.schedule = [(0,1,0.7), (1,3,0.4), (3,4,0.2), (4,5,0.1)]
        logging.info(f"Sampler: {len(self.evidence_indices)} evidence / {len(self.no_evidence_indices)} nonevidence")
    def set_epoch(self, e): self.current_epoch = e
    def get_evidence_ratio(self):
        for s,e,r in self.schedule:
            if s <= self.current_epoch < e: return r
        return 0.05
    def __iter__(self):
        if self.num_samples == 0: return iter([])
        er = self.get_evidence_ratio()
        n_e = int(self.num_samples*er)
        n_n = self.num_samples - n_e
        def samp(pool, k, rep=False):
            pool = np.array(pool, dtype=int)
            if len(pool)==0 or k==0: return np.array([], dtype=int)
            if len(pool) < k and not rep: rep=True
            return np.random.choice(pool, size=k, replace=rep)
        e = samp(self.evidence_indices, n_e, rep=True)
        n = samp(self.no_evidence_indices, n_n, rep=False)
        all_idx = np.concatenate([e,n]) if len(n)>0 else e
        if all_idx.size == 0: all_idx = np.arange(self.num_samples, dtype=int)
        bucket = max(1, len(all_idx)//self.curriculum_buckets)
        out=[]
        for b in range(self.curriculum_buckets):
            s=b*bucket; t=len(all_idx) if b==self.curriculum_buckets-1 else s+bucket
            chunk=all_idx[s:t]
            if len(chunk)>1 and self.bucket_shuffle_ratio>0:
                k=max(1,int(len(chunk)*self.bucket_shuffle_ratio))
                head=chunk[:k].copy(); np.random.shuffle(head)
                chunk=np.concatenate([head,chunk[k:]])
            out.extend(chunk.tolist())
        return iter(out)
    def __len__(self): return self.num_samples

# =====================
# Dataset (unchanged)
# =====================
class BIODataset(Dataset):
    def __init__(self, bio_file: str, tokenizer, config: NERConfig):
        self.tok, self.config = tokenizer, config
        self.examples=[]
        logging.info(f"Loading {bio_file}")
        with open(bio_file,'r') as f:
            data=json.load(f)
        for item in tqdm(data, desc="Processing"):
            if self._is_valid(item):
                ex=self._proc(item)
                if ex: self.examples.append(ex)
        self._stats()
    def _is_valid(self, item):
        req=['tokens','bio_labels','chart_id','page_number']
        if not all(k in item for k in req): return False
        t,l = item['tokens'], item['bio_labels']
        if len(t)!=len(l) or len(t)==0: return False
        return True
    def _proc(self, item):
        tokens=item['tokens']; labels=item['bio_labels']
        has_ev = any(x in ['B-EVIDENCE','I-EVIDENCE'] for x in labels)
        enc=self.tok(tokens, is_split_into_words=True, truncation=True,
                     max_length=min(self.config.max_length, getattr(self.tok,"model_max_length",8192)),
                     padding=False, return_token_type_ids=False)
        aligned=self._align(labels, enc.word_ids())
        if not aligned or len(aligned)!=len(enc['input_ids']): return None
        return {'input_ids':enc['input_ids'],'attention_mask':enc['attention_mask'],
                'labels':aligned,'page_label':int(has_ev),
                'chart_id':item['chart_id'],'page_number':item['page_number'],
                'has_evidence':has_ev}
    def _align(self, labels, word_ids):
        if not word_ids: return None
        out=[]; prev=None
        for idx in word_ids:
            if idx is None:
                out.append(self.config.ignore_index)
            elif idx != prev:
                lab = labels[idx] if idx < len(labels) else 'O'
                out.append(self.config.label2id.get(lab,0))
            else:
                lab = labels[idx] if idx < len(labels) else 'O'
                if lab in ('B-EVIDENCE','I-EVIDENCE'):
                    out.append(self.config.label2id['I-EVIDENCE'])
                else:
                    out.append(self.config.label2id['O'])
            prev=idx
        return out
    def _stats(self):
        n=len(self.examples)
        logging.info(f"Loaded {n} examples")
        if n==0: return
        ev=sum(1 for ex in self.examples if ex['has_evidence'])
        logging.info(f"Evidence pages: {ev}/{n} ({100*ev/n:.1f}%)")
        counts={k:0 for k in self.config.label2id}
        for ex in self.examples:
            for lid in ex['labels']:
                if lid!=self.config.ignore_index:
                    counts[self.config.id2label[lid]]+=1
        tot=sum(counts.values())
        for k,v in counts.items():
            pct=100*v/tot if tot>0 else 0
            logging.info(f"{k}: {v:,} ({pct:.2f}%)")
    def __len__(self): return len(self.examples)
    def __getitem__(self, i): return self.examples[i]

# =====================
# Metrics helpers (unchanged)
# =====================
def bio_fix_ids(ids: List[int], id2label: Dict[int,str]) -> List[int]:
    fixed=[]
    open_span=False
    for lid in ids:
        lab=id2label.get(lid,'O')
        if lab.startswith('I-') and not open_span:
            fixed.append(0)  # O
            open_span=False
        else:
            fixed.append(lid)
            open_span = lab.startswith('B-') or lab.startswith('I-')
    return fixed

def bio_to_spans(seq: List[int], id2label: Dict[int,str]) -> List[Tuple[int,int,str]]:
    spans=[]; start=None; typ=None
    for i,lid in enumerate(seq):
        lab=id2label.get(lid,'O')
        if lab.startswith('B-'):
            if start is not None: spans.append((start,i,typ))
            start,typ=i,lab.split('-',1)[1]
        elif lab.startswith('I-'):
            pass
        else:
            if start is not None: spans.append((start,i,typ)); start,typ=None,None
    if start is not None: spans.append((start,len(seq),typ))
    return spans

def span_f1(preds_ids: List[List[int]], labels_ids: List[List[int]], id2label: Dict[int,str]):
    tp=fp=fn=0
    for p,y in zip(preds_ids, labels_ids):
        ps,ys=set(bio_to_spans(p,id2label)), set(bio_to_spans(y,id2label))
        tp+=len(ps & ys); fp+=len(ps-ys); fn+=len(ys-ps)
    prec = tp/(tp+fp) if tp+fp else 0.0
    rec  = tp/(tp+fn) if tp+fn else 0.0
    f1   = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    return prec, rec, f1

# =====================
# Model (unchanged)
# =====================
class NERModel(nn.Module):
    def __init__(self, config: NERConfig, tokenizer):
        super().__init__()
        self.config = config
        model_cfg = AutoConfig.from_pretrained(config.model_name, trust_remote_code=True)
        self.backbone = AutoModel.from_pretrained(config.model_name, config=model_cfg, trust_remote_code=True)
        if config.gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()
        if config.use_page_classification:
            self.page_dropout = nn.Dropout(0.1)
            self.page_classifier = nn.Linear(self.backbone.config.hidden_size, 2)
        self.token_dropout = nn.Dropout(0.1)
        self.token_classifier = nn.Linear(self.backbone.config.hidden_size, config.num_labels)
        self.loss_fn = AggressiveCombinedLoss(
            alpha=config.focal_alpha, gamma=config.focal_gamma,
            ignore_index=config.ignore_index, class_weights=config.class_weights
        )
        self.register_buffer('page_weights', torch.tensor([1.0, 10.0], dtype=torch.float32))
        self.backbone.resize_token_embeddings(len(tokenizer))

    def forward(self, input_ids, attention_mask, labels: Optional[torch.Tensor]=None, page_labels: Optional[torch.Tensor]=None):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state
        res = {}
        if self.config.use_page_classification:
            pooled = self.page_dropout(seq[:,0])
            page_logits = self.page_classifier(pooled.float())
            res['page_logits'] = page_logits
        token_logits = self.token_classifier(self.token_dropout(seq).float())
        res['token_logits'] = token_logits
        if labels is not None:
            token_loss = self.loss_fn(token_logits.view(-1, self.config.num_labels), labels.view(-1))
            res['token_loss'] = token_loss
            if page_labels is not None and self.config.use_page_classification:
                page_loss = F.cross_entropy(res['page_logits'], page_labels, weight=self.page_weights)
                res['page_loss'] = page_loss
                res['loss'] = self.config.token_loss_weight*token_loss + self.config.page_loss_weight*page_loss
            else:
                res['loss'] = token_loss
        return res

# =====================
# LoRA & Unfreeze
# =====================
def _get_base_model(m: nn.Module) -> nn.Module:
    if hasattr(m, "get_base_model"):
        return m.get_base_model()
    if hasattr(m, "base_model"):
        return m.base_model
    return m

def _get_transformer_layers(m: nn.Module):
    if hasattr(m, "layers"):  # ModernBERT
        return m.layers
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    if hasattr(m, "encoder") and hasattr(m.encoder, "layer"):  # BERT
        return m.encoder.layer
    raise AttributeError(f"Could not locate transformer layers in {type(m).__name__}")

def apply_lora_and_unfreeze(model: NERModel, cfg: NERConfig) -> None:
    # Auto-detect target modules if not set
    if not cfg.lora_target_modules:
        cfg.lora_target_modules = detect_lora_target_modules(model.backbone)
    
    # Apply LoRA
    lcfg = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        bias="none", target_modules=cfg.lora_target_modules
    )
    model.backbone = get_peft_model(model.backbone, lcfg, adapter_name="ner")
    model.backbone.set_adapter("ner")
    model._ner_lora_cfg = lcfg

    # Freeze everything, enable LoRA params
    for p in model.backbone.parameters():
        p.requires_grad = False
    for n,p in model.backbone.named_parameters():
        if "lora_" in n:
            p.requires_grad = True

    # Train LayerNorms
    for mod in model.backbone.modules():
        if isinstance(mod, nn.LayerNorm):
            for p in mod.parameters():
                p.requires_grad = True

    # Unfreeze top-K blocks
    base = _get_base_model(model.backbone)
    layers = _get_transformer_layers(base)
    L = len(layers)
    K = max(0, min(cfg.top_k_unfreeze, L))
    for i in range(L - K, L):
        for p in layers[i].parameters():
            p.requires_grad = True

    # Classification heads always trainable
    for p in model.token_classifier.parameters(): 
        p.requires_grad = True
    if cfg.use_page_classification:
        for p in model.page_classifier.parameters(): 
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logging.info(f"LoRA+Unfreeze: trainable {trainable:,}/{total:,} ({100.0*trainable/total:.2f}%), top_k={K}")

# =====================
# Manifest helpers
# =====================
def _sha_of_state_dict(m):
    h = hashlib.sha256()
    for t in m.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def _save_manifest(path, tokenizer, base_model, peft_cfg):
    mani = {
        "base_repo_or_dir": getattr(base_model.config, "_name_or_path", None),
        "model_type": getattr(base_model.config, "model_type", "unknown"),
        "base_hidden_size": base_model.config.hidden_size,
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_model_max_length": getattr(tokenizer, "model_max_length", None),
        "peft_target_modules": list(getattr(peft_cfg, "target_modules", [])),
        "peft_r": getattr(peft_cfg, "r", None),
        "peft_alpha": getattr(peft_cfg, "lora_alpha", None),
        "adapter_name": "ner",
        "base_sha": _sha_of_state_dict(base_model),
    }
    with open(os.path.join(path, "manifest.json"), "w") as f:
        json.dump(mani, f, indent=2)

# =====================
# Trainer
# =====================
class NERTrainer:
    def __init__(self, cfg: NERConfig):
        self.cfg = cfg
        self.device = torch.device("cuda")
        assert torch.cuda.is_available(), "CUDA is required."
        random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True

        self.tok = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.add_special_tokens({'pad_token': '[PAD]'})
        self.scaler = torch.amp.GradScaler(device="cuda", enabled=True)
        self.best_metric = 0.0; self.patience = 0; self.global_step = 0; self.epoch=0

        max_len = getattr(self.tok, "model_max_length", 8192)
        self.cfg.max_length = min(self.cfg.max_length, max_len)

    def train(self, train_file, val_file, test_file):
        logging.info("Start LoRA++ NER training")
        train_ds = BIODataset(train_file, self.tok, self.cfg)
        val_ds   = BIODataset(val_file,   self.tok, self.cfg)

        self.model = NERModel(self.cfg, tokenizer=self.tok)
        apply_lora_and_unfreeze(self.model, self.cfg)
        self.model.to(self.device)

        train_loader = self._loader(train_ds, train=True)
        val_loader   = self._loader(val_ds,   train=False)

        steps_per_epoch = max(1, len(train_loader) // self.cfg.gradient_accumulation_steps)
        total_steps = steps_per_epoch * self.cfg.num_epochs
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)

        self.optimizer = torch.optim.AdamW(self._param_groups())
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup_steps, total_steps)

        for e in range(self.cfg.num_epochs):
            self.epoch = e
            torch.cuda.reset_peak_memory_stats()
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(e)
                if hasattr(train_loader.sampler, 'get_evidence_ratio'):
                    logging.info(f"Epoch {e+1}: evidence ratio = {train_loader.sampler.get_evidence_ratio():.1%}")

            tr_metrics = self._train_epoch(train_loader, total_steps)
            va_metrics = self._validate(val_loader)

            curr = va_metrics.get(self.cfg.early_stopping_metric, 0.0)
            improved = curr > self.best_metric + self.cfg.min_delta
            if va_metrics.get('evidence_precision', 1.0) < self.cfg.min_evidence_precision:
                logging.warning(f"Evidence precision too low: {va_metrics.get('evidence_precision',0):.3f}")
                improved = False
            if improved:
                self.best_metric = curr; self.patience = 0; self._save("best")
                status = "NEW BEST"
            else:
                self.patience += 1; status = f"No improvement ({self.patience}/{self.cfg.patience})"

            peak = torch.cuda.max_memory_allocated()/1e9
            logging.info(
                f"Epoch {e+1}: Loss={tr_metrics['loss']:.4f} "
                f"TknLoss={tr_metrics.get('token_loss',0):.4f} "
                f"Ev R/P/F1={va_metrics['evidence_recall']:.3f}/"
                f"{va_metrics['evidence_precision']:.3f}/{va_metrics['evidence_f1']:.3f} "
                f"SpanF1={va_metrics.get('evidence_span_f1',0):.3f} "
                f"Page R/P/F1={va_metrics.get('page_recall',0):.3f}/"
                f"{va_metrics.get('page_precision',0):.3f}/{va_metrics.get('page_f1',0):.3f} "
                f"AUROC/AP={va_metrics.get('page_auroc',0):.3f}/{va_metrics.get('page_ap',0):.3f} "
                f"PeakMem={peak:.2f}GB | {status}"
            )
            if self.patience >= self.cfg.patience:
                logging.info("Early stopping"); break

        test_ds = BIODataset(test_file, self.tok, self.cfg)
        test_loader = self._loader(test_ds, train=False)
        tm = self._validate(test_loader)
        logging.info(f"Test: Ev R/P/F1={tm['evidence_recall']:.3f}/{tm['evidence_precision']:.3f}/{tm['evidence_f1']:.3f} "
                     f"SpanF1={tm.get('evidence_span_f1',0):.3f}")
        self._save("final")

    def _param_groups(self):
        lora_params, head_params, enc_params, norm_params = [], [], [], []
        for n,p in self.model.named_parameters():
            if not p.requires_grad: continue
            if "lora_" in n: lora_params.append(p)
            elif n.startswith("token_classifier") or n.startswith("page_classifier"): head_params.append(p)
            elif "LayerNorm" in n or ".ln" in n or "layernorm" in n.lower(): norm_params.append(p)
            else: enc_params.append(p)
        if norm_params: enc_params += norm_params
        return [
            {"params": lora_params, "lr": self.cfg.adapter_lr, "weight_decay": self.cfg.weight_decay},
            {"params": head_params, "lr": self.cfg.head_lr,    "weight_decay": self.cfg.weight_decay},
            {"params": enc_params,  "lr": self.cfg.encoder_lr, "weight_decay": self.cfg.weight_decay},
        ]

    def _loader(self, ds, train=True):
        def collate(batch):
            ids  = [torch.tensor(x['input_ids'], dtype=torch.long) for x in batch]
            attn = [torch.tensor(x['attention_mask'], dtype=torch.long) for x in batch]
            labs = [torch.tensor(x['labels'], dtype=torch.long) for x in batch]
            pages= torch.tensor([x['page_label'] for x in batch], dtype=torch.long)
            ids  = torch.nn.utils.rnn.pad_sequence(ids,  batch_first=True, padding_value=self.tok.pad_token_id)
            attn = torch.nn.utils.rnn.pad_sequence(attn, batch_first=True, padding_value=0)
            labs = torch.nn.utils.rnn.pad_sequence(labs, batch_first=True, padding_value=self.cfg.ignore_index)
            return {'input_ids':ids, 'attention_mask':attn, 'labels':labs, 'page_labels':pages}
        kwargs=dict(
            batch_size=self.cfg.batch_size, collate_fn=collate,
            num_workers=self.cfg.dataloader_num_workers, pin_memory=self.cfg.pin_memory
        )
        if self.cfg.dataloader_num_workers > 0:
            kwargs.update(persistent_workers=self.cfg.persistent_workers, prefetch_factor=self.cfg.prefetch_factor)
        if train and self.cfg.use_balanced_sampling:
            sampler = AggressiveCurriculumSampler(ds, self.cfg)
            return DataLoader(ds, sampler=sampler, **kwargs)
        else:
            return DataLoader(ds, shuffle=bool(train), **kwargs)

    def _train_epoch(self, loader, total_steps):
        self.model.train()
        tot_loss=tot_tkn=tot_page=0.0; n=0; accum=0
        self.optimizer.zero_grad(set_to_none=True)
        prog=tqdm(loader, desc=f"Epoch {self.epoch+1}")
        for i, batch in enumerate(prog):
            if self.cfg.max_batches_per_epoch and (i+1) > self.cfg.max_batches_per_epoch: break
            batch={k:v.to(self.device, non_blocking=True) for k,v in batch.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                out=self.model(**batch)
                loss=out['loss']/self.cfg.gradient_accumulation_steps
            self.scaler.scale(loss).backward()
            accum+=1
            if accum==self.cfg.gradient_accumulation_steps:
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.gradient_clipping)
                self.scaler.step(self.optimizer); self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                accum=0; self.global_step+=1
                if self.global_step <= total_steps: self.scheduler.step()
                if self.global_step % 100 == 0:
                    logging.info(f"Step {self.global_step}: GradNorm={float(grad_norm):.4f}")
            tot_loss += loss.item()*self.cfg.gradient_accumulation_steps
            if 'token_loss' in out: tot_tkn += out['token_loss'].item()
            if 'page_loss'  in out: tot_page+= out['page_loss'].item()
            n+=1
            if i%10==0:
                mem = torch.cuda.memory_allocated()/1e9
                prog.set_postfix(loss=f"{tot_loss/max(1,n):.4f}",
                                 lr=f"{self.scheduler.get_last_lr()[0]:.2e}", mem=f"{mem:.1f}GB")
        m={'loss': tot_loss/max(1,n), 'token_loss': tot_tkn/max(1,n)}
        if tot_page>0: m['page_loss']=tot_page/max(1,n)
        return m

    def _validate(self, loader):
        self.model.eval()
        tok_preds, tok_labels = [], []
        page_preds, page_probs, page_labels = [], [], []
        seq_preds_ids, seq_labels_ids = [], []
        with torch.no_grad():
            for batch in tqdm(loader, desc="Validating"):
                batch={k:v.to(self.device, non_blocking=True) for k,v in batch.items()}
                out=self.model(**batch)
                tl = out['token_logits']
                p = torch.argmax(tl, dim=-1).cpu().numpy()
                y = batch['labels'].cpu().numpy()
                m = batch['attention_mask'].cpu().numpy()
                for ps, ys, ms in zip(p,y,m):
                    L=int(ms.sum()); valid = ys[:L] != self.cfg.ignore_index
                    if valid.any():
                        tok_preds.extend(ps[:L][valid]); tok_labels.extend(ys[:L][valid])
                        seq_preds_ids.append(bio_fix_ids(ps[:L].tolist(), self.cfg.id2label))
                        seq_labels_ids.append(ys[:L].tolist())
                if 'page_logits' in out:
                    pl = out['page_logits']
                    prob = F.softmax(pl, dim=-1)[:,1]
                    pred = torch.argmax(pl, dim=-1).cpu().numpy()
                    lab  = batch['page_labels'].cpu().numpy()
                    page_preds.extend(pred); page_labels.extend(lab)
                    page_probs.extend(prob.detach().cpu().numpy())
        return self._metrics(tok_preds, tok_labels, page_preds, page_labels, page_probs, seq_preds_ids, seq_labels_ids)

    def _metrics(self, tok_preds, tok_labels, page_preds, page_labels, page_probs, seq_preds_ids, seq_labels_ids):
        ev_labels=[1 if l>0 else 0 for l in tok_labels]
        ev_preds =[1 if p>0 else 0 for p in tok_preds]
        p,r,f1,_ = precision_recall_fscore_support(ev_labels, ev_preds, average='binary', zero_division=0)
        out={'evidence_precision':p,'evidence_recall':r,'evidence_f1':f1}
        if seq_preds_ids and seq_labels_ids:
            ps,rs,f1s = span_f1(seq_preds_ids, seq_labels_ids, self.cfg.id2label)
            out.update({'evidence_span_precision':ps,'evidence_span_recall':rs,'evidence_span_f1':f1s})
        if len(page_preds)>0 and len(page_labels)>0:
            pp,pr,pf1,_ = precision_recall_fscore_support(page_labels, page_preds, average='binary', zero_division=0)
            out.update({'page_precision':pp,'page_recall':pr,'page_f1':pf1})
            if len(set(page_labels))>1 and len(page_probs)==len(page_labels):
                out['page_auroc']=roc_auc_score(page_labels, page_probs)
                out['page_ap']=average_precision_score(page_labels, page_probs)
        return out

    def _save(self, name: str):
        out = os.path.join(self.cfg.output_dir, name)
        os.makedirs(out, exist_ok=True)

        # Save PEFT-wrapped backbone (contains NER adapter)
        self.model.backbone.save_pretrained(os.path.join(out, "adapter_ner"))
        self.tok.save_pretrained(out)
        torch.save({
            'token_classifier': self.model.token_classifier.state_dict(),
            'page_classifier': (self.model.page_classifier.state_dict()
                                if hasattr(self.model,'page_classifier') else None),
            'config': self.cfg
        }, os.path.join(out, 'model_components.pt'))

        # vNER export with adapter merging
        vner_dir = os.path.join(out, "base_vNER")
        os.makedirs(vner_dir, exist_ok=True)
        
        # Merge adapters into base model
        merged_model = self.model.backbone.merge_and_unload()
        merged_model.save_pretrained(vner_dir, safe_serialization=True)
        self.tok.save_pretrained(vner_dir)
        logging.info(f"Exported merged vNER base to {vner_dir}")

        # Save manifest
        base = _get_base_model(self.model.backbone)
        _save_manifest(out, self.tok, base, self.model._ner_lora_cfg)

# =====================
# Main
# =====================
def main():
    import argparse
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    ap=argparse.ArgumentParser()
    ap.add_argument('--train-file', required=True)
    ap.add_argument('--val-file', required=True)
    ap.add_argument('--test-file', required=True)
    ap.add_argument('--output-dir', default='./ner_lora_model')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--adapter-lr', type=float, default=1e-4)
    ap.add_argument('--head-lr', type=float, default=2e-4)
    ap.add_argument('--encoder-lr', type=float, default=1e-5)
    ap.add_argument('--top-k-unfreeze', type=int, default=8)
    ap.add_argument('--max-batches-per-epoch', type=int, default=0)
    ap.add_argument('--max-length', type=int, default=3072)
    args=ap.parse_args()

    cfg = NERConfig(
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        adapter_lr=args.adapter_lr,
        head_lr=args.head_lr,
        encoder_lr=args.encoder_lr,
        top_k_unfreeze=args.top_k_unfreeze,
        max_batches_per_epoch=args.max_batches_per_epoch,
        max_length=args.max_length,
    )
    trainer = NERTrainer(cfg)
    trainer.train(args.train_file, args.val_file, args.test_file)

if __name__ == "__main__":
    main()

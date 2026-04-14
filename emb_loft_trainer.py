#!/usr/bin/env python
# Embeddings LoRA trainer on v0 (CUDA-only, AMP)
# - Mean-pool, InfoNCE (+ optional Triplet)
# - NEW: Memory queue for extra negatives (MoCo-lite)
# - Optional temperature schedule

import os, json, random, logging, hashlib, math
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

@dataclass
class Cfg:
    base_model: str = "thomas-sounack/BioClinical-ModernBERT-large"
    train_jsonl: str = ""
    output_dir: str = "./emb_v0"

    target_modules: List[str] = None   # default in parse_args
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    adapter_name: str = "embed"

    epochs: int = 4
    batch_size: int = 64
    grad_accum: int = 1
    max_length: Optional[int] = None
    lr_adapter: float = 1e-4
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.03
    temperature: float = 0.07
    temp_schedule: Optional[str] = None   # e.g., "0.10,0.08,0.07,0.07"
    use_triplet: bool = True
    triplet_margin: float = 0.35
    triplet_weight: float = 1.0

    # Memory queue
    queue_size: int = 4096

    workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 4
    seed: int = 42

def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(1) / mask.sum(1).clamp_min(1e-6)

def _sha_of_state_dict(m):
    h = hashlib.sha256()
    for t in m.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def _save_manifest(path, tokenizer, model_cfg, peft_cfg, base_model, adapter_name):
    mani = {
        "base_repo_or_dir": model_cfg._name_or_path,
        "model_type": getattr(model_cfg, "model_type", "unknown"),
        "base_hidden_size": base_model.config.hidden_size,
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_model_max_length": getattr(tokenizer, "model_max_length", None),
        "peft_target_modules": list(getattr(peft_cfg, "target_modules", [])),
        "peft_r": getattr(peft_cfg, "r", None),
        "peft_alpha": getattr(peft_cfg, "lora_alpha", None),
        "adapter_name": adapter_name,
        "base_sha": _sha_of_state_dict(base_model),
    }
    with open(os.path.join(path, "manifest.json"), "w") as f:
        json.dump(mani, f, indent=2)

class TripletJSONL(Dataset):
    def __init__(self, path: str):
        self.rows=[]
        with open(path,"r") as f:
            for line in f:
                if not line.strip(): continue
                obj=json.loads(line)
                if "anchor" in obj and "positive" in obj:
                    self.rows.append({"a":obj["anchor"], "p":obj["positive"], "n":obj.get("negative")})
        if not self.rows: raise ValueError(f"No usable rows in {path}")
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def make_collate(tokenizer: AutoTokenizer, max_len: int):
    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        a = tokenizer([b["a"] for b in batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        p = tokenizer([b["p"] for b in batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        out = {"a_ids":a["input_ids"], "a_mask":a["attention_mask"],
               "p_ids":p["input_ids"], "p_mask":p["attention_mask"]}
        if all(b["n"] is not None for b in batch):
            n = tokenizer([b["n"] for b in batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            out["n_ids"], out["n_mask"] = n["input_ids"], n["attention_mask"]
        else:
            out["n_ids"], out["n_mask"] = None, None
        return out
    return _collate

class MemoryQueue:
    def __init__(self, dim: int, max_size: int = 4096, device: str = "cuda"):
        self.dim, self.max_size, self.device = dim, max_size, device
        self.q = deque()
        self.n = 0
    def add(self, feats: torch.Tensor):
        feats = feats.detach().to(self.device)
        for i in range(feats.size(0)):
            self.q.append(feats[i])
            self.n += 1
            if self.n > self.max_size:
                self.q.popleft()
                self.n -= 1
    def get(self) -> Optional[torch.Tensor]:
        if self.n == 0: return None
        return torch.stack(list(self.q), dim=0)  # [M, D]

class EmbV0:
    def __init__(self, cfg: Cfg):
        self.cfg=cfg
        self.device=torch.device("cuda")
        set_seed(cfg.seed); torch.backends.cudnn.benchmark=True

        self.tok = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
        if self.tok.pad_token is None: self.tok.add_special_tokens({'pad_token':'[PAD]'})
        self.max_len = cfg.max_length or getattr(self.tok, "model_max_length", 8192)

        base = AutoModel.from_pretrained(cfg.base_model, trust_remote_code=True)
        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                          bias="none", target_modules=(cfg.target_modules or ["Wqkv","out_proj","Wi","Wo"]))
        self.model = get_peft_model(base, lcfg, adapter_name=cfg.adapter_name)
        self.model.set_adapter(cfg.adapter_name)
        try: self.model.resize_token_embeddings(len(self.tok))
        except Exception: pass

        for p in self.model.get_base_model().parameters(): p.requires_grad=False
        for n,p in self.model.named_parameters():
            if "lora_" in n: p.requires_grad=True

        self.model.to(self.device)
        self.scaler = torch.amp.GradScaler(device="cuda", enabled=True)

        self.ds = TripletJSONL(cfg.train_jsonl)
        collate = make_collate(self.tok, self.max_len)
        self.loader = DataLoader(self.ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                                 num_workers=cfg.workers, pin_memory=cfg.pin_memory,
                                 persistent_workers=cfg.persistent_workers if cfg.workers>0 else False,
                                 prefetch_factor=cfg.prefetch_factor if cfg.workers>0 else None)

        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW([{"params":trainable, "lr":cfg.lr_adapter, "weight_decay":cfg.weight_decay}])
        steps_per_epoch = max(1, len(self.loader)//cfg.grad_accum)
        total_steps = steps_per_epoch * cfg.epochs
        warmup_steps = int(total_steps*cfg.warmup_ratio)
        self.sched = get_cosine_schedule_with_warmup(self.opt, warmup_steps, total_steps)

        # optional temperature schedule
        self.temps = None
        if cfg.temp_schedule:
            self.temps = [float(x) for x in cfg.temp_schedule.split(",")]
            if len(self.temps) < cfg.epochs: self.temps += [self.temps[-1]]*(cfg.epochs-len(self.temps))

        os.makedirs(cfg.output_dir, exist_ok=True)

        # init memory queue
        self.mem_q = None  # lazily init after first batch (need hidden size)

    def _encode(self, ids, mask):
        out = self.model(input_ids=ids, attention_mask=mask)
        return mean_pool(out.last_hidden_state, mask).float()

    def _infonce(self, q, k_pos, t, neg_bank: Optional[torch.Tensor] = None):
        """Single-direction InfoNCE with extra negatives from memory bank."""
        q = F.normalize(q, dim=-1); k_pos = F.normalize(k_pos, dim=-1)
        if neg_bank is not None and neg_bank.numel() > 0:
            k_all = torch.cat([k_pos, neg_bank], dim=0)  # [B+M, D]
        else:
            k_all = k_pos
        logits = q @ k_all.t() / t  # [B, B+M]
        targets = torch.arange(q.size(0), device=q.device)
        return F.cross_entropy(logits, targets)

    def _triplet(self, a, p, n, m):
        a=F.normalize(a,dim=-1); p=F.normalize(p,dim=-1); n=F.normalize(n,dim=-1)
        pos=F.cosine_similarity(a,p); neg=F.cosine_similarity(a,n)
        return F.relu(m - pos + neg).mean()

    def train(self):
        logging.info("Training embeddings on v0 (with memory queue)")
        global_step=0
        for epoch in range(self.cfg.epochs):
            self.model.train()
            epoch_loss=0.0; batches=0; accum=0
            cur_temp = (self.temps[epoch] if self.temps else self.cfg.temperature)
            pbar=tqdm(self.loader, desc=f"Epoch {epoch+1}")

            for batch in pbar:
                a_ids=batch["a_ids"].to(self.device); a_mask=batch["a_mask"].to(self.device)
                p_ids=batch["p_ids"].to(self.device); p_mask=batch["p_mask"].to(self.device)
                n_ids=batch["n_ids"]; n_mask=batch["n_mask"]
                if n_ids is not None:
                    n_ids=n_ids.to(self.device); n_mask=n_mask.to(self.device)

                with torch.amp.autocast("cuda", torch.float16, enabled=True):
                    q=self._encode(a_ids,a_mask)
                    kp=self._encode(p_ids,p_mask)
                    if n_ids is not None:
                        kn=self._encode(n_ids,n_mask)
                    # init memory queue
                    if self.mem_q is None:
                        self.mem_q = MemoryQueue(dim=q.size(-1), max_size=self.cfg.queue_size, device=str(self.device))
                    neg_bank = self.mem_q.get()
                    loss=self._infonce(q, kp, cur_temp, neg_bank)
                    if self.cfg.use_triplet and n_ids is not None:
                        loss = loss + self.cfg.triplet_weight*self._triplet(q,kp,kn,self.cfg.triplet_margin)
                    loss = loss / self.cfg.grad_accum

                self.scaler.scale(loss).backward()
                accum+=1
                if accum==self.cfg.grad_accum:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0)
                    self.scaler.step(self.opt); self.scaler.update()
                    self.opt.zero_grad(set_to_none=True)
                    self.sched.step()
                    accum=0; global_step+=1
                    # update memory queue with current positives (and negatives if present)
                    with torch.no_grad():
                        self.mem_q.add(F.normalize(kp, dim=-1))
                        if n_ids is not None:
                            self.mem_q.add(F.normalize(kn, dim=-1))

                epoch_loss += loss.item()*self.cfg.grad_accum; batches+=1
                if batches%10==0:
                    mem=torch.cuda.memory_allocated()/1e9
                    pbar.set_postfix(loss=f"{epoch_loss/max(1,batches):.4f}", lr=f"{self.sched.get_last_lr()[0]:.2e}", mem=f"{mem:.1f}GB")
            logging.info(f"Epoch {epoch+1} mean loss: {epoch_loss/max(1,batches):.4f}")
            self._quick_eval()
            self._save(f"epoch_{epoch+1}")

        self._save("final")

    @torch.no_grad()
    def _quick_eval(self, ks: List[int] = [1,5,10]):
        self.model.eval()
        try: batch = next(iter(self.loader))
        except StopIteration: return
        a_ids=batch["a_ids"].to(self.device); a_mask=batch["a_mask"].to(self.device)
        p_ids=batch["p_ids"].to(self.device); p_mask=batch["p_mask"].to(self.device)
        with torch.amp.autocast("cuda", torch.float16, enabled=True):
            q=F.normalize(self._encode(a_ids,a_mask),dim=-1)
            k=F.normalize(self._encode(p_ids,p_mask),dim=-1)
            sims=q@k.t()
        ranks=sims.argsort(dim=-1,descending=True)
        res={}
        for K in ks:
            hits=(ranks[:,:K]==torch.arange(ranks.size(0),device=ranks.device).unsqueeze(1)).any(dim=1).float().mean().item()
            res[f"R@{K}"]=hits
        logging.info("Quick in-batch eval: "+", ".join(f"{k}={v:.3f}" for k,v in res.items()))

    def _save(self, name):
        out=os.path.join(self.cfg.output_dir,name)
        os.makedirs(out,exist_ok=True)
        self.model.save_pretrained(os.path.join(out, "adapter_embed"))
        self.tok.save_pretrained(out)
        base = self.model.get_base_model()
        _save_manifest(out, self.tok, base.config, self.model.peft_config[self.cfg.adapter_name], base, adapter_name=self.cfg.adapter_name)
        logging.info(f"Saved to {out}")

def parse_args():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--output-dir", default="./emb_v0")
    p.add_argument("--base-model", default="thomas-sounack/BioClinical-ModernBERT-large")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--lr-adapter", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--temp-schedule", type=str, default=None)
    p.add_argument("--use-triplet", action="store_true", default=True)
    p.add_argument("--triplet-margin", type=float, default=0.35)
    p.add_argument("--triplet-weight", type=float, default=1.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--target-modules", type=str, default="Wqkv,out_proj,Wi,Wo")
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args=p.parse_args()
    cfg=Cfg(
        base_model=args.base_model,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        lr_adapter=args.lr_adapter,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        temperature=args.temperature,
        temp_schedule=args.temp_schedule,
        use_triplet=args.use_triplet,
        triplet_margin=args.triplet_margin,
        triplet_weight=args.triplet_weight,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=args.target_modules.split(",") if args.target_modules else ["Wqkv","out_proj","Wi","Wo"],
        queue_size=args.queue_size,
        workers=args.workers, seed=args.seed
    )
    return cfg

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    cfg=parse_args()
    trainer=EmbV0(cfg); trainer.train()

if __name__=="__main__":
    main()

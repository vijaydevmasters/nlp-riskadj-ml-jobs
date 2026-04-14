#!/usr/bin/env python
# Embeddings continuation on vNER (CUDA-only, AMP)
# - Resume LoRA adapter trained on v0 OR create new adapter
# - Mean pooling; InfoNCE (+ optional Triplet)
# - GOLD curriculum (prefix), PSEUDO curriculum (prefix), gold↔pseudo mix per-step
# - KD schedule (e.g., 0.2,0.2,0.0,0.0)
# - Memory queue for extra negatives
# - Optional pseudo filtering if fields exist (span_conf / margin)

import os, json, math, random, logging, hashlib
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import PeftModel, LoraConfig, get_peft_model

# --------------------------- Config ---------------------------
@dataclass
class Cfg:
    base_vner_dir: str
    gold_jsonl: str
    output_dir: str = "./emb_on_vner"

    pseudo_jsonl: Optional[str] = None
    resume_adapter_dir: Optional[str] = None

    teacher_base_v0: Optional[str] = None
    teacher_adapter_dir: Optional[str] = None
    kd_schedule: Optional[str] = None   # e.g., "0.2,0.2,0.0,0.0" (takes precedence over kd_weight)
    kd_weight: float = 0.0              # used if kd_schedule is None

    target_modules: List[str] = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1

    epochs: int = 4
    batch_size: int = 64
    grad_accum: int = 1
    max_length: Optional[int] = None
    lr_adapter: float = 1e-4
    weight_decay: float = 1e-2
    warmup_ratio: float = 0.03
    temperature: float = 0.07
    temp_schedule: Optional[str] = "0.10,0.08,0.07,0.07"
    use_triplet: bool = True
    triplet_margin: float = 0.35
    triplet_weight: float = 1.0

    mix_schedule: str = "1.0,0.8,0.7,0.7"
    gold_curriculum: str = "0.25,0.50,0.75,1.00"
    pseudo_curriculum: str = "0.00,0.25,0.50,0.75"
    gold_sort: str = "file"            # or "difficulty"
    pseudo_sort: str = "file"          # or "difficulty"

    # optional pseudo filters (applied if fields exist in JSONL rows)
    min_pseudo_span_conf: Optional[float] = None  # e.g., 0.2
    min_pseudo_margin: Optional[float] = None     # e.g., 0.0

    # Memory queue
    queue_size: int = 4096

    workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 4
    seed: int = 42

# --------------------------- Utils ---------------------------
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

def _read_manifest(dirpath: str) -> Dict[str, Any]:
    p = os.path.join(dirpath, "manifest.json")
    if os.path.exists(p):
        with open(p,"r") as f: return json.load(f)
    return {}

# --------------------------- Dataset ---------------------------
class TripletJSONL(Dataset):
    """
    Each line: {"anchor":"...", "positive":"...", "negative":"...?","difficulty":<opt>, "span_conf":<opt>, "sim_pos":<opt>, "sim_neg_best":<opt>}
    sort="file": keep file order (assumed easy->hard)
    sort="difficulty": sort by item["difficulty"] ascending (None goes to end)
    Optional filters (if provided and fields exist): min_span_conf, min_margin
    """
    def __init__(self, path: str, sort: str = "file",
                 min_span_conf: Optional[float] = None,
                 min_margin: Optional[float] = None):
        self.rows=[]
        with open(path, "r") as f:
            for line in f:
                if not line.strip(): continue
                obj = json.loads(line)
                if "anchor" in obj and "positive" in obj:
                    self.rows.append({
                        "a": obj["anchor"],
                        "p": obj["positive"],
                        "n": obj.get("negative"),
                        "difficulty": obj.get("difficulty", None),
                        "span_conf": obj.get("span_conf", None),
                        "sim_pos": obj.get("sim_pos", None),
                        "sim_neg_best": obj.get("sim_neg_best", None),
                    })
        if not self.rows:
            raise ValueError(f"No usable rows in {path}")

        # Optional pre-filter
        if min_span_conf is not None:
            self.rows = [r for r in self.rows if (r["span_conf"] is None or r["span_conf"] >= min_span_conf)]
        if min_margin is not None:
            def margin(r):
                if r["sim_pos"] is None or r["sim_neg_best"] is None: return None
                return r["sim_pos"] - r["sim_neg_best"]
            self.rows = [r for r in self.rows if (margin(r) is None or margin(r) >= min_margin)]

        if sort == "difficulty":
            self.rows.sort(key=lambda r: (r["difficulty"] is None, r["difficulty"]))

    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

def make_collate(tokenizer: AutoTokenizer, max_len: int):
    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        a = tokenizer([b["a"] for b in batch], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt")
        p = tokenizer([b["p"] for b in batch], padding=True, truncation=True,
                      max_length=max_len, return_tensors="pt")
        out = {"a_ids": a["input_ids"], "a_mask": a["attention_mask"],
               "p_ids": p["input_ids"], "p_mask": p["attention_mask"]}
        if all(b["n"] is not None for b in batch):
            n = tokenizer([b["n"] for b in batch], padding=True, truncation=True,
                          max_length=max_len, return_tensors="pt")
            out["n_ids"], out["n_mask"] = n["input_ids"], n["attention_mask"]
        else:
            out["n_ids"], out["n_mask"] = None, None
        return out
    return _collate

class MemoryQueue:
    def __init__(self, dim: int, max_size: int = 4096, device: str = "cuda"):
        self.dim, self.max_size, self.device = dim, max_size, device
        self.q = deque(); self.n = 0
    def add(self, feats: torch.Tensor):
        feats = feats.detach().to(self.device)
        for i in range(feats.size(0)):
            self.q.append(feats[i])
            self.n += 1
            if self.n > self.max_size:
                self.q.popleft(); self.n -= 1
    def get(self) -> Optional[torch.Tensor]:
        if self.n == 0: return None
        return torch.stack(list(self.q), dim=0)

# --------------------------- Trainer ---------------------------
class EmbOnVNER:
    def __init__(self, cfg: Cfg):
        self.cfg=cfg
        self.device=torch.device("cuda")
        set_seed(cfg.seed); torch.backends.cudnn.benchmark=True

        self.tok = AutoTokenizer.from_pretrained(cfg.base_vner_dir, trust_remote_code=True)
        if self.tok.pad_token is None: self.tok.add_special_tokens({'pad_token':'[PAD]'})
        self.max_len = cfg.max_length or getattr(self.tok, "model_max_length", 8192)
        base = AutoModel.from_pretrained(cfg.base_vner_dir, trust_remote_code=True)

        if cfg.resume_adapter_dir:
            self.model = PeftModel.from_pretrained(base, cfg.resume_adapter_dir, is_trainable=True)
            try:
                name = next(iter(self.model.peft_config.keys()))
                self.model.set_adapter(name)
            except Exception:
                pass
        else:
            lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                              bias="none", target_modules=(cfg.target_modules or ["Wqkv","out_proj","Wi","Wo"]))
            self.model = get_peft_model(base, lcfg, adapter_name="embed")
            self.model.set_adapter("embed")

        try: self.model.resize_token_embeddings(len(self.tok))
        except Exception: pass

        for p in self.model.get_base_model().parameters(): p.requires_grad=False
        for n,p in self.model.named_parameters():
            if "lora_" in n: p.requires_grad=True

        self.model.to(self.device)
        self.scaler = torch.amp.GradScaler(device="cuda", enabled=True)

        # teacher (optional)
        self.teacher = None
        if (cfg.kd_schedule or cfg.kd_weight>0) and cfg.teacher_base_v0 and cfg.teacher_adapter_dir:
            t_base = AutoModel.from_pretrained(cfg.teacher_base_v0, trust_remote_code=True).to(self.device).eval()
            self.teacher = PeftModel.from_pretrained(t_base, cfg.teacher_adapter_dir, is_trainable=False).eval()
            for p in self.teacher.parameters(): p.requires_grad=False

        # datasets
        self.gold = TripletJSONL(cfg.gold_jsonl, sort=cfg.gold_sort)
        self.pseudo = TripletJSONL(
            cfg.pseudo_jsonl, sort=cfg.pseudo_sort,
            min_span_conf=cfg.min_pseudo_span_conf, min_margin=cfg.min_pseudo_margin
        ) if cfg.pseudo_jsonl else None

        # schedules
        self.mix = [float(x) for x in cfg.mix_schedule.split(",")]
        if len(self.mix) < cfg.epochs: self.mix += [self.mix[-1]]*(cfg.epochs - len(self.mix))
        self.gold_fracs = [float(x) for x in cfg.gold_curriculum.split(",")]
        if len(self.gold_fracs) < cfg.epochs: self.gold_fracs += [self.gold_fracs[-1]]*(cfg.epochs - len(self.gold_fracs))
        self.pseudo_fracs = [float(x) for x in cfg.pseudo_curriculum.split(",")]
        if len(self.pseudo_fracs) < cfg.epochs: self.pseudo_fracs += [self.pseudo_fracs[-1]]*(cfg.epochs - len(self.pseudo_fracs))
        self.kd_weights = None
        if cfg.kd_schedule:
            self.kd_weights = [float(x) for x in cfg.kd_schedule.split(",")]
            if len(self.kd_weights) < cfg.epochs: self.kd_weights += [0.0]*(cfg.epochs - len(self.kd_weights))
        self.temps = [float(x) for x in cfg.temp_schedule.split(",")] if cfg.temp_schedule else None
        if self.temps and len(self.temps) < cfg.epochs: self.temps += [self.temps[-1]]*(cfg.epochs - len(self.temps))

        collate = make_collate(self.tok, self.max_len)
        def _loader_prefix(ds: Dataset, L: int) -> Optional[DataLoader]:
            if L <= 0: return None
            L = min(L, len(ds))
            subset = Subset(ds, list(range(L)))
            return DataLoader(subset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                              num_workers=cfg.workers, pin_memory=cfg.pin_memory,
                              persistent_workers=cfg.persistent_workers if cfg.workers>0 else False,
                              prefetch_factor=cfg.prefetch_factor if cfg.workers>0 else None)
        self._gold_loader_for_prefix   = lambda L: _loader_prefix(self.gold, L)
        self._pseudo_loader_for_prefix = (lambda L: _loader_prefix(self.pseudo, L)) if self.pseudo else (lambda L: None)

        # opt/sched (steps from gold curriculum only)
        est_total_steps=0
        for frac in self.gold_fracs:
            active = max(1, int(len(self.gold) * frac))
            est_total_steps += max(1, math.ceil(active / cfg.batch_size)) // max(1, cfg.grad_accum)
        warmup_steps = int(est_total_steps * cfg.warmup_ratio)

        trainable=[p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW([{"params": trainable, "lr": cfg.lr_adapter, "weight_decay": cfg.weight_decay}])
        self.sched = get_cosine_schedule_with_warmup(self.opt, warmup_steps, est_total_steps)

        os.makedirs(cfg.output_dir, exist_ok=True)
        # manifests sanity
        vner_manifest = _read_manifest(cfg.base_vner_dir)
        old_manifest  = _read_manifest(cfg.resume_adapter_dir) if cfg.resume_adapter_dir else {}
        if vner_manifest and old_manifest:
            if vner_manifest.get("base_hidden_size") != old_manifest.get("base_hidden_size"):
                logging.warning("Hidden size mismatch between vNER base and old adapter.")
            if vner_manifest.get("tokenizer_vocab_size") != len(self.tok):
                logging.info("Tokenizer vocab differs; embeddings resized to current tokenizer.")

        # memory queue
        self.mem_q = None  # lazy init after first batch

    def _encode(self, ids, mask):
        out = self.model(input_ids=ids, attention_mask=mask)
        return mean_pool(out.last_hidden_state, mask).float()

    def _encode_teacher(self, ids, mask):
        out = self.teacher(input_ids=ids, attention_mask=mask)
        return mean_pool(out.last_hidden_state, mask).float()

    def _infonce(self, q, k_pos, t, neg_bank: Optional[torch.Tensor] = None):
        q = F.normalize(q, dim=-1); k_pos = F.normalize(k_pos, dim=-1)
        if neg_bank is not None and neg_bank.numel() > 0:
            k_all = torch.cat([k_pos, neg_bank], dim=0)
        else:
            k_all = k_pos
        logits = q @ k_all.t() / t
        targets = torch.arange(q.size(0), device=q.device)
        return F.cross_entropy(logits, targets)

    def _triplet(self, a, p, n, m):
        a=F.normalize(a,dim=-1); p=F.normalize(p,dim=-1); n=F.normalize(n,dim=-1)
        pos=F.cosine_similarity(a,p); neg=F.cosine_similarity(a,n)
        return F.relu(m - pos + neg).mean()

    def _kd(self, q_new, k_new, ids_a, mask_a, ids_p, mask_p):
        if self.teacher is None: return 0.0
        with torch.no_grad():
            tq = F.normalize(self._encode_teacher(ids_a, mask_a), dim=-1)
            tk = F.normalize(self._encode_teacher(ids_p, mask_p), dim=-1)
        kd_q = (1 - F.cosine_similarity(F.normalize(q_new,dim=-1), tq)).mean()
        kd_k = (1 - F.cosine_similarity(F.normalize(k_new,dim=-1), tk)).mean()
        return kd_q + kd_k

    def train(self):
        logging.info("Training embeddings continuation on vNER (curricula + mix + KD + memory queue)")
        global_step=0
        for epoch in range(self.cfg.epochs):
            gold_prob=float(self.mix[epoch]); pseudo_prob=max(0.0, 1.0-gold_prob)
            gold_prefix=max(1, int(len(self.gold) * self.gold_fracs[epoch]))
            gold_loader=self._gold_loader_for_prefix(gold_prefix)
            pseudo_loader=None
            if self.pseudo:
                pseudo_prefix=int(len(self.pseudo) * self.pseudo_fracs[epoch])
                pseudo_loader=self._pseudo_loader_for_prefix(pseudo_prefix) if pseudo_prefix>0 else None

            cur_kd = (self.kd_weights[epoch] if self.kd_weights is not None else self.cfg.kd_weight)
            cur_temp = (self.temps[epoch] if self.temps else self.cfg.temperature)

            logging.info(
                f"Epoch {epoch+1}: gold_prefix={gold_prefix}/{len(self.gold)} ({self.gold_fracs[epoch]*100:.1f}%), "
                f"pseudo_prefix={(pseudo_loader.dataset.__len__() if pseudo_loader else 0)}/{len(self.pseudo) if self.pseudo else 0} "
                f"({(self.pseudo_fracs[epoch]*100 if self.pseudo else 0):.1f}%), "
                f"mix gold={gold_prob:.2f} pseudo={pseudo_prob:.2f} | KD={cur_kd:.2f} T={cur_temp:.2f}"
            )

            self.model.train()
            gold_iter=iter(gold_loader)
            pseudo_iter=iter(pseudo_loader) if pseudo_loader is not None else None

            epoch_loss=0.0; batches=0; accum=0
            pbar=tqdm(range(len(gold_loader)), desc=f"Epoch {epoch+1}")
            for _ in pbar:
                use_pseudo = (pseudo_iter is not None) and (random.random() > gold_prob)
                batch = next(pseudo_iter) if use_pseudo else next(gold_iter, None)
                if batch is None:
                    gold_iter = iter(gold_loader)
                    batch = next(gold_iter)

                a_ids=batch["a_ids"].to(self.device, non_blocking=True)
                a_mask=batch["a_mask"].to(self.device, non_blocking=True)
                p_ids=batch["p_ids"].to(self.device, non_blocking=True)
                p_mask=batch["p_mask"].to(self.device, non_blocking=True)
                n_ids=batch["n_ids"]; n_mask=batch["n_mask"]
                if n_ids is not None:
                    n_ids=n_ids.to(self.device, non_blocking=True)
                    n_mask=n_mask.to(self.device, non_blocking=True)

                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                    q  = self._encode(a_ids,a_mask)
                    kp = self._encode(p_ids,p_mask)
                    if n_ids is not None:
                        kn = self._encode(n_ids,n_mask)

                    if self.mem_q is None:
                        self.mem_q = MemoryQueue(dim=q.size(-1), max_size=self.cfg.queue_size, device=str(self.device))
                    neg_bank = self.mem_q.get()

                    loss = self._infonce(q, kp, cur_temp, neg_bank)
                    if self.cfg.use_triplet and n_ids is not None:
                        loss = loss + self.cfg.triplet_weight*self._triplet(q,kp,kn,self.cfg.triplet_margin)
                    if cur_kd > 0 and self.teacher is not None:
                        loss = loss + cur_kd * self._kd(q, kp, a_ids, a_mask, p_ids, p_mask)

                    loss = loss / self.cfg.grad_accum

                self.scaler.scale(loss).backward()
                accum+=1
                if accum==self.cfg.grad_accum:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.opt); self.scaler.update()
                    self.opt.zero_grad(set_to_none=True)
                    self.sched.step()
                    accum=0; global_step+=1

                    with torch.no_grad():
                        self.mem_q.add(F.normalize(kp, dim=-1))
                        if n_ids is not None:
                            self.mem_q.add(F.normalize(kn, dim=-1))

                epoch_loss += loss.item()*self.cfg.grad_accum; batches+=1
                if batches%10==0:
                    mem=torch.cuda.memory_allocated()/1e9
                    pbar.set_postfix(loss=f"{epoch_loss/max(1,batches):.4f}",
                                     lr=f"{self.sched.get_last_lr()[0]:.2e}",
                                     mem=f"{mem:.1f}GB")

            logging.info(f"Epoch {epoch+1} mean loss: {epoch_loss/max(1,batches):.4f}")
            self._quick_eval()
            self._save(f"epoch_{epoch+1}")

        self._save("final")

    @torch.no_grad()
    def _quick_eval(self, ks: List[int] = [1,5,10]):
        self.model.eval()
        prefix = max(1, int(len(self.gold) * self.gold_fracs[0]))
        loader = self._gold_loader_for_prefix(prefix)
        if loader is None: return
        try:
            batch = next(iter(loader))
        except StopIteration:
            return
        a_ids=batch["a_ids"].to(self.device); a_mask=batch["a_mask"].to(self.device)
        p_ids=batch["p_ids"].to(self.device); p_mask=batch["p_mask"].to(self.device)
        with torch.amp.autocast("cuda", torch.float16, enabled=True):
            q=F.normalize(self._encode(a_ids,a_mask), dim=-1)
            k=F.normalize(self._encode(p_ids,p_mask), dim=-1)
            sims=q@k.t()
        ranks=sims.argsort(dim=-1, descending=True)
        res={}
        for K in ks:
            hits=(ranks[:,:K] == torch.arange(ranks.size(0), device=ranks.device).unsqueeze(1)).any(dim=1).float().mean().item()
            res[f"R@{K}"]=hits
        logging.info("Quick in-batch eval: " + ", ".join(f"{k}={v:.3f}" for k,v in res.items()))

    def _save(self, name: str):
        out=os.path.join(self.cfg.output_dir,name)
        os.makedirs(out, exist_ok=True)
        self.model.save_pretrained(os.path.join(out, "adapter_embed"))
        self.tok.save_pretrained(out)
        base = self.model.get_base_model()
        peft_cfg = next(iter(self.model.peft_config.values()))
        mani = {
            "base_repo_or_dir": self.cfg.base_vner_dir,
            "model_type": getattr(base.config,"model_type","unknown"),
            "base_hidden_size": base.config.hidden_size,
            "tokenizer_vocab_size": len(self.tok),
            "tokenizer_model_max_length": getattr(self.tok,"model_max_length", None),
            "peft_target_modules": list(getattr(peft_cfg,"target_modules",[])),
            "peft_r": getattr(peft_cfg,"r",None),
            "peft_alpha": getattr(peft_cfg,"lora_alpha",None),
            "adapter_name": next(iter(self.model.peft_config.keys()), "embed"),
            "base_sha": _sha_of_state_dict(base),
            "continued_from_adapter": self.cfg.resume_adapter_dir,
            "mix_schedule": self.cfg.mix_schedule,
            "gold_curriculum": self.cfg.gold_curriculum,
            "pseudo_curriculum": self.cfg.pseudo_curriculum,
            "gold_sort": self.cfg.gold_sort,
            "pseudo_sort": self.cfg.pseudo_sort,
            "kd_schedule": self.cfg.kd_schedule,
            "temp_schedule": self.cfg.temp_schedule,
            "min_pseudo_span_conf": self.cfg.min_pseudo_span_conf,
            "min_pseudo_margin": self.cfg.min_pseudo_margin,
        }
        with open(os.path.join(out,"manifest.json"),"w") as f:
            json.dump(mani,f,indent=2)
        logging.info(f"Saved to {out}")

# --------------------------- CLI ---------------------------
def parse_args():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--base-vner", required=True)
    p.add_argument("--gold-jsonl", required=True)
    p.add_argument("--pseudo-jsonl", default=None)
    p.add_argument("--resume-adapter", default=None)
    p.add_argument("--teacher-base-v0", default=None)
    p.add_argument("--teacher-adapter", default=None)
    p.add_argument("--kd-schedule", type=str, default=None)
    p.add_argument("--kd-weight", type=float, default=0.0)
    p.add_argument("--output-dir", default="./emb_on_vner")

    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--lr-adapter", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--temp-schedule", type=str, default="0.10,0.08,0.07,0.07")
    p.add_argument("--use-triplet", action="store_true", default=True)
    p.add_argument("--triplet-margin", type=float, default=0.35)
    p.add_argument("--triplet-weight", type=float, default=1.0)

    p.add_argument("--mix-schedule", type=str, default="1.0,0.8,0.7,0.7")
    p.add_argument("--gold-curriculum", type=str, default="0.25,0.50,0.75,1.00")
    p.add_argument("--pseudo-curriculum", type=str, default="0.00,0.25,0.50,0.75")
    p.add_argument("--gold-sort", type=str, default="file", choices=["file","difficulty"])
    p.add_argument("--pseudo-sort", type=str, default="file", choices=["file","difficulty"])
    p.add_argument("--min-pseudo-span-conf", type=float, default=None)
    p.add_argument("--min-pseudo-margin", type=float, default=None)

    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--target-modules", type=str, default="Wqkv,out_proj,Wi,Wo")
    p.add_argument("--queue-size", type=int, default=4096)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args=p.parse_args()
    cfg=Cfg(
        base_vner_dir=args.base_vner,
        gold_jsonl=args.gold_jsonl,
        pseudo_jsonl=args.pseudo_jsonl,
        resume_adapter_dir=args.resume_adapter,
        teacher_base_v0=args.teacher_base_v0,
        teacher_adapter_dir=args.teacher_adapter,
        kd_schedule=args.kd_schedule,
        kd_weight=args.kd_weight,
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
        mix_schedule=args.mix_schedule,
        gold_curriculum=args.gold_curriculum,
        pseudo_curriculum=args.pseudo_curriculum,
        gold_sort=args.gold_sort,
        pseudo_sort=args.pseudo_sort,
        min_pseudo_span_conf=args.min_pseudo_span_conf,
        min_pseudo_margin=args.min_pseudo_margin,
        lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=args.target_modules.split(",") if args.target_modules else ["Wqkv","out_proj","Wi","Wo"],
        queue_size=args.queue_size,
        workers=args.workers,
        seed=args.seed,
    )
    return cfg

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
    cfg=parse_args()
    trainer=EmbOnVNER(cfg); trainer.train()

if __name__=="__main__":
    main()

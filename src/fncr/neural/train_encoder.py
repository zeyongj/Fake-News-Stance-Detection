"""Fine-tune a pre-trained encoder (BERT / RoBERTa / DeBERTa-v3 / ModernBERT ...) on FNC-1.

Everything the 2021 project lacked is a flag here: headline-body *pair* input, dynamic
padding, a body-grouped dev split, macro-F1 model selection, class-weighted or focal
loss, two-stage training (``--stage related``), headline-guided evidence selection for
long bodies, multiple seeds, and knowledge distillation from saved teacher logits.

A plain PyTorch loop is used on purpose (no Trainer), so it does not depend on the
Trainer API of one transformers version.

Example (Colab, one GPU):
    python -m fncr.neural.train_encoder --model roberta-large --seed 0 --out runs/roberta-large-s0
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

from .. import LABEL2ID, LABELS
from ..contrast import FLIP, build_contrast, negate
from ..data import grouped_split, load_arc, load_fnc
from ..metrics import all_metrics
from .selection import select_evidence

UNREL = LABEL2ID["unrelated"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, enc, labels, teacher=None):
        self.enc, self.labels, self.teacher = enc, labels, teacher

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        item["idx"] = i
        return item


def encode(tok, df, max_length, evidence_budget, concat_input=False):
    bodies = df["body"].tolist()
    if evidence_budget:
        bodies = [select_evidence(h, b, evidence_budget) for h, b in zip(df["headline"], bodies)]
    if concat_input:  # the 2021 input: one string "headline[SEP]body", all segment ids 0
        return tok([h + "[SEP]" + b for h, b in zip(df["headline"], bodies)], truncation=True, max_length=max_length)
    return tok(df["headline"].tolist(), bodies, truncation="only_second", max_length=max_length)


def augment_with_negation(df, prob, seed):
    """Add negated-headline copies of related training pairs (agree <-> disagree, discuss stays)."""
    rng = np.random.default_rng(seed)
    extra = []
    for _, r in df[df["stance"].isin(list(FLIP))].iterrows():
        neg = negate(r["headline"])
        if neg is not None and rng.random() < prob:
            stance = FLIP[r["stance"]]
            extra.append({**r.to_dict(), "headline": neg, "stance": stance, "label": LABEL2ID[stance]})
    if not extra:
        return df
    import pandas as pd
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


def focal_loss(logits, y, weight=None, gamma=2.0):
    logp = F.log_softmax(logits, -1)
    ce = F.nll_loss(logp, y, weight=weight, reduction="none")
    pt = logp.gather(1, y[:, None]).squeeze(1).exp()
    return ((1 - pt) ** gamma * ce).mean()


def make_loader(ds, collate, bs, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    def coll(batch):
        idx = torch.tensor([b.pop("idx") for b in batch])
        out = collate(batch)
        out["idx"] = idx
        return out
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, collate_fn=coll, generator=g)


@torch.no_grad()
def predict(model, loader, device, amp_dtype):
    model.eval()
    out = []
    for batch in loader:
        batch.pop("idx")
        batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out.append(model(**batch).logits.float().cpu())
    return torch.cat(out).numpy()


def to_full4(logits, label_ids):
    """Map logits over a label subset to a 4-way probability matrix."""
    p = torch.softmax(torch.tensor(logits), -1).numpy()
    full = np.zeros((len(p), 4), dtype=np.float32)
    full[:, label_ids] = p
    return full


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default="data/fnc-1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="weighted_ce")
    ap.add_argument("--stage", choices=["all", "related"], default="all",
                    help="'related' trains the stage-2 agree/disagree/discuss model on related pairs only")
    ap.add_argument("--evidence_budget", type=int, default=0, help="words kept by headline-guided selection; 0 = off")
    ap.add_argument("--augment_negation", type=float, default=0.0,
                    help="probability of adding a negated-headline copy of each related training pair")
    ap.add_argument("--keep_body_end", action="store_true", help="truncate the start of long bodies instead of the end")
    ap.add_argument("--eval_arc", action="store_true", help="also score the ARC test set (cross-dataset)")
    ap.add_argument("--concat_input", action="store_true", help="ablation: the 2021 single-string input")
    ap.add_argument("--teacher_dir", default=None, help="directory with teacher train_probs.npy for distillation")
    ap.add_argument("--kd_alpha", type=float, default=0.5)
    ap.add_argument("--kd_T", type=float, default=2.0)
    ap.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N train/dev/test rows")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[a.precision] if device.type == "cuda" else None

    train_all, test = load_fnc(a.data_dir)
    sp = grouped_split(train_all, seed=a.seed)
    tr, dv = train_all.iloc[sp.train_idx].reset_index(drop=True), train_all.iloc[sp.dev_idx].reset_index(drop=True)
    label_ids = list(range(4))
    if a.stage == "related":
        label_ids = [LABEL2ID[l] for l in LABELS if l != "unrelated"]
        tr, dv = tr[tr.label != UNREL].reset_index(drop=True), dv[dv.label != UNREL].reset_index(drop=True)
    if a.limit:
        tr, dv, test = tr.head(a.limit), dv.head(a.limit), test.head(a.limit)
    if a.augment_negation:
        assert not a.teacher_dir, "negation augmentation changes the training rows; do not combine with --teacher_dir"
        n0 = len(tr)
        tr = augment_with_negation(tr, a.augment_negation, a.seed)
        print(f"negation augmentation: {n0} -> {len(tr)} training pairs")
    remap = {g: i for i, g in enumerate(label_ids)}
    y_tr = tr["label"].map(remap).to_numpy()
    y_dv = dv["label"].map(remap).to_numpy()

    teacher = None
    if a.teacher_dir:
        teacher = np.load(os.path.join(a.teacher_dir, "train_probs.npy"))[:, label_ids]
        assert len(teacher) == len(tr), "teacher must be run with the same --seed/--stage/--limit"
        has_t = ~np.isnan(teacher).any(1)          # LLM teachers may leave some rows unanswered
        teacher = np.where(has_t[:, None], teacher, 1.0)
        teacher = torch.tensor(teacher / teacher.sum(1, keepdims=True), dtype=torch.float)
        teacher_mask = torch.tensor(has_t, dtype=torch.float)

    tok = AutoTokenizer.from_pretrained(a.model)
    if a.keep_body_end:
        tok.truncation_side = "left"
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(label_ids), ignore_mismatched_sizes=True)  # also allows NLI-tuned checkpoints.to(device)
    collate = DataCollatorWithPadding(tok)
    ds = {n: PairDataset(encode(tok, d, a.max_length, a.evidence_budget, a.concat_input), y)
          for n, d, y in [("train", tr, y_tr), ("dev", dv, y_dv),
                          ("test", test, np.zeros(len(test), dtype=int))]}
    train_loader = make_loader(ds["train"], collate, a.batch_size, True, a.seed)
    eval_loaders = {n: make_loader(ds[n], collate, a.batch_size * 4, False, a.seed) for n in ("train", "dev", "test")}

    counts = np.bincount(y_tr, minlength=len(label_ids)).astype(float)
    weight = torch.tensor(counts.sum() / (len(label_ids) * np.maximum(counts, 1)), dtype=torch.float, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = math.ceil(len(train_loader) * a.epochs / a.grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * steps), steps)
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    best, best_state, history, step = -1.0, None, [], 0
    n_epochs = math.ceil(a.epochs)
    t0 = time.time()
    for ep in range(n_epochs):
        model.train()
        for it, batch in enumerate(train_loader):
            if ep + it / len(train_loader) >= a.epochs:
                break
            idx = batch.pop("idx")
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(**batch).logits.float()
            if a.loss == "ce":
                loss = F.cross_entropy(logits, y)
            elif a.loss == "weighted_ce":
                loss = F.cross_entropy(logits, y, weight=weight)
            else:
                loss = focal_loss(logits, y, weight=weight)
            if teacher is not None:
                t = teacher[idx].to(device).clamp_min(1e-8)
                w = teacher_mask[idx].to(device)
                kd_row = F.kl_div(F.log_softmax(logits / a.kd_T, -1), (t.log() / a.kd_T).softmax(-1),
                                  reduction="none").sum(-1)
                kd = (kd_row * w).sum() / w.sum().clamp_min(1.0) * a.kd_T ** 2
                loss = (1 - a.kd_alpha) * loss + a.kd_alpha * kd
            scaler.scale(loss / a.grad_accum).backward()
            if (it + 1) % a.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
        dev_logits = predict(model, eval_loaders["dev"], device, amp_dtype)
        pred = np.array(label_ids)[dev_logits.argmax(1)]
        m = all_metrics(dv["label"].to_numpy(), pred)
        # model selection on macro-F1 over the classes this model predicts (3 in stage 2)
        m["macro_f1_sel"] = float(np.mean([m[f"f1_{LABELS[i]}"] for i in label_ids]))
        history.append({"epoch": ep + 1, "step": step, "elapsed_s": round(time.time() - t0), **m})
        print(json.dumps(history[-1]))
        if m["macro_f1_sel"] > best:
            best, best_state = m["macro_f1"], copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

    model.load_state_dict(best_state)
    probs = {n: to_full4(predict(model, eval_loaders[n], device, amp_dtype), label_ids) for n in ("train", "dev", "test")}
    for n, p in probs.items():
        np.save(os.path.join(a.out, f"{n}_probs.npy"), p)
    if a.stage == "all":  # negation contrast set (rows aligned with results/contrast_negation_test.csv)
        cs = build_contrast(test)
        cs_loader = make_loader(PairDataset(encode(tok, cs, a.max_length, a.evidence_budget, a.concat_input),
                                            np.zeros(len(cs), dtype=int)), collate, a.batch_size * 4, False, a.seed)
        np.save(os.path.join(a.out, "contrast_probs.npy"), to_full4(predict(model, cs_loader, device, amp_dtype), label_ids))
    if a.eval_arc and a.stage == "all":
        _, arc_te = load_arc()
        if a.limit:
            arc_te = arc_te.head(a.limit)
        arc_loader = make_loader(PairDataset(encode(tok, arc_te, a.max_length, a.evidence_budget, a.concat_input),
                                             np.zeros(len(arc_te), dtype=int)), collate, a.batch_size * 4, False, a.seed)
        arc_probs = to_full4(predict(model, arc_loader, device, amp_dtype), label_ids)
        np.save(os.path.join(a.out, "arc_test_probs.npy"), arc_probs)
    result = {"args": vars(a), "history": history, "best_dev_macro_f1": best,
              "n_train": len(tr), "n_dev": len(dv), "n_test": len(test), "torch": torch.__version__}
    if a.stage == "all" and not a.limit:
        result["test"] = all_metrics(test["label"].to_numpy(), probs["test"].argmax(1))
        if a.eval_arc:
            result["arc_test"] = all_metrics(arc_te["label"].to_numpy(), arc_probs.argmax(1))
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("done", json.dumps(result.get("test", {})))


if __name__ == "__main__":
    main()

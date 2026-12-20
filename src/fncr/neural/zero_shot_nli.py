"""Zero-shot NLI transfer baseline (no training).

An off-the-shelf NLI model reads the body as premise and the headline as hypothesis:
entailment -> agree, contradiction -> disagree, neutral -> discuss.  NLI has no notion of
"unrelated", so relatedness comes either from the classical stage-1 model
(results/probs_test_two_stage_seed0.npy) or, to isolate stance, from the gold labels
("oracle relatedness").  Runs on a free Colab T4.

    python -m fncr.neural.zero_shot_nli --model cross-encoder/nli-deberta-v3-base --out runs/nli-deberta-v3-base
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .. import LABEL2ID, LABELS
from ..contrast import build_contrast
from ..data import load_arc, load_fnc
from ..metrics import all_metrics
from .selection import select_evidence

UNREL = LABEL2ID["unrelated"]
NLI_TO_STANCE = {"entail": "agree", "contradict": "disagree", "neutral": "discuss"}


def nli_columns(id2label: dict, label_order: str | None = None) -> list[int]:
    """Column index of the NLI head for agree, disagree, discuss (in that order)."""
    if label_order:
        names = [x.strip().lower() for x in label_order.split(",")]
    else:
        names = [str(id2label[i]).lower() for i in range(len(id2label))]
    cols = {}
    for i, n in enumerate(names):
        for key, stance in NLI_TO_STANCE.items():
            if n.startswith(key):
                cols[stance] = i
    if len(cols) != 3:
        raise ValueError(f"cannot map NLI labels {names}; pass --label_order, e.g. contradiction,entailment,neutral")
    return [cols["agree"], cols["disagree"], cols["discuss"]]


@torch.no_grad()
def stance_probs(model, tok, df, cols, max_length, batch_size, evidence_budget, device):
    out = []
    for k in range(0, len(df), batch_size):
        part = df.iloc[k:k + batch_size]
        prem = [select_evidence(h, b, evidence_budget) if evidence_budget else str(b) for h, b in zip(part["headline"], part["body"])]
        enc = tok(prem, list(part["headline"]), truncation="only_first", max_length=max_length,
                  padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**enc).logits.float()
        out.append(torch.softmax(logits[:, cols], -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 3))


def combine(stance3, p_unrel):
    p = np.zeros((len(stance3), 4), dtype=np.float32)
    p[:, :3] = stance3 * (1 - p_unrel)[:, None]
    p[:, UNREL] = p_unrel
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cross-encoder/nli-deberta-v3-base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label_order", default=None, help="NLI head labels in column order if the config lacks names")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--evidence_budget", type=int, default=300)
    ap.add_argument("--relatedness_probs", default="results/probs_test_two_stage_seed0.npy")
    ap.add_argument("--eval_arc", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model).to(device).eval()
    cols = nli_columns(model.config.id2label, a.label_order)

    _, test = load_fnc()
    if a.limit:
        test = test.head(a.limit)
    s3 = stance_probs(model, tok, test, cols, a.max_length, a.batch_size, a.evidence_budget, device)
    gold_unrel = (test["label"].to_numpy() == UNREL).astype(np.float32)
    p_unrel = np.load(a.relatedness_probs)[: len(test), UNREL] if os.path.exists(a.relatedness_probs) else gold_unrel
    probs = combine(s3, p_unrel)
    probs_oracle = combine(s3, gold_unrel)
    np.save(os.path.join(a.out, "test_probs.npy"), probs)
    np.save(os.path.join(a.out, "test_probs_oracle_relatedness.npy"), probs_oracle)
    rel = gold_unrel == 0
    res = {"args": vars(a), "columns_agree_disagree_discuss": cols,
           "test_with_classical_relatedness": all_metrics(test["label"], probs.argmax(1)),
           "test_with_oracle_relatedness": all_metrics(test["label"], probs_oracle.argmax(1)),
           "related_only_macro_f1_3class": float(np.mean([all_metrics(test["label"][rel], probs_oracle[rel].argmax(1))[f"f1_{l}"]
                                                          for l in LABELS[:3]]))}
    cs = build_contrast(load_fnc()[1])
    if a.limit:
        cs = cs.head(a.limit)
    cs3 = stance_probs(model, tok, cs, cols, a.max_length, a.batch_size, a.evidence_budget, device)
    np.save(os.path.join(a.out, "contrast_probs.npy"), combine(cs3, np.zeros(len(cs), dtype=np.float32)))
    if a.eval_arc:
        _, arc = load_arc()
        if a.limit:
            arc = arc.head(a.limit)
        a3 = stance_probs(model, tok, arc, cols, a.max_length, a.batch_size, a.evidence_budget, device)
        pa = combine(a3, (arc["label"].to_numpy() == UNREL).astype(np.float32))
        np.save(os.path.join(a.out, "arc_test_probs_oracle_relatedness.npy"), pa)
        res["arc_test_with_oracle_relatedness"] = all_metrics(arc["label"], pa.argmax(1))
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()

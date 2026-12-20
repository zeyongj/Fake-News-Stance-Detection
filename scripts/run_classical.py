"""All CPU experiments reported in paper/draft.md.  Every number in results/ comes from here.

    python scripts/run_classical.py --all
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fncr import LABELS, LABEL2ID  # noqa: E402
from fncr.classical import Bow2021Fixed, FeatureGBDT, PairTfidfLR, TwoStage  # noqa: E402
from fncr.contrast import build_contrast  # noqa: E402
from fncr.data import grouped_split, leakage_report, load_arc, load_fnc, row_random_split  # noqa: E402
from fncr.decision import apply_log_bias, argmax_rule, fnc_optimal, tune_log_bias  # noqa: E402
from fncr.features import tokens  # noqa: E402
from fncr.metrics import all_metrics, cluster_bootstrap, expected_calibration_error, paired_cluster_bootstrap_diff  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
LEGACY_DIR = os.path.join(os.path.dirname(__file__), "..", "legacy_2021", "output")
LEGACY_PREDICTIONS = ["BERT.csv", "BernoulliNB_with_CountVectorizer.csv", "BernoulliNB_with_TfidfVectorizer.csv",
                      "LogisticRegression_with_CountVectorizer.csv", "LogisticRegression_with_TfidfVectorizer.csv"]
SEEDS = [0, 1, 2]
SYSTEMS = {"bow_2021_fixed": Bow2021Fixed, "feat_gbdt": FeatureGBDT, "pair_tfidf_lr": PairTfidfLR, "two_stage": TwoStage}


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=2)
    print(f"wrote results/{name}")


def r4(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def exp_reproduce_2021(train, test):
    out = {}
    for f in LEGACY_PREDICTIONS:
        pred = pd.read_csv(os.path.join(LEGACY_DIR, f))["Stance"]
        m = all_metrics(test["stance"], pred)
        m["macro_f1_ci95"] = cluster_bootstrap(test["stance"], pred, test["body_id"], "macro_f1")
        m["fnc_ci95"] = cluster_bootstrap(test["stance"], pred, test["body_id"], "fnc")
        out[f[:-4]] = r4(m)
    # degenerate reference systems
    g = test["stance"].to_numpy()
    out["REF_all_unrelated"] = r4(all_metrics(g, np.full(len(g), "unrelated")))
    out["REF_oracle_relatedness_all_discuss"] = r4(all_metrics(g, np.where(g == "unrelated", "unrelated", "discuss")))
    save("reproduce_2021.json", out)


def exp_leakage(train, test):
    out = {}
    for split_name, fn in [("row_random_2021", row_random_split), ("grouped_by_body", grouped_split)]:
        s = fn(train, seed=0)
        rep = leakage_report(train, s)
        tr, dv = train.iloc[s.train_idx], train.iloc[s.dev_idx]
        for sys_name in ["bow_2021_fixed", "feat_gbdt"]:
            m = SYSTEMS[sys_name]().fit(tr, seed=0)
            dev = all_metrics(dv["label"], argmax_rule(m.predict_proba(dv)))
            tst = all_metrics(test["label"], argmax_rule(m.predict_proba(test)))
            out[f"{split_name}/{sys_name}"] = {"leakage": rep, "dev": r4(dev), "test": r4(tst),
                                               "dev_minus_test_macro_f1": round(dev["macro_f1"] - tst["macro_f1"], 4)}
            print(split_name, sys_name, round(dev["macro_f1"], 4), round(tst["macro_f1"], 4))
    save("leakage.json", out)


def exp_main(train, test, systems=None):
    systems = systems or list(SYSTEMS)
    rows, store = [], {}
    for sys_name in systems:
        for seed in SEEDS:
            t0 = time.time()
            s = grouped_split(train, seed=seed)
            tr, dv = train.iloc[s.train_idx], train.iloc[s.dev_idx]
            m = SYSTEMS[sys_name]().fit(tr, seed=seed)
            pdv, pte = m.predict_proba(dv), m.predict_proba(test)
            bias = tune_log_bias(pdv, dv["label"].to_numpy(), "macro_f1")
            rules = {"argmax": argmax_rule(pte), "fnc_bayes": fnc_optimal(pte), "macro_f1_tuned": apply_log_bias(pte, bias)}
            for rule, pred in rules.items():
                mt = all_metrics(test["label"], pred)
                mt.update(system=sys_name, seed=seed, rule=rule,
                          dev_macro_f1=all_metrics(dv["label"], argmax_rule(pdv))["macro_f1"],
                          ece=expected_calibration_error(test["label"], pte))
                rows.append(mt)
            if seed == 0:
                store[sys_name] = pte
                np.save(os.path.join(OUT, f"probs_test_{sys_name}_seed0.npy"), pte.astype(np.float32))
            print(sys_name, seed, f"{time.time() - t0:.0f}s", round(rows[-3]["macro_f1"], 4))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "main_classical_runs.csv"), index=False)
    cols = ["fnc", "macro_f1", "f1_agree", "f1_disagree", "f1_discuss", "f1_unrelated", "accuracy", "ece"]
    agg = df.groupby(["system", "rule"])[cols].agg(["mean", "std"]).round(4)
    agg.to_csv(os.path.join(OUT, "main_classical_summary.csv"))
    ci = {}
    for sys_name, pte in store.items():
        pred = argmax_rule(pte)
        ci[sys_name] = {"macro_f1_ci95": cluster_bootstrap(test["label"], pred, test["body_id"], "macro_f1"),
                        "fnc_ci95": cluster_bootstrap(test["label"], pred, test["body_id"], "fnc")}
    save("main_classical_ci_seed0.json", ci)
    print(agg)


def exp_artifacts(train, test):
    """Headline-only / body-only stance among related pairs (hypothesis-only style probe)
    and label-conditional PMI of headline words."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    rel_tr, rel_te = train[train["stance"] != "unrelated"], test[test["stance"] != "unrelated"]
    out = {}
    lab3 = [0, 1, 2]
    def mf1(y, p):
        from sklearn.metrics import f1_score
        return float(f1_score(y, p, labels=lab3, average="macro"))
    maj = Counter(rel_tr["label"]).most_common(1)[0][0]
    out["majority_related3_macro_f1"] = round(mf1(rel_te["label"], np.full(len(rel_te), maj)), 4)
    for view in ["headline", "body"]:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = vec.fit_transform(rel_tr[view])
        m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, rel_tr["label"])
        out[f"{view}_only_related3_macro_f1"] = round(mf1(rel_te["label"], m.predict(vec.transform(rel_te[view]))), 4)
    # PMI of headline unigrams with each related label (train, unique headline-label pairs)
    uniq = rel_tr.drop_duplicates(["headline", "stance"])
    cnt, lab_cnt, joint = Counter(), Counter(uniq["stance"]), Counter()
    for h, st in zip(uniq["headline"], uniq["stance"]):
        for w in set(tokens(h)):
            cnt[w] += 1
            joint[(w, st)] += 1
    N = len(uniq)
    pmi = {}
    for st in ["agree", "disagree", "discuss"]:
        sc = []
        for w, c in cnt.items():
            if c >= 15 and joint[(w, st)] > 0:
                sc.append((w, math.log((joint[(w, st)] / N) / ((c / N) * (lab_cnt[st] / N))), joint[(w, st)], c))
        pmi[st] = [dict(word=w, pmi=round(p, 3), with_label=j, total=c) for w, p, j, c in sorted(sc, key=lambda x: -x[1])[:15]]
    out["headline_pmi_top15"] = pmi
    # truncation proxy: share of bodies whose headline+body exceeds N words
    lens = test.drop_duplicates("body_id")["body"].map(lambda b: len(str(b).split()))
    out["test_body_words"] = {"median": float(lens.median()), "p90": float(lens.quantile(0.9)),
                              "share_over_350_words": round(float((lens > 350).mean()), 4)}
    save("artifacts.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "headline_pmi_top15"}, indent=1))


def exp_contrast(train, test):
    cs = build_contrast(test)
    out = {"n_pairs": int(len(cs)), "by_orig_stance": dict(Counter(cs["stance_orig"]))}
    s = grouped_split(train, seed=0)
    for sys_name in ["feat_gbdt", "pair_tfidf_lr", "two_stage"]:
        m = SYSTEMS[sys_name]().fit(train.iloc[s.train_idx], seed=0)
        orig = test.loc[cs["orig_index"]].reset_index(drop=True)
        p0, p1 = argmax_rule(m.predict_proba(orig)), argmax_rule(m.predict_proba(cs))
        per = {}
        for st in ["agree", "disagree", "discuss"]:
            m = (cs["stance_orig"] == st).to_numpy()
            per[st] = {"n": int(m.sum()), "prediction_changed": round(float((p0[m] != p1[m]).mean()), 4),
                       "acc_negated_mapped": round(float((p1[m] == cs["label"].to_numpy()[m]).mean()), 4)}
        out[sys_name] = {"by_orig_stance": per, "prediction_changed": round(float((p0 != p1).mean()), 4),
                         "acc_on_original": round(float((p0 == orig["label"].to_numpy()).mean()), 4),
                         "acc_on_negated_mapped_labels": round(float((p1 == cs["label"].to_numpy()).mean()), 4)}
    cs[["orig_index", "body_id", "headline_orig", "headline", "stance_orig", "stance"]].to_csv(
        os.path.join(OUT, "contrast_negation_test.csv"), index=False)
    save("contrast.json", out)
    print(json.dumps(out, indent=1))


def exp_error_2021(train, test):
    pred = pd.read_csv(os.path.join(LEGACY_DIR, "BERT.csv"))["Stance"].to_numpy()
    g = test["stance"].to_numpy()
    blen = test["body"].map(lambda b: len(str(b).split())).to_numpy()
    out = {}
    buckets = [(0, 200), (200, 350), (350, 600), (600, 10**6)]
    for lo, hi in buckets:
        m = (blen >= lo) & (blen < hi)
        out[f"body_words_{lo}_{hi}"] = r4({**all_metrics(g[m], pred[m]), "n": int(m.sum())})
    ref = test["body"].map(lambda b: any(w in set(tokens(b)) for w in ["fake", "hoax", "false", "denied", "debunk", "not"]))
    for name, m in [("body_has_refuting_cue", ref.to_numpy()), ("body_no_refuting_cue", ~ref.to_numpy())]:
        rel = m & (g != "unrelated")
        out[f"{name}_related_only"] = r4({**all_metrics(g[rel], pred[rel]), "n": int(rel.sum())})
    dis = g == "disagree"
    out["gold_disagree_predicted_as"] = dict(Counter(pred[dis]))
    save("error_analysis_2021_bert.json", out)
    print(json.dumps(out, indent=1))


def exp_significance(train, test):
    """Paired, body-clustered bootstrap tests on the official test set (seed-0 systems)."""
    P = {n: argmax_rule(np.load(os.path.join(OUT, f"probs_test_{n}_seed0.npy"))) for n in SYSTEMS}
    P["bert_2021"] = pd.read_csv(os.path.join(LEGACY_DIR, "BERT.csv"))["Stance"].map(LABEL2ID).to_numpy()
    lr = np.load(os.path.join(OUT, "probs_test_pair_tfidf_lr_seed0.npy"))
    bow = np.load(os.path.join(OUT, "probs_test_bow_2021_fixed_seed0.npy"))
    y, grp = test["label"].to_numpy(), test["body_id"].to_numpy()
    comps = [("bert_2021", "pair_tfidf_lr", P["bert_2021"], P["pair_tfidf_lr"], "macro_f1"),
             ("pair_tfidf_lr", "two_stage", P["pair_tfidf_lr"], P["two_stage"], "macro_f1"),
             ("pair_tfidf_lr", "feat_gbdt", P["pair_tfidf_lr"], P["feat_gbdt"], "macro_f1"),
             ("pair_tfidf_lr argmax", "pair_tfidf_lr fnc_bayes", argmax_rule(lr), fnc_optimal(lr), "macro_f1"),
             ("bow fnc_bayes", "bow argmax", fnc_optimal(bow), argmax_rule(bow), "fnc"),
             ("bow fnc_bayes", "bow argmax", fnc_optimal(bow), argmax_rule(bow), "macro_f1")]
    out = []
    for a, b, pa, pb, metric in comps:
        r = paired_cluster_bootstrap_diff(y, pa, pb, grp, metric)
        out.append({"a": a, "b": b, "metric": metric, **{k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in r.items()}})
        print(out[-1])
    save("significance.json", out)


def exp_examples(train, test):
    """The real test pairs quoted in the paper's error table (2021 BERT predictions)."""
    pred = pd.read_csv(os.path.join(LEGACY_DIR, "BERT.csv"))["Stance"]
    rows = [10576, 5673, 23873]
    out = [{"row": int(i), "headline": test.at[i, "headline"], "gold": test.at[i, "stance"], "pred_2021_bert": pred[i],
            "body_words": len(str(test.at[i, "body"]).split())} for i in rows]
    save("error_examples.json", out)


def exp_cross_dataset(train, test):
    """Train on FNC-1 or ARC, test on both (Hanselowski et al., 2018, ran FNC<->ARC transfer for 2017 systems)."""
    arc_tr, arc_te = load_arc()
    rows = []
    for sys_name in ["feat_gbdt", "pair_tfidf_lr", "two_stage"]:
        for seed in SEEDS:
            fnc_tr = train.iloc[grouped_split(train, seed=seed).train_idx]
            for src, tr_df in [("FNC", fnc_tr), ("ARC", arc_tr)]:
                m = SYSTEMS[sys_name]().fit(tr_df, seed=seed)
                for tgt, te_df in [("FNC", test), ("ARC", arc_te)]:
                    mt = all_metrics(te_df["label"], argmax_rule(m.predict_proba(te_df)))
                    mt.update(system=sys_name, seed=seed, train=src, test=tgt)
                    rows.append(mt)
                    print(sys_name, seed, src, "->", tgt, round(mt["macro_f1"], 4))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "cross_dataset_runs.csv"), index=False)
    cols = ["fnc", "macro_f1", "f1_agree", "f1_disagree", "f1_discuss", "f1_unrelated"]
    agg = df.groupby(["system", "train", "test"])[cols].agg(["mean", "std"]).round(4)
    agg.to_csv(os.path.join(OUT, "cross_dataset_summary.csv"))
    stats = {"arc_train_pairs": len(arc_tr), "arc_test_pairs": len(arc_te),
             "arc_test_distribution": {k: round(v, 4) for k, v in arc_te["stance"].value_counts(normalize=True).items()},
             "arc_test_bodies_seen_in_train": round(float(arc_te["body_id"].isin(set(arc_tr["body_id"])).mean()), 4),
             "arc_test_headlines_seen_in_train": round(float(arc_te["headline"].isin(set(arc_tr["headline"])).mean()), 4)}
    save("cross_dataset_stats.json", stats)
    print(agg.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    exps = ["reproduce_2021", "leakage", "main", "significance", "artifacts", "contrast", "error_2021", "examples",
            "cross_dataset"] if a.all else a.experiment
    train, test = load_fnc()
    for e in exps:
        print(f"== {e}")
        globals()[f"exp_{e}"](train, test)

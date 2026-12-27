"""Bishop 1.0 on TALENT: training rows as context, seeds 0 to 14, the leaderboard's six metrics, output codes above 10 classes.
Usage: talent300.py <weights dir> <results.jsonl> <names.txt> <seeds, e.g. 0-14 or 0> [--val] [--temp 0.9] [--impute] [--label L]
Set TALENT_DATA_DIR to TALENT's data folder. --val scores the validation rows instead of the test rows.
Each output line is one dataset and seed. Finished ones are skipped, so a stopped run carries on."""
import argparse, copy, json, os, sys, time
import numpy as np, pandas as pd

def codes(classes, members, seed):
    """members x classes table of groups 0..9. Each row is a fresh balanced split of the classes into 10 groups."""
    rng = np.random.default_rng(seed + 7_000_003)
    while True:
        book = np.stack([rng.permutation(np.arange(classes) % 10) for _ in range(members)])
        if len(np.unique(book.T, axis=0)) == classes: return book

def metrics(problem, y, pred, n_train_classes):
    """The board's metrics, computed as TALENT/model/methods/base.py does. y is the encoded label (sorted class order)."""
    from sklearn import metrics as skm
    from sklearn.preprocessing import label_binarize
    if problem == "regression":
        return {"rmse": float(skm.mean_squared_error(y, pred) ** .5), "r2": float(skm.r2_score(y, pred)), "mae": float(skm.mean_absolute_error(y, pred))}
    hard = pred.argmax(1); out = {"accuracy": float(skm.accuracy_score(y, hard))}
    if n_train_classes == 2:
        out |= {"f1": float(skm.f1_score(y, hard, average="binary")), "auc": float(skm.roc_auc_score(y, pred[:, 1]))}
    else:
        present = np.unique(y)
        out |= {"f1": float(skm.f1_score(y, hard, average="macro")),
                "auc": float(skm.roc_auc_score(label_binarize(y, classes=np.arange(n_train_classes))[:, present], pred[:, present], average="macro", multi_class="ovr"))}
    return out

def table(root, name, part, impute=None):
    d = f"{root}/{name}/"; cols = {}
    if os.path.exists(d + f"N_{part}.npy"):
        a = np.load(d + f"N_{part}.npy", allow_pickle=True); a = a.reshape(len(a), -1).astype(float); a[~np.isfinite(a)] = np.nan
        cols |= {f"num_{i}": a[:, i] for i in range(a.shape[1])}
    if os.path.exists(d + f"C_{part}.npy"):
        a = np.load(d + f"C_{part}.npy", allow_pickle=True); a = a.reshape(len(a), -1).astype(str).astype(object); a[np.isin(a, ["nan", "NaN", "", "None"])] = np.nan
        cols |= {f"cat_{i}": a[:, i] for i in range(a.shape[1])}
    return pd.DataFrame(cols)

def fill(tr, te):  # TALENT's own filling: training mean for numbers, a new category for text
    for c in tr:
        v = (np.nan_to_num(tr[c].mean()) if c.startswith("num_") else "___null___"); tr[c] = tr[c].fillna(v); te[c] = te[c].fillna(v)
    return tr, te

def infer(m, tr, y, te, reg, k, seed):
    import torch
    from Bishop.engine.tables import RecipeBook, class_matrix
    from sklearn.preprocessing import LabelEncoder
    asvd = m.adaptive_svd; m.key = seed; m.recipes = RecipeBook(m.recipes.plans, seed); m.adaptive_svd = asvd; m.label_encoder = LabelEncoder()
    if reg or k <= 10:
        return np.asarray(m.infer(tr, y, te, task_type="Regression" if reg else "Classification"))
    # More than 10 classes: every member sees its own grouping of the classes; class score = mean log probability of its groups.
    from Bishop.engine.pooling import label_orders
    from Bishop.runtime import reset_rng
    reset_rng(deterministic=m.deterministic); m.autobatch_stats = []
    src = {mode: class_matrix(tr, te, dates=mode) for mode in m.recipes.policies}
    book = codes(k, len(m.recipes.plans), seed); total = 0
    for x, row, order in zip(m.recipes.matrices(src, len(y)), book, label_orders(10, len(book), seed), strict=True):
        lp = torch.log_softmax(m._evaluate(x, order[row[y]], order).float(), 1).numpy()
        total = total + lp[:, row]
    total = total / len(book); p = np.exp(total - total.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)

def main():
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("weights", "out", "names", "seeds")]
    a.add_argument("--val", action="store_true"); a.add_argument("--temp", type=float, default=.9); a.add_argument("--impute", action="store_true"); a.add_argument("--old-config"); a.add_argument("--label", default="new")
    a = a.parse_args(); root = os.environ["TALENT_DATA_DIR"]
    lo, _, hi = a.seeds.partition("-"); seeds = range(int(lo), int(hi or lo) + 1)
    import torch
    from Bishop import create_estimator
    assert torch.get_autocast_dtype("cuda") == torch.float16
    if os.environ.get("GPU_CAP_GB"): torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_CAP_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    done = {(r["name"], r["seed"], r["label"]) for r in map(json.loads, open(a.out)) if r["status"] == "ok"} if os.path.exists(a.out) else set()
    models = {}
    for seed in seeds:
        for name in open(a.names).read().splitlines():
            if not name or (name, seed, a.label) in done: continue
            info = json.load(open(f"{root}/{name}/info.json")); reg = info["task_type"] == "regression"; kind = "regression" if reg else "classification"
            rec = {"name": name, "seed": seed, "label": a.label, "part": "val" if a.val else "test", "problem": info["task_type"], "utc": time.strftime("%FT%TZ", time.gmtime())}
            try:
                tr, te = table(root, name, "train"), table(root, name, "val" if a.val else "test")
                if a.impute: tr, te = fill(tr, te)
                y, yt = (np.load(f"{root}/{name}/y_{p}.npy", allow_pickle=True).ravel() for p in ("train", rec["part"])); k = 0
                if reg: y, yt = y.astype(float), yt.astype(float)
                else:
                    cl = np.unique(y); k = len(cl); assert np.isin(yt, cl).all(); y, yt = np.searchsorted(cl, y), np.searchsorted(cl, yt)
                if kind not in models:
                    models[kind] = create_estimator(kind, model_path=f"{a.weights}/Bishop-1_{kind[:3] if reg else 'cls'}.safetensors", autobatch=True, adaptive_svd=not a.old_config,
                        **({"inference_config_path": f"{a.old_config}/{kind}.json"} if a.old_config else {}))
                m = models[kind]; m.regression_temperature = a.temp
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); t = time.time()
                p = infer(m, tr, y, te, reg, k, seed); p = p.reshape(-1) if reg else p
                assert np.isfinite(p).all() and len(p) == len(yt)
                rec |= {"status": "ok", **metrics("regression" if reg else "class", yt, p, k), "seconds": round(time.time() - t, 2), "n_train": len(tr), "n_test": len(te), "n_features": tr.shape[1], "classes": k,
                        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            except Exception as e:
                rec |= {"status": "error", "error_msg": f"{type(e).__name__}: {e}"[:400]}; torch.cuda.empty_cache()
            print(json.dumps(rec), flush=True)
            with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
    print("RUNDONE")

if __name__ == "__main__":
    b = codes(100, 32, 0); assert b.shape == (32, 100) and b.max() == 9 and np.bincount(b[0]).max() == 10
    main()

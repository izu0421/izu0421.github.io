import json

NB = "2_6_v3_RF_models_whole_data.ipynb"
nb = json.load(open(NB))

NEW_FN = r'''from sklearn.model_selection import StratifiedGroupKFold, train_test_split

def _make_folds(y, groups, split, test_size, seed, min_test_rows=30):
    """Return a list of (train_idx, test_idx). Groups are never split across folds."""
    n = len(y)
    idx = np.arange(n)

    if split == "random":                      # old behaviour, leaks peptide identity
        return [train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)]

    if split == "lopo":                        # leave-one-peptide-out
        # only peptides that contain BOTH classes can support an AUC
        ok = [g for g, s in y.groupby(groups)
              if s.nunique() == 2 and len(s) >= min_test_rows]
        if not ok:
            raise ValueError("no peptide has both classes with enough rows")
        return [(idx[(groups != g).to_numpy()], idx[(groups == g).to_numpy()]) for g in ok], ok

    if split == "group":                       # StratifiedGroupKFold, reseeding past dead folds
        n_splits = max(2, int(round(1.0 / test_size)))
        for attempt in range(20):
            sg = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=seed + 1000 * attempt)
            folds = list(sg.split(np.zeros(n), y, groups))
            if all(y.iloc[te].nunique() == 2 for _, te in folds):
                return folds
        raise ValueError(
            "StratifiedGroupKFold could not build folds that all contain both classes. "
            "Only a handful of peptides carry positives - use split='lopo' instead."
        )
    raise ValueError("split must be 'lopo', 'group' or 'random'")


def train_rf_ensemble_auc(
    df: pd.DataFrame,
    features: List[str],
    label_col: str = "positive",
    group_col: str = "peptide",      # NEW: whole peptides are held out together
    split: str = "lopo",             # NEW: "lopo" | "group" | "random"
    n_runs: int = 100,
    test_size: float = 0.2,
    base_seed: int = 1,
    rf_params: Optional[Dict[str, Any]] = None,
    target_recall: float = 0.80,
    plot: bool = True,
) -> RFEnsembleResult:
    """
    split="lopo"   (default) leave-one-peptide-out. Each fold holds out ONE peptide,
        so every test score is a within-peptide score: can the model rank TCRs for a
        peptide it has never seen? This is the honest estimate.
        Only peptides with both classes and >=30 rows can be held out; all other rows
        (incl. the ~646 single-row in-silico negatives) always stay in training.
    split="group"  StratifiedGroupKFold on group_col. Groups stay disjoint, but with
        only ~20 positive-carrying peptides some folds come out all-negative, so this
        reseeds until every fold has both classes.
    split="random" the previous behaviour, train_test_split(stratify=y). The same
        peptides appear in train and test, so the model scores well by recognising
        which peptide a row is from. Kept only for before/after comparison.

    n_runs still controls ENSEMBLE SIZE: folds are cycled and each repeat refits with a
    new RF seed, so you keep ~n_runs models while metrics stay per-fold.
    """
    need = features + [label_col] + ([group_col] if split != "random" else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in df: {missing}")

    X = df[features].copy().reset_index(drop=True)
    y = df[label_col].astype(int).copy().reset_index(drop=True)
    groups = df[group_col].astype(str).reset_index(drop=True) if split != "random" else None

    fold_names = None
    if split == "lopo":
        folds, fold_names = _make_folds(y, groups, split, test_size, base_seed)
    else:
        folds = _make_folds(y, groups, split, test_size, base_seed)
    n_folds = len(folds)

    print(f"Split mode: {split}" + ("" if split == "random" else f" on '{group_col}'")
          + f"  |  {n_folds} fold(s)"
          + (f"  |  held-out peptides: {', '.join(fold_names)}" if fold_names else ""))

    default_rf_params = dict(n_estimators=2000, class_weight="balanced", n_jobs=-1)
    if rf_params:
        default_rf_params.update(rf_params)

    models, rows_metrics, rows_importances, splits = [], [], [], []

    for i in range(n_runs):
        seed = base_seed + i
        tr_idx, te_idx = folds[i % n_folds]
        splits.append((tr_idx, te_idx))

        X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
        y_train, y_test = y.iloc[tr_idx], y.iloc[te_idx]

        rf = RandomForestClassifier(random_state=seed, **default_rf_params)
        rf.fit(X_train, y_train)
        y_proba = rf.predict_proba(X_test)[:, 1]

        # --- Compute PR curve for threshold tuning ---
        precision, recall_curve, thresholds = precision_recall_curve(y_test, y_proba)
        thresholds = np.append(thresholds, 1.0)
        idx_r = np.where(recall_curve >= target_recall)[0]
        tuned_threshold = 0.0 if len(idx_r) == 0 else thresholds[idx_r[-1]]
        y_pred = (y_proba >= tuned_threshold).astype(int)

        rows_metrics.append({
            "run": i,
            "seed": seed,
            "fold": i % n_folds,
            "held_out": fold_names[i % n_folds] if fold_names else "",
            "threshold": tuned_threshold,
            "auc": roc_auc_score(y_test, y_proba),
            "acc": accuracy_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "fnr": 1 - recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "pr_auc": average_precision_score(y_test, y_proba),
            "n_test_pos": int((y_test == 1).sum()),
            "n_test_neg": int((y_test == 0).sum()),
        })
        rows_importances.append(pd.Series(rf.feature_importances_, index=features, name=i))
        models.append(rf)

    metrics = pd.DataFrame(rows_metrics).sort_values("run").reset_index(drop=True)
    importances = pd.DataFrame(rows_importances).sort_index()

    # average per fold first, so a peptide with many rows does not dominate
    per_fold = metrics.groupby("fold")[["auc", "acc", "recall", "fnr", "f1", "pr_auc",
                                        "threshold"]].mean()
    agg = per_fold.mean()

    print(f"Runs: {n_runs} over {n_folds} fold(s)")
    print(f"Target Recall: {target_recall}")
    print(f"Mean Tuned Threshold: {agg['threshold']:.3f}")
    print(f"Mean AUC:     {agg['auc']:.3f}"
          + ("   <- per held-out peptide (honest)" if split == "lopo" else ""))
    print(f"Mean Acc:     {agg['acc']:.3f}")
    print(f"Mean Recall:  {agg['recall']:.3f}")
    print(f"Mean FNR:     {agg['fnr']:.3f}")
    print(f"Mean F1:      {agg['f1']:.3f}")
    print(f"Mean PR-AUC:  {agg['pr_auc']:.3f}")
    if fold_names:
        print("\nPer-peptide AUC:")
        pp = metrics.groupby("held_out")["auc"].mean().sort_values(ascending=False)
        for k, v in pp.items():
            print(f"   {k:14s} {v:.3f}")

    if plot:
        imp_mean = importances.mean(axis=0).sort_values(ascending=False)
        plt.figure(figsize=(6, 4))
        sns.barplot(x=imp_mean.values, y=imp_mean.index)
        plt.title("Mean Feature Importance")
        plt.tight_layout(); plt.show()

        # --- ROC curves, reusing the SAME splits as above ---
        plt.figure(figsize=(6, 6))
        all_fpr = np.linspace(0, 1, 200); tprs = []
        for i in range(n_runs):
            tr_idx, te_idx = splits[i]
            y_proba = models[i].predict_proba(X.iloc[te_idx])[:, 1]
            fpr, tpr, _ = roc_curve(y.iloc[te_idx], y_proba)
            plt.plot(fpr, tpr, alpha=0.15, color="steelblue")
            t = np.interp(all_fpr, fpr, tpr); t[0] = 0.0; tprs.append(t)
        mean_tpr = np.mean(tprs, axis=0); mean_tpr[-1] = 1.0
        plt.plot(all_fpr, mean_tpr, color="darkred", lw=2,
                 label=f"Mean ROC (AUC = {agg['auc']:.3f})")
        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curves Across Ensemble Runs ({split} split)")
        plt.legend(); plt.tight_layout()
        plt.savefig(f"figures/ROC_RF_{split}.pdf", format="pdf"); plt.show()

    return RFEnsembleResult(
        models=models,
        metrics=metrics,
        feature_importances=importances,
        mean_auc=float(agg["auc"]),
        std_auc=float(per_fold["auc"].std(ddof=1)) if n_folds > 1 else 0.0,
        mean_acc=float(agg["acc"]),
        std_acc=float(per_fold["acc"].std(ddof=1)) if n_folds > 1 else 0.0,
    )'''

cells = nb["cells"]
cells[2]["source"] = NEW_FN
cells[2]["outputs"] = []; cells[2]["execution_count"] = None

src5 = "".join(cells[5]["source"]).replace('split="group",         # set to "random" to reproduce the old (leaky) numbers',
                                           'split="lopo",          # set to "random" to reproduce the old (leaky) numbers')
cells[5]["source"] = src5
cells[5]["outputs"] = []; cells[5]["execution_count"] = None

cells[6]["source"] = ('res_af2_v3.metrics.groupby("held_out")[["auc", "pr_auc", "acc", '
                      '"n_test_pos", "n_test_neg"]].mean().round(3).sort_values("auc", ascending=False)')
cells[6]["outputs"] = []; cells[6]["execution_count"] = None

json.dump(nb, open(NB, "w"), indent=1)
print("updated", NB)

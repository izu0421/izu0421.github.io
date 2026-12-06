import json, shutil, sys

NB = "2_6_v3_RF_models_whole_data.ipynb"
shutil.copy(NB, "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/2_6_v3_backup.ipynb")
nb = json.load(open(NB))

NEW_FN = r'''from sklearn.model_selection import StratifiedGroupKFold, train_test_split

def train_rf_ensemble_auc(
    df: pd.DataFrame,
    features: List[str],
    label_col: str = "positive",
    group_col: str = "peptide",      # NEW: whole peptides are held out together
    split: str = "group",            # NEW: "group" = leak-free, "random" = old stratify=y
    n_runs: int = 100,
    test_size: float = 0.2,
    base_seed: int = 1,
    rf_params: Optional[Dict[str, Any]] = None,
    target_recall: float = 0.80,
    plot: bool = True,
) -> RFEnsembleResult:
    """
    split="group": test folds contain only peptides absent from the training fold.
        Uses StratifiedGroupKFold, which keeps groups disjoint while balancing the
        label distribution. This is the honest estimate of performance on a NEW peptide.
    split="random": the previous behaviour (train_test_split(stratify=y)). The same
        peptides appear in train and test, so the model can score well by recognising
        which peptide a row belongs to. Kept only for before/after comparison.
    """
    if split not in ("group", "random"):
        raise ValueError("split must be 'group' or 'random'")

    need = features + [label_col] + ([group_col] if split == "group" else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in df: {missing}")

    X = df[features].copy().reset_index(drop=True)
    y = df[label_col].astype(int).copy().reset_index(drop=True)
    groups = df[group_col].astype(str).reset_index(drop=True) if split == "group" else None

    # test_size 0.2 -> 5 folds; each run uses a different shuffle and rotates the fold
    n_splits = max(2, int(round(1.0 / test_size)))
    if split == "group":
        print(f"Grouped split on '{group_col}': {groups.nunique()} groups, "
              f"{n_splits} folds, {n_runs} runs")

    default_rf_params = dict(
        n_estimators=2000,
        class_weight="balanced",
        n_jobs=-1,
    )
    if rf_params:
        default_rf_params.update(rf_params)

    models = []
    rows_metrics = []
    rows_importances = []
    thresholds_used = []
    splits = []          # keep each run's (train_idx, test_idx) so the ROC plot reuses them

    for i in range(n_runs):
        seed = base_seed + i

        if split == "group":
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            tr_idx, te_idx = list(sgkf.split(X, y, groups))[i % n_splits]
        else:
            tr_idx, te_idx = train_test_split(
                np.arange(len(X)), test_size=test_size, random_state=seed, stratify=y
            )
        splits.append((tr_idx, te_idx))

        X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
        y_train, y_test = y.iloc[tr_idx], y.iloc[te_idx]

        if y_test.nunique() < 2:
            raise ValueError(f"run {i}: test fold has a single class; lower test_size "
                             f"or check '{group_col}'")

        rf = RandomForestClassifier(random_state=seed, **default_rf_params)
        rf.fit(X_train, y_train)

        y_proba = rf.predict_proba(X_test)[:, 1]

        # --- Compute PR curve for threshold tuning ---
        precision, recall_curve, thresholds = precision_recall_curve(y_test, y_proba)

        # thresholds array is len-1 compared to recall/precision
        thresholds = np.append(thresholds, 1.0)

        # find smallest threshold achieving target recall
        idx = np.where(recall_curve >= target_recall)[0]
        if len(idx) == 0:
            tuned_threshold = 0.0
        else:
            tuned_threshold = thresholds[idx[-1]]

        thresholds_used.append(tuned_threshold)

        # apply tuned threshold
        y_pred = (y_proba >= tuned_threshold).astype(int)

        # --- Metrics at tuned threshold ---
        acc = accuracy_score(y_test, y_pred)
        auc_val = roc_auc_score(y_test, y_proba)
        recall = recall_score(y_test, y_pred)
        fnr = 1 - recall
        f1 = f1_score(y_test, y_pred)
        pr_auc = average_precision_score(y_test, y_proba)

        # --- AUC computed WITHIN each held-out peptide ---
        # Pooled AUC can be high purely because peptides differ in their positive rate.
        # This averages AUC inside each peptide, so only TCR-level discrimination counts.
        auc_within = np.nan
        n_test_groups = np.nan
        if groups is not None:
            gte = groups.iloc[te_idx].to_numpy()
            yte = y_test.to_numpy()
            n_test_groups = len(pd.unique(gte))
            per_group = [
                roc_auc_score(yte[m], y_proba[m])
                for gname in pd.unique(gte)
                for m in [gte == gname]
                if m.sum() >= 10 and len(np.unique(yte[m])) == 2
            ]
            if per_group:
                auc_within = float(np.mean(per_group))

        rows_metrics.append({
            "run": i,
            "seed": seed,
            "threshold": tuned_threshold,
            "auc": auc_val,
            "auc_within_group": auc_within,
            "acc": acc,
            "recall": recall,
            "fnr": fnr,
            "f1": f1,
            "pr_auc": pr_auc,
            "n_test_pos": int((y_test == 1).sum()),
            "n_test_neg": int((y_test == 0).sum()),
            "n_test_groups": n_test_groups,
        })

        rows_importances.append(
            pd.Series(rf.feature_importances_, index=features, name=i)
        )

        models.append(rf)

    metrics = pd.DataFrame(rows_metrics).sort_values("run").reset_index(drop=True)
    importances = pd.DataFrame(rows_importances).sort_index()

    agg = metrics.mean(numeric_only=True)

    print("Runs:", n_runs)
    print(f"Split mode:   {split}" + (f" (grouped on '{group_col}')" if split == "group" else " (LEAKY: same peptides in train and test)"))
    print(f"Target Recall: {target_recall}")
    print(f"Mean Tuned Threshold: {agg['threshold']:.3f}")
    print(f"Mean AUC:     {agg['auc']:.3f}   <- pooled")
    if not np.isnan(agg.get("auc_within_group", np.nan)):
        print(f"Mean AUC within peptide: {agg['auc_within_group']:.3f}   <- the honest number")
    print(f"Mean Acc:     {agg['acc']:.3f}")
    print(f"Mean Recall:  {agg['recall']:.3f}")
    print(f"Mean FNR:     {agg['fnr']:.3f}")
    print(f"Mean F1:      {agg['f1']:.3f}")
    print(f"Mean PR-AUC:  {agg['pr_auc']:.3f}")

    if plot:
        imp_mean = importances.mean(axis=0).sort_values(ascending=False)

        plt.figure(figsize=(6, 4))
        sns.barplot(x=imp_mean.values, y=imp_mean.index)
        plt.title("Mean Feature Importance")
        plt.tight_layout()
        plt.show()

        # --- ROC curves for all runs (reusing the SAME splits as above) ---
        plt.figure(figsize=(6, 6))

        all_fpr = np.linspace(0, 1, 200)
        tprs = []

        for i in range(n_runs):
            tr_idx, te_idx = splits[i]
            X_test, y_test = X.iloc[te_idx], y.iloc[te_idx]

            rf = models[i]
            y_proba = rf.predict_proba(X_test)[:, 1]

            fpr, tpr, _ = roc_curve(y_test, y_proba)

            # Plot individual ROC curve
            plt.plot(fpr, tpr, alpha=0.15, color="steelblue")

            # Interpolate for mean curve
            tpr_interp = np.interp(all_fpr, fpr, tpr)
            tpr_interp[0] = 0.0
            tprs.append(tpr_interp)

        # Mean ROC curve
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = metrics["auc"].mean()

        plt.plot(all_fpr, mean_tpr, color="darkred", lw=2,
                 label=f"Mean ROC (AUC = {mean_auc:.3f})")

        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curves Across Ensemble Runs ({split} split)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"figures/ROC_RF_{split}.pdf", format="pdf")
        plt.show()

    return RFEnsembleResult(
        models=models,
        metrics=metrics,
        feature_importances=importances,
        mean_auc=float(agg["auc"]),
        std_auc=float(metrics["auc"].std(ddof=1)),
        mean_acc=float(agg["acc"]),
        std_acc=float(metrics["acc"].std(ddof=1)),
    )'''

cells = nb["cells"]

# --- cell 2: the function that is actually in effect (cell 1's copy is shadowed) ---
assert "train_test_split(" in "".join(cells[2]["source"]), "cell 2 is not the training fn"
cells[2]["source"] = NEW_FN
cells[2]["outputs"] = []
cells[2]["execution_count"] = None

# --- note on the shadowed duplicate in cell 1 ---
assert "def train_rf_ensemble_auc" in "".join(cells[1]["source"])
cells[1]["source"] = ("# NOTE: this older copy of train_rf_ensemble_auc is redefined by the next\n"
                      "# cell, so it has no effect. The grouped split lives in the cell below.\n"
                      + "".join(cells[1]["source"]))

# --- cell 5: make the grouping explicit at the call site ---
src5 = "".join(cells[5]["source"])
assert "res_af2_v2 = train_rf_ensemble_auc(" in src5
src5 = src5.replace(
    'res_af2_v2 = train_rf_ensemble_auc(df_full, features, label_col="positive", n_runs=100, plot=True)',
    'res_af2_v3 = train_rf_ensemble_auc(\n'
    '    df_full, features, label_col="positive",\n'
    '    group_col="peptide",   # hold out whole peptides -> no pMHC-identity leakage\n'
    '    split="group",         # set to "random" to reproduce the old (leaky) numbers\n'
    '    n_runs=100, plot=True,\n'
    ')'
).replace("res_af2_v2.mean_auc, res_af2_v2.std_auc", "res_af2_v3.mean_auc, res_af2_v3.std_auc"
).replace("res_af2_v2.metrics.head()", "res_af2_v3.metrics.head()"
).replace("len(res_af2_v2.models)", "len(res_af2_v3.models)")
cells[5]["source"] = src5
cells[5]["outputs"] = []; cells[5]["execution_count"] = None

# --- cell 6 ---
cells[6]["source"] = ('res_af2_v3.metrics[["auc", "auc_within_group", "acc", "recall", '
                      '"n_test_groups", "n_test_pos", "n_test_neg"]].describe().round(3)')
cells[6]["outputs"] = []; cells[6]["execution_count"] = None

# --- cell 8: do NOT overwrite the existing res_af2_v2_lowFNR model ---
src8 = "".join(cells[8]["source"])
assert 'out_prefix="dt_out/res_af2_v2_lowFNR"' in src8
src8 = src8.replace("save_rf_ensemble(res_af2_v2,", "save_rf_ensemble(res_af2_v3,")
src8 = src8.replace('out_prefix="dt_out/res_af2_v2_lowFNR"',
                    'out_prefix="dt_out/res_af2_v3_grouped"')
src8 = ("# NB: prefix changed to res_af2_v3_grouped so the existing 30GB\n"
        "# dt_out/res_af2_v2_lowFNR.joblib is NOT overwritten.\n" + src8)
cells[8]["source"] = src8
cells[8]["outputs"] = []; cells[8]["execution_count"] = None

json.dump(nb, open(NB, "w"), indent=1)
print("updated", NB)

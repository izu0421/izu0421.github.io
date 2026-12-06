# Trained classifier weights

Five-fold RandomForest ensembles over the AF2/TCRdock structural features.
Stored with joblib's xz compression — `joblib.load()` reads them directly, no
manual decompression:

```python
import joblib
models = joblib.load("models/res_af2_v4_allimmrep.xz.joblib")  # list of 5 RandomForestClassifier
proba = sum(m.predict_proba(X)[:, 1] for m in models) / len(models)
```

| file | size | from |
|---|---:|---|
| `res_af2_v4_allimmrep.xz.joblib` | 25.2 MB | `dt_out/res_af2_v4_allimmrep.joblib` (215 MB) |
| `res_af2_v3_beam_immrep.xz.joblib` | 13.3 MB | `dt_out/res_af2_v3_beam_immrep.joblib` (57 MB) |

Recompression is lossless. The v4 originals (`res_af2_v4_allimmrep.joblib` at
215 MB, its 56 MB `.compressed` variant, and the `gh_submission/` copy) were
verified to be the same ensemble — identical `feature_importances_` across all
five estimators — so only one copy is kept here.

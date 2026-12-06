"""Build gh_submission/ from the current working notebooks, cleaned for public release."""
import json, re, shutil, os
from pathlib import Path

ROOT = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison")
GH = ROOT / "gh_submission"
GH.mkdir(exist_ok=True)

MAP = [
    ("0_0_prepare_datasets.ipynb",                      "0_prepare_datasets.ipynb"),
    ("1_1_analysis_biophys.ipynb",                      "1_biophys_feature_comparison.ipynb"),
    ("1_2_compare_folding.ipynb",                       "2_compare_folding_methods.ipynb"),
    ("2_0_RF_models_v3.ipynb",                          "3_train_RF_model.ipynb"),
    ("2_1_tcrvdb_validation.ipynb",                     "4_validate_tcrvdb.ipynb"),
    ("2_2_deploy_models_on_EBV_flu_restricted_v3.ipynb","5_deploy_EBV_CMV_flu_motifs.ipynb"),
    ("2_3_sars_cov2_test_prediction.ipynb",             "6_deploy_sars_cov2.ipynb"),
]

LEAK = re.compile(r"/(?:home|rfs|rds)/[\w./-]+")
USER = re.compile(r"\b(?:yzy21|mgi21|teichlab)\b")

def is_shell_only(src: str) -> bool:
    """A cell whose executable content is nothing but ! shell escapes."""
    lines = [l.strip() for l in src.split("\n") if l.strip() and not l.strip().startswith("#")]
    return bool(lines) and all(l.startswith("!") for l in lines)

def clean(nb_path: Path, out_path: Path):
    nb = json.loads(nb_path.read_text())
    kept, dropped_shell, cleared_out, rewritten = [], 0, 0, 0

    for c in nb["cells"]:
        src = "".join(c["source"])

        # 1. drop cells that are only shell escapes to cluster paths (!cp / !ls of
        #    individual PDB/npy files out of someone's scratch space)
        if c["cell_type"] == "code" and is_shell_only(src) and LEAK.search(src):
            dropped_shell += 1
            continue

        # 2. replace the remaining harmless shell escapes with portable python
        if c["cell_type"] == "code" and ("!ls " in src or src.strip() == "!date"):
            src = src.replace("!ls -lh {OUT_PREFIX}.joblib",
                              'print(f"{OUT_PREFIX}.joblib:",\n'
                              '      f"{os.path.getsize(OUT_PREFIX + chr(46) + chr(106)+chr(111)+chr(98)+chr(108)+chr(105)+chr(98)) / 1e6:.1f} MB")')
            src = re.sub(r"^!date\s*$", "", src, flags=re.M)
            c["source"] = src
            rewritten += 1

        # 3. parameterise the one hardcoded absolute input path (live code in 6_)
        if c["cell_type"] == "code" and "/home/yzy21/rds" in src:
            src = re.sub(r'"\s*/home/yzy21/rds/[^"]*"',
                         'SARS_RAW_DIR   # set this to the directory holding the SARS_* '
                         'prediction folders', src)
            src = ("# NOTE: this cell reassembles the raw SARS-CoV-2 predictions from the\n"
                   "# original per-run folders. Set SARS_RAW_DIR to wherever those live; the\n"
                   "# assembled table is already provided as\n"
                   "# dt/SARS_CoV_2_enriched_interim_analysis2_w_pae.tsv, so this cell is\n"
                   "# only needed to regenerate it from scratch.\n"
                   'SARS_RAW_DIR = Path("path/to/SARS_CoV_2_enriched")\n\n') + src
            c["source"] = src
            rewritten += 1

        # 4. drop stored outputs that embed cluster paths or usernames
        if c.get("outputs"):
            keep_out = []
            for o in c["outputs"]:
                blob = ""
                for k in ("text",):
                    v = o.get(k)
                    if v: blob += "".join(v) if isinstance(v, list) else str(v)
                for k, v in (o.get("data") or {}).items():
                    if k.startswith("text"):
                        blob += "".join(v) if isinstance(v, list) else str(v)
                if LEAK.search(blob) or USER.search(blob):
                    cleared_out += 1
                    continue
                keep_out.append(o)
            c["outputs"] = keep_out

        kept.append(c)

    nb["cells"] = kept
    # one kernel for the whole submission
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                    "name": "python3"}
    out_path.write_text(json.dumps(nb, indent=1))
    return len(kept), dropped_shell, cleared_out, rewritten

print(f"{'source':48s} -> {'submission':38s} cells  -shell  -outputs  rewritten")
for src_name, dst_name in MAP:
    n, ds, co, rw = clean(ROOT / src_name, GH / dst_name)
    print(f"{src_name:48s} -> {dst_name:38s} {n:5d} {ds:7d} {co:9d} {rw:10d}")

# ---- model weights (compressed copy only; the uncompressed one is 226 MB) ----
mdl = ROOT / "dt_out"
(GH / "model").mkdir(exist_ok=True)
for suffix in [".compressed.joblib", ".meta.json", ".metrics.csv", ".importances.csv"]:
    s = mdl / f"res_af2_v4_allimmrep{suffix}"
    if s.exists():
        shutil.copy(s, GH / "model" / s.name)
print("\nmodel/ :", ", ".join(f"{p.name} ({p.stat().st_size/1e6:.1f} MB)"
                             for p in sorted((GH / "model").iterdir())))

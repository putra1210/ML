import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
LABEL_ORDER = ["risiko rendah", "risiko sedang", "risiko tinggi"]
RANDOM_SYNONYMS = {
    "mobil": ["kendaraan"],
    "kendaraan": ["mobil"],
    "bekas": ["second"],
    "second": ["bekas"],
    "matic": ["otomatis"],
    "otomatis": ["matic"],
    "odo": ["odometer"],
    "odometer": ["odo"],
}

def normalize(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()

def random_insertion(text, rng):
    tokens = str(text).split()
    candidates = [
        i for i, token in enumerate(tokens)
        if token.lower() in RANDOM_SYNONYMS
    ]
    if not candidates:
        return text
    selected_index = int(rng.choice(candidates))
    synonym = str(rng.choice(RANDOM_SYNONYMS[tokens[selected_index].lower()]))
    insert_at = int(rng.integers(0, len(tokens) + 1))
    tokens.insert(insert_at, synonym)
    return " ".join(tokens)

def main(dataset_path):
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")

    df = pd.read_excel(
        dataset_path, sheet_name="Dataset Mobil Bekas",
        skiprows=3, dtype=str, keep_default_na=False
    )
    df.columns = [str(c).strip() for c in df.columns]
    required = ["id", "text", "label_awal"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    work = df.copy()
    work["text_norm"] = work["text"].fillna("").astype(str).map(normalize)
    work["label_norm"] = (
        work["label_awal"].fillna("").astype(str).str.strip().str.lower()
        .str.replace("resiko", "risiko", regex=False).map(normalize)
    )
    valid = work[
        (work["text_norm"] != "") &
        (work["label_norm"].isin(LABEL_ORDER))
    ].copy()
    conflict_counts = valid.groupby("text_norm")["label_norm"].nunique()
    conflict_texts = set(conflict_counts[conflict_counts > 1].index)
    clean = valid[~valid["text_norm"].isin(conflict_texts)].drop_duplicates(
        subset=["text_norm"], keep="first"
    ).copy()
    clean = clean.reset_index(drop=True)
    clean["text_model"] = clean["text_norm"]

    print(f"Baris awal: {len(df):,}")
    print(f"Dokumen unik setelah audit: {len(clean):,}")
    print("Distribusi label:")
    print(clean["label_norm"].value_counts().reindex(LABEL_ORDER, fill_value=0))

    trainval_idx, test_idx = train_test_split(
        clean.index.to_numpy(), test_size=0.20, random_state=SEED,
        stratify=clean["label_norm"]
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.125, random_state=SEED,
        stratify=clean.loc[trainval_idx, "label_norm"]
    )
    train = clean.loc[train_idx].copy().reset_index(drop=True)
    validation = clean.loc[val_idx].copy().reset_index(drop=True)
    test = clean.loc[test_idx].copy().reset_index(drop=True)

    eval_texts = set(validation["text_model"].astype(str)) | set(test["text_model"].astype(str))
    seen = set(train["text_model"].astype(str)) | eval_texts
    rng = np.random.default_rng(SEED)
    augmented = []
    for row_position, row in train.iterrows():
        original = str(row["text_model"])
        candidate = normalize(random_insertion(original, rng))
        if not candidate or candidate == original:
            continue
        if candidate in eval_texts or candidate in seen:
            continue
        seen.add(candidate)
        augmented.append({
            "text_model": candidate,
            "label_norm": row["label_norm"]
        })

    train_aug = pd.concat([
        train[["text_model", "label_norm"]],
        pd.DataFrame(augmented, columns=["text_model", "label_norm"])
    ], ignore_index=True)
    print(f"Training original: {len(train):,}")
    print(f"Tambahan Random Insertion: {len(augmented):,}")
    print(f"Training akhir: {len(train_aug):,}")

    pipeline = Pipeline([
        ("vectorizer", CountVectorizer(
            ngram_range=(1, 2), max_features=20000,
            min_df=2, max_df=0.98, lowercase=True
        )),
        ("classifier", RandomForestClassifier(
            n_estimators=120, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1
        ))
    ])
    pipeline.fit(train_aug["text_model"].astype(str), train_aug["label_norm"].astype(str))

    X_test = test["text_model"].astype(str)
    y_test = test["label_norm"].astype(str)
    y_pred = pipeline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0)),
    }

    root = Path(__file__).resolve().parent
    model_dir = root / "models"
    output_dir = root / "training_output"
    model_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    model_path = model_dir / "best_RandomForest.joblib"
    joblib.dump(pipeline, model_path)

    report = classification_report(
        y_test, y_pred, labels=LABEL_ORDER, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)
    (output_dir / "metrics_random_forest.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "classification_report_random_forest.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output_dir / "confusion_matrix_random_forest.json").write_text(
        json.dumps(cm.tolist(), indent=2), encoding="utf-8"
    )
    metadata = {
        "model": "RandomForestClassifier",
        "augmentation": "Random Insertion",
        "features": "CountVectorizer N-Gram (1,2)",
        "random_state": SEED,
        "train_original": int(len(train)),
        "train_augmented": int(len(train_aug)),
        "validation": int(len(validation)),
        "test": int(len(test)),
        "metrics_test": metrics,
        "model_path": str(model_path),
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nHasil test:")
    print(json.dumps(metrics, indent=2))
    print(f"\nModel tersimpan di: {model_path}")
    print("Catatan: hasil aktual dapat sedikit berbeda jika versi library atau sumber dataset berbeda.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", default="Dataset 13000 Mobil Bekas Labeling.xlsx",
        help="Path file Excel dataset"
    )
    args = parser.parse_args()
    main(args.dataset)

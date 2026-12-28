
from pathlib import Path
import json
import warnings

import numpy as np
import wfdb
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
MODELS = BASE / "models"
REPORTS = BASE / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

# طول هر نمونه ضربان
WINDOW = 187
HALF = WINDOW // 2

# گروه ضربان‌های طبیعی در نگاشت AAMI
NORMAL_SYMBOLS = {"N", "L", "R", "e", "j"}

# نمادهای مربوط به ضربان‌ها در MIT-BIH
BEAT_SYMBOLS = set("NLRBAaJSVrFejnEQf/")

def load_dataset():
    X = []
    y = []
    groups = []

    headers = sorted(DATA.rglob("*.hea"))

    if not headers:
        raise FileNotFoundError(
            "هیچ فایل .hea در پوشه data پیدا نشد."
        )

    print("تعداد رکوردهای پیدا شده:", len(headers))

    for header in headers:
        record_path = header.with_suffix("")

        try:
            record = wfdb.rdrecord(str(record_path))
            annotation = wfdb.rdann(str(record_path), "atr")

            signal = np.asarray(
                record.p_signal[:, 0],
                dtype=np.float32
            )

            for sample, symbol in zip(
                annotation.sample,
                annotation.symbol
            ):
                if symbol not in BEAT_SYMBOLS:
                    continue

                start = sample - HALF
                end = start + WINDOW

                if start < 0 or end > len(signal):
                    continue

                beat = signal[start:end]

                if not np.isfinite(beat).all():
                    continue

                # نرمال‌سازی هر ضربان
                beat = beat - np.mean(beat)
                std = np.std(beat)

                if std > 0:
                    beat = beat / std

                X.append(beat)
                y.append(
                    0 if symbol in NORMAL_SYMBOLS else 1
                )
                groups.append(header.stem)

            print("Loaded:", header.stem)

        except Exception as error:
            print("Skipped:", header.stem, error)

    if not X:
        raise ValueError(
            "هیچ ضربان معتبری استخراج نشد. مسیر دیتاست را بررسی کن."
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        np.asarray(groups)
    )


def main():
    X, y, groups = load_dataset()

    print("\nتعداد کل ضربان‌ها:", len(y))
    print("طبیعی:", int(np.sum(y == 0)))
    print("غیرطبیعی:", int(np.sum(y == 1)))
    print("تعداد رکوردها:", len(np.unique(groups)))

    # تقسیم بر اساس رکورد، نه ضربان تصادفی
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print("\nTraining samples:", len(y_train))
    print("Testing samples:", len(y_test))

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "داده آموزشی هر دو کلاس را ندارد."
        )

    model = RandomForestClassifier(
        n_estimators=180,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )

    print("\nشروع آموزش مدل...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "model": "Random Forest",
        "dataset": "MIT-BIH Arrhythmia Database",
        "features": WINDOW,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Abnormal"],
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).tolist(),
        "test_records": np.unique(groups[test_idx]).tolist()
    }

    joblib.dump(
        model,
        MODELS / "arrhythmia_rf.joblib"
    )

    (REPORTS / "metrics.json").write_text(
        json.dumps(
            metrics,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\nآموزش تمام شد.")
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Macro F1:", round(metrics["macro_f1"], 4))
    print("مدل ذخیره شد.")
    print("گزارش در پوشه reports ذخیره شد.")


if __name__ == "__main__":
    main()


from pathlib import Path
import numpy as np
import wfdb

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

BEAT_SYMBOLS = set("NLRBAaJSVrFejnEQf/")
HALF = 93
WINDOW_SIZE = 187

# پیدا کردن رکورد 100
header_files = list(DATA_DIR.rglob("100.hea"))

if not header_files:
    raise FileNotFoundError("فایل 100.hea در پوشه data پیدا نشد.")

record_path = header_files[0].with_suffix("")

record = wfdb.rdrecord(str(record_path))
annotations = wfdb.rdann(str(record_path), "atr")

# انتخاب کانال اول ECG
signal = record.p_signal[:, 0]

sample_values = None

for position, symbol in zip(
    annotations.sample,
    annotations.symbol
):
    if symbol not in BEAT_SYMBOLS:
        continue

    start = int(position) - HALF
    end = start + WINDOW_SIZE

    if start < 0 or end > len(signal):
        continue

    beat = signal[start:end].astype(float)

    if not np.isfinite(beat).all():
        continue

    # همان نرمال‌سازی زمان آموزش
    beat = beat - np.mean(beat)
    std = np.std(beat)

    if std > 0:
        beat = beat / std

    sample_values = beat
    print("Selected annotation:", symbol)
    break

if sample_values is None:
    raise ValueError("نمونه معتبر پیدا نشد.")

output_file = BASE_DIR / "sample_ecg.csv"

np.savetxt(
    output_file,
    sample_values.reshape(1, -1),
    delimiter=",",
    fmt="%.8f"
)

print("Sample created successfully!")
print("Number of values:", len(sample_values))
print("Saved at:", output_file)

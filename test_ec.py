from pathlib import Path
import wfdb
import matplotlib

# استفاده از backend غیرگرافیکی برای ذخیره نمودار
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path("data/mit-bih-arrhythmia-database-1.0.0")
record_path = DATA_DIR / "100"

# خواندن سیگنال و annotation
record = wfdb.rdrecord(str(record_path))
annotation = wfdb.rdann(str(record_path), "atr")

print("ECG loaded successfully!")
print("Sampling rate:", record.fs)
print("Signal shape:", record.p_signal.shape)
print("Channels:", record.sig_name)
print("Number of annotations:", len(annotation.sample))

# نمایش 10 ثانیه اول کانال MLII
duration = 10
samples = int(record.fs * duration)

signal = record.p_signal[:samples, 0]
time = [i / record.fs for i in range(samples)]

plt.figure(figsize=(14, 5))
plt.plot(time, signal, linewidth=0.8, label="MLII ECG")

# ذخیره نمودار
plt.title("MIT-BIH ECG Record 100")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("ecg_plot.png", dpi=150)

print("ECG plot saved as ecg_plot.png")
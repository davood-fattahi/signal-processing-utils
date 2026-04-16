
import numpy as np
import pandas as pd
from utils import freqfilt
import matplotlib.pyplot as plt


# constants
####
path = "wearable_ppg_acc_sample.csv"
NEEDED_COLS = ["SHSystickSample_ms", "Green-AMB", "AccX", "AccY", "AccZ"]

header_idx = 10
fs = 25
interval = [0,10] # sec
fl = 0.5 # Hz
fh = 12 # Hz
#####

f_N = fs/2
fl_norm = fl/f_N
fh_norm = fh/f_N

df = pd.read_csv(
    path,
    sep=r"[\t,]+",
    engine="python",
    header=header_idx,
    usecols=lambda c: c is not None and str(c).replace("\ufeff", "").strip() in set(NEEDED_COLS),
)


ppg_orig = pd.to_numeric(df["Green-AMB"][int(interval[0]*fs):int(interval[1]*fs)], errors="coerce").to_numpy()
acc_orig = df[["AccX", "AccY", "AccZ"]][int(interval[0]*fs):int(interval[1]*fs)].apply(pd.to_numeric, errors="coerce").to_numpy()
ticks = pd.to_numeric(df["SHSystickSample_ms"][int(interval[0]*fs):int(interval[1]*fs)], errors="coerce").to_numpy()

ppg_filt = freqfilt(ppg_orig, fl_norm, fh_norm, order=4)




fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)

axes[0].plot(ticks, ppg_orig)
axes[0].set_title("ppg_orig")
axes[0].set_xlabel("Ticks")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True)

axes[1].plot(ticks, ppg_filt)
axes[1].set_title("ppg_filt")
axes[1].set_xlabel("Ticks")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True)

plt.tight_layout()
# plt.show()
plt.savefig("ppg_plot.png", dpi=300, bbox_inches="tight")
plt.close('all')



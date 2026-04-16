
import numpy as np
from scipy.signal import resample, resample_poly
import numpy as np
import pandas as pd
from scipy import signal
from fractions import Fraction
from scipy.signal import butter, filtfilt



def freqfilt(signal, fl_norm, fh_norm, order=4):
    """
    Apply Butterworth filter to a signal.

    Parameters:
        signal   : array-like, input signal.
        fl_norm  : float, normalized low cutoff frequency (0.0 to 1.0, where 1.0 is Nyquist).
        fh_norm  : float, normalized high cutoff frequency (0.0 to 1.0, where 1.0 is Nyquist).
        order    : int, order of the filter (default=4).

    Returns:
        Filtered signal (same shape as input).
    """
    signal = np.squeeze(signal)
    # Sanity checks
    if not (0 <= fl_norm <= 1) or not (0 <= fh_norm <= 1):
        raise ValueError("fl_norm and fh_norm must be between 0 and 1.")
    if fl_norm > fh_norm:
        raise ValueError("fl_norm must be <= fh_norm.")


    # No filtering if range covers entire spectrum
    if (fl_norm == 0) and (fh_norm == 1):
        return signal
    # Lowpass filter
    elif fl_norm == 0:
        b, a = butter(order, fh_norm, btype='lowpass')
        return filtfilt(b, a, signal)
    # Highpass filter
    elif fh_norm == 1:
        b, a = butter(order, fl_norm, btype='highpass')
        return filtfilt(b, a, signal)
    # Bandpass filter
    else:
        b, a = butter(order, [fl_norm, fh_norm], btype='band')
        return filtfilt(b, a, signal)



def segmentize_signal(signal, length):
    """
    Returns:
    --------
    np.ndarray
        A NumPy array where each row is a segment of the signal with length equal
        to the expected number of samples for the segment duration. Segments that are
        incomplete are discarded.
    """
    
    expected_len = (len(signal)//length)*length
    signal = signal[0:expected_len]
    signal_seg = np.reshape(signal, (-1, length))
    return signal_seg


def resample_signal_len(arr: np.ndarray, target_len: int,
                        axis: int = 0, pad_mult: int = 12, window=('kaiser', 5.0)) -> np.ndarray:
    """
    Robust polyphase resampling with reflective padding + NaN handling.
    - arr: 1D or ND array
    - target_len: desired length of the resampled signal along `axis`
    - axis: which axis is time
    - pad_mult: padding length ≈ pad_mult*max(up,down) to reduce edge transients
    - window: FIR design for resample_poly (e.g., ('kaiser', 5.0))
    """
    if target_len <= 0:
        raise ValueError("target_len must be > 0")

    x = np.asarray(arr)
    if axis != 0:
        x = np.moveaxis(x, axis, 0)

    orig_len = x.shape[0]
    frac = Fraction(target_len, orig_len).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    if up <= 0 or down <= 0:
        raise ValueError(f"Invalid up/down: {up}/{down}")

    # ensure float and finite (interpolate NaNs)
    x = x.astype(np.float64, copy=False)
    if np.isnan(x).any():
        t = np.arange(x.shape[0])
        if x.ndim == 1:
            m = np.isfinite(x)
            x = np.interp(t, t[m], x[m]) if m.any() else np.zeros_like(x)
        else:
            for ch in range(x.shape[1]):
                col = x[:, ch]
                m = np.isfinite(col)
                x[:, ch] = np.interp(t, t[m], col[m]) if m.any() else 0.0

    # reflective padding
    pad = pad_mult * max(up, down)
    if x.ndim == 1:
        x_pad = np.pad(x, (pad, pad), mode='reflect')
    else:
        x_pad = np.pad(x, ((pad, pad), (0, 0)), mode='reflect')

    # resample padded
    y_pad = resample_poly(x_pad, up, down, axis=0, window=window)

    # compute how many samples padding created in output
    trim = int(np.round(pad * up / down))
    if trim > 0 and y_pad.shape[0] > 2 * trim:
        y = y_pad[trim:-trim, ...]
    else:
        y = y_pad[max(0, trim):, ...]

    # ensure final length matches exactly
    if y.shape[0] != target_len:
        y = resample_poly(y, target_len, y.shape[0], axis=0, window=window)

    if axis != 0:
        y = np.moveaxis(y, 0, axis)
    return y


def resample_signal(arr: np.ndarray, fs_orig: float, fs_target: float,
                    axis: int = 0, pad_mult: int = 12, window=('kaiser', 5.0)) -> np.ndarray:
    """
    Robust polyphase resampling with reflective padding + NaN handling.
    - arr: 1D or 2D array
    - fs_orig, fs_target: floats (uniform sampling)
    - axis: which axis is time, axis on which resampling will be done.
    - pad_mult: padding length ≈ pad_mult*max(up,down) to reduce edge transients
    - window: FIR design for resample_poly (e.g., ('kaiser', 5.0), or ('kaiser', 8.6) for ~60 dB)
    """
    if fs_orig <= 0 or fs_target <= 0:
        raise ValueError("fs must be > 0")

    # Compute integer ratio safely
    frac = Fraction(float(fs_target) / float(fs_orig)).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    if up <= 0 or down <= 0:
        raise ValueError(f"Invalid up/down: {up}/{down}")
    # print(f"Resampling {fs_orig} → {fs_target} Hz (up={up}, down={down})")

    x = np.asarray(arr)
    # move time axis to 0
    if axis != 0:
        x = np.moveaxis(x, axis, 0)

    # ensure float and finite (interpolate NaNs)
    x = x.astype(np.float64, copy=False)
    if np.isnan(x).any():
        t = np.arange(x.shape[0])
        if x.ndim == 1:
            m = np.isfinite(x)
            x = np.interp(t, t[m], x[m]) if m.any() else np.zeros_like(x)
        else:
            for ch in range(x.shape[1]):
                col = x[:, ch]
                m = np.isfinite(col)
                x[:, ch] = np.interp(t, t[m], col[m]) if m.any() else 0.0

    # reflective padding to tame edge transients
    pad = pad_mult * max(up, down)
    if x.ndim == 1:
        x_pad = np.pad(x, (pad, pad), mode='reflect')
    else:
        x_pad = np.pad(x, ((pad, pad), (0, 0)), mode='reflect')

    # resample padded
    y_pad = resample_poly(x_pad, up, down, axis=0, window=window)

    # compute how many samples padding created in output
    trim = int(np.round(pad * up / down))
    if trim > 0:
        if y_pad.shape[0] >= 2*trim:
            y = y_pad[trim:-trim, ...]
        else:
            # fallback if very short
            y = y_pad[max(0, trim):, ...]
    else:
        y = y_pad

    # move axis back
    if axis != 0:
        y = np.moveaxis(y, 0, axis)
    return y



def sigextend(x, N):
    x = np.squeeze(x)
    if np.shape(x)[1]<N:
        M=N-np.shape(x)[1]
        y=np.concatenate((x, x[:,:M]), axis=1)
    return y



    
# def normalize(x):
#     x_min = np.min(x)
#     x_max = np.max(x)
#     x_norm = (x - x_min) / (x_max - x_min + 1e-6)
#     return x_norm



def normalize(x, axis=None):
    x = np.asarray(x)
    x_min = np.min(x, axis=axis, keepdims=True)
    x_max = np.max(x, axis=axis, keepdims=True)
    return (x - x_min) / (x_max - x_min + 1e-6)

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

V_P_KM_S = 6.2
V_S_KM_S = 3.6
BAND_LOW_HZ = 0.5
BAND_HIGH_HZ = 10.0


def bandpass(x: np.ndarray, fs: float, a: float, b: float) -> np.ndarray:
    spec = np.fft.fft(x)
    freqs = np.fft.fftfreq(len(x), d=1.0 / fs)
    spec[(np.abs(freqs) < a) | (np.abs(freqs) > b)] = 0.0
    return np.fft.ifft(spec).real


def envelope(x: np.ndarray, win_s: float, fs: float) -> np.ndarray:
    w = max(1, int(round(win_s * fs)))
    kernel = np.ones(w) / w
    return np.convolve(np.abs(x), kernel, mode="same")


def analyse(csv_file) -> dict:
    path = Path(csv_file)
    d = pd.read_csv(path)
    t = d["time_s"].to_numpy()
    fs = 1.0 / (t[1] - t[0])

    z = d["Z"].to_numpy()
    n = d["N"].to_numpy()
    e = d["E"].to_numpy()

    z_clean = bandpass(z, fs, BAND_LOW_HZ, BAND_HIGH_HZ)
    n_clean = bandpass(n, fs, BAND_LOW_HZ, BAND_HIGH_HZ)
    e_clean = bandpass(e, fs, BAND_LOW_HZ, BAND_HIGH_HZ)

    env_z = envelope(z_clean, 0.5, fs)
    horiz_clean = np.sqrt(n_clean**2 + e_clean**2)
    env_h = envelope(horiz_clean, 0.5, fs)

    idx_p = int(np.argmax(env_z > 0.05 * np.max(env_z)))
    t_p = float(t[idx_p])

    after_indices = np.where(t >= (t_p + 2.0))[0]
    rel_s = int(np.argmax(env_h[after_indices] > 0.10 * np.max(env_h)))
    idx_s = int(after_indices[rel_s])
    t_s = float(t[idx_s])

    peaks, _ = find_peaks(env_h)
    _ = float(t[peaks[int(np.argmax(env_h[peaks]))]]) if len(peaks) > 0 else float(t[int(np.argmax(env_h))])

    r_km = float((t_s - t_p) / ((1.0 / V_S_KM_S) - (1.0 / V_P_KM_S)))
    t_origin = float(t_p - r_km / V_P_KM_S)

    horiz_raw_cms = np.sqrt(n**2 + e**2) * 100.0
    pgv_cms = float(np.max(horiz_raw_cms))
    magnitude = float((np.log10(pgv_cms) + np.log10(r_km) + 1.0) / 0.55)

    return {
        "event": path.stem,
        "t_p_s": t_p,
        "t_s_s": t_s,
        "t_origin_s": t_origin,
        "R_km": r_km,
        "PGV_cm_s": pgv_cms,
        "magnitude": magnitude,
    }


def main() -> None:
    here = Path(__file__).parent
    out_dir = here / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        analyse(here / "data" / "seismogram_A.csv"),
        analyse(here / "data" / "seismogram_B.csv"),
    ]
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "events.csv", index=False)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()

# Practical Work 5 (PW5): Signal Processing — Seismogram Analysis

## 1. Three-Component Record (`seismogram_A.csv`)
- **Figures:** `results/step1_channels.png`, `results/step1_zoom_60s.png`.
- The first, weaker arrival (P-wave) is clearest on the vertical component `Z`, while the later, stronger shaking (S-wave) is largest on the horizontal components (`N` and `E`).
- Zooming into the first 60 s shows that the station is not completely still before the event: background microseism and small instrumental/environmental fluctuations are present.

## 2. Frequency Spectrum (`np.fft.fft` and `np.fft.fftfreq`)
- **Figures:** `results/step2a_fft_index_vs_freq.png`, `results/step2b_loglog_spectra.png`.
- `np.fft.fftfreq` maps discrete FFT bin indices to physical frequencies in Hz (including positive, zero, and negative frequencies). For a real-valued signal, the Fourier transform has Hermitian symmetry, so the magnitude spectrum is symmetric (mirrored) around `0 Hz`.
- The quiet background spectrum highlights low-frequency microseism energy (ocean wave activity), whereas the earthquake adds strong energy across seismic body/surface wave frequencies (around ~0.5–10 Hz).

## 3. Inverse FFT and Manual Band-Pass Filter (`0.5–10 Hz`)
- **Figures:** `results/step3c_removed_z.png`.
- `np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z)` confirms exact reconstruction up to numerical precision; frequency-domain filtering relies on this invertibility and linearity so modified spectral bins map back to a clean time-domain waveform.
- Cut-offs `a = 0.5 Hz` and `b = 10 Hz` suppress ultra-low-frequency microseism/drift below `0.5 Hz` and high-frequency noise above `10 Hz` while keeping the main earthquake signal band.
- `z - z_clean` shows the removed out-of-band components (dominated by low-frequency background/microseism and high-frequency noise).

## 4. Signal Envelope and Window Length
- **Figures:** `results/step4_envelope_windows.png`.
- A window that is too short (`0.05 s`) is jagged and noisy; a window that is too long (`5.0 s`) oversmooths and smears arrival onset times and peak amplitudes. A `0.5 s` window balances smoothness and temporal resolution.

## 5. P and S Arrival Times vs. Peak Shaking
- **Figures:** `results/step5_arrivals.png`.
- Using the peak (`find_peaks` maximum) instead of the onset (`t_P`, `t_S`) overestimates `t_S - t_P` because S-wave energy builds up and rings after the wave first arrives, which would bias the computed distance `R` upward.

## 6. Distance `R` and Origin Time
- Using `v_P = 6.2 km/s` and `v_S = 3.6 km/s`:
  $$R = \frac{t_S - t_P}{\frac{1}{v_S} - \frac{1}{v_P}}, \qquad t_{\text{origin}} = t_P - \frac{R}{v_P}$$
- Because `1 / v_S - 1 / v_P` is fixed, a `1 s` uncertainty in `t_S` shifts `R` by a constant scale factor (~`8.58 km` per `1 s`).

## 7. Spectrogram (`scipy.signal.spectrogram`, `0–10 Hz`)
- **Figures:** `results/step7_spectrogram.png`.
- P-waves arrive first with higher-frequency content, S-waves follow with strong horizontal/body-wave energy, and later surface waves arrive with lower frequencies and longer duration.
- Unlike a single global spectrum from Step 2 (which averages across time), the spectrogram shows **when** each frequency band arrives.

## 8–10. Magnitude, Multi-Event Pipeline (`events.csv`, `report.txt`), and Snakemake
- Magnitude is computed via:
  $$M = \frac{\log_{10}(\text{PGV [cm/s]}) + \log_{10}(R \text{ [km]}) + 1.0}{0.55}$$
- Including `log10(R)` corrects for geometric spreading/attenuation with distance; ignoring it would underestimate the magnitude of a more distant earthquake. Increasing `M` by `1.0` unit corresponds to `10^0.55` (~`3.55x`) larger `PGV` at the same distance under this regional formula.
- `analyse.py` writes `results/events.csv` for both `seismogram_A.csv` and `seismogram_B.csv`, and `report.py` writes `results/report.txt` identifying which event is closer and which is stronger.
- **Snakemake (`snakemake --cores 1`):**
  - `(a)` Deleting `results/` and running `snakemake --cores 1` runs `analyse` then `report` to produce `results/events.csv` and `results/report.txt`.
  - `(b)` Running again reports nothing to be done because outputs are up to date.
  - `(c)` Changing only summary wording in `report.py` reruns only `report`.
  - `(d)` Changing cut-off `b` in `analyse.py` reruns `analyse` (updating `results/events.csv`) and consequently reruns `report` (since `results/events.csv` is an input to `report`), whereas raw input seismograms are untouched.

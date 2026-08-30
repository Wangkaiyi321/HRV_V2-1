"""HRV frequency-domain analysis from preprocessed NNI files.

Reads a validated NNI table (the ``validated_nni.csv`` produced by
``hrv_time_domain.py``, or an equivalent .xlsx/.csv with the same columns)
and computes block-level and condition-level power spectral density (PSD)
plus the standard frequency-band metrics (VLF/LF/HF/Total/LF-HF ratio).

This script deliberately does NOT re-filter the ECG, re-detect R peaks, or
re-decide artifact correction -- that is ``hrv_preprocess.py``'s job. It also
does not run significance tests; only descriptive group mean +/- 95% CI.

THIS IS A FIRST DRAFT. Several steps in Frequency-Domain.txt were
underspecified and required a judgment call to implement. Every such call is
marked "DESIGN DECISION" in a comment at the point it is made, and is
summarized again in analysis_manifest.json under
"design_decisions_pending_confirmation". Read and confirm/override them
before trusting the numbers.

Pipeline (mirrors Frequency-Domain.txt, step numbers in comments below):
    1. Load NNI table -> schema validation -> Participant/Time/Condition/Block
    2. Linear detrend the irregular NNI sequence (per block)
    3. Resample to a uniform 4 Hz grid via linear interpolation
    4. Spectral estimation:
         Resting -> straight FFT, epoch = full block (~120 s), NFFT = 1024
         Task    -> Welch, Hamming window, nperseg = 720, noverlap = 360,
                    NFFT = 4096
    5-7. Block-level PSD -> average -> condition-level PSD
    8. Triangular-weighting smoothing, half-width 0.02 Hz
    9. Band integration on the SMOOTHED PSD (trapezoidal)
    10. VLF/LF/HF/Total/LF-HF/log(LF/HF)/LF%/HF%
    11. Condition-level aggregation of block-level band-power metrics

Example::

    python hrv_frequency_domain.py --input hrv_time_domain_output/validated_nni.csv \
        --output-dir hrv_frequency_output
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal, stats

# ---------------------------------------------------------------------------
# Fixed analysis parameters, transcribed 1:1 from Frequency-Domain.txt.
# These are NOT exposed as CLI flags: they are not open decisions, they are
# already-specified numbers. If you want them configurable later, say so and
# I will move them into a researcher_approved_*.json like the other scripts.
# ---------------------------------------------------------------------------
RESAMPLE_HZ = 4.0

REST_NFFT = 1024
REST_WINDOW = "hamming"  # confirmed with researcher: match Task's taper, independent of Task's segment length

TASK_FS = 4.0
TASK_WINDOW = "hamming"
TASK_NPERSEG = 720  # 180 s * 4 Hz
TASK_NOVERLAP = 360  # 50%
TASK_NFFT = 4096

SMOOTH_HALFWIDTH_HZ = 0.02

MAX_INTERP_GAP_BEATS = 3  # researcher-confirmed cap: gaps of ineligible beats longer than
# this are not bridged, the whole block is excluded instead (see build_block_series).

# VLF removed entirely: at 120s (rest) / 180s (task) neither epoch resolves
# 0.003 Hz (period ~333 s) reliably, and computing it under two different
# epoch lengths with two different reliability caveats was more confusing
# than useful. Total power = LF + HF, matching the original spec text.
BAND_EDGES_HZ = {
    "LF": (0.04, 0.15),
    "HF": (0.15, 0.4),
}

REQUIRED_NNI_COLUMNS = {
    "participant", "Time", "Condition", "Block",
    "nni_corrected_ms", "analysis_eligible",
}
RESTING_CONDITIONS = ("EO", "EC")
RESTING_TIMES = ("Pre", "Post")


# ---------------------------------------------------------------------------
# Argument parsing / IO
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    default_input = project_root / "hrv_time_domain_output" / "validated_nni.csv"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=default_input,
                         help="validated_nni.csv (or equivalent .xlsx/.csv) with "
                              "Participant/Time/Condition/Block + nni_corrected_ms + analysis_eligible.")
    parser.add_argument("--output-dir", type=Path, default=project_root / "hrv_frequency_output")
    return parser.parse_args()


def load_nni(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(path)
    else:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = REQUIRED_NNI_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"SCHEMA_ERROR: {path} lacks required columns: {', '.join(sorted(missing))}")
    return frame


# ---------------------------------------------------------------------------
# Step 2-3: detrend + 4 Hz resample of one block's NNI sequence
# ---------------------------------------------------------------------------
@dataclass
class BlockSeries:
    participant: str
    time: str
    condition: str
    block: str
    t_s: np.ndarray
    x_ms: np.ndarray
    n_beats: int
    duration_s: float
    status: str  # "" (ok) or an exclusion reason


def fill_bounded_gaps(nni_ms: np.ndarray, eligible: np.ndarray, max_gap_beats: int) -> tuple[np.ndarray, bool]:
    """Linearly interpolate runs of ineligible beats up to max_gap_beats long
    (bridges the NNI *value* only; the interpolated beats still occupy their
    own position in the sequence, so the cumulative time axis stays intact).
    A run touching either edge of the block, or longer than max_gap_beats,
    cannot be safely bridged (no known value on one side, or too long a
    stretch to trust a straight line) -- those return unresolved=True so the
    caller can exclude the whole block."""
    values = nni_ms.copy()
    n = len(values)
    i = 0
    unresolved = False
    while i < n:
        if eligible[i]:
            i += 1
            continue
        j = i
        while j < n and not eligible[j]:
            j += 1
        run_len = j - i
        if i == 0 or j == n or run_len > max_gap_beats:
            unresolved = True
        else:
            left, right = values[i - 1], values[j]
            for k in range(run_len):
                values[i + k] = left + (right - left) * (k + 1) / (run_len + 1)
        i = j
    return values, unresolved


def build_block_series(participant: str, time: str, condition: str, block: str,
                        group: pd.DataFrame) -> BlockSeries:
    eligible = group["analysis_eligible"].to_numpy(dtype=bool)
    n_beats = len(group)
    nni_ms_raw = group["nni_corrected_ms"].to_numpy(dtype=float)

    # Beats hrv_preprocess.py already left as "excluded" (raw_missing /
    # manual_excluded / qc_excluded / artifact_excluded) are ones IT declined
    # to interpolate -- typically because the artifact run exceeded its own
    # max_consecutive_artifacts cap. Here we bridge short remaining gaps
    # (<= MAX_INTERP_GAP_BEATS) so the block stays usable for spectral
    # reconstruction; longer gaps still exclude the whole block rather than
    # fabricate an extended flat stretch that would suppress real HF power
    # in that span. This is a SEPARATE, more permissive cap than
    # hrv_preprocess.py's -- if you want the two to match, the cleaner fix is
    # raising max_consecutive_artifacts upstream so both scripts see the same
    # "already fine" data.
    if not eligible.all():
        nni_ms_raw, unresolved = fill_bounded_gaps(nni_ms_raw, eligible, MAX_INTERP_GAP_BEATS)
        if unresolved:
            return BlockSeries(participant, time, condition, block, np.array([]), np.array([]), n_beats, 0.0,
                                "excluded_gap_too_long_or_at_edge")

    nni_ms = nni_ms_raw
    if len(nni_ms) < 4:
        return BlockSeries(participant, time, condition, block, np.array([]), np.array([]), n_beats, 0.0,
                            "excluded_insufficient_beats")

    # Irregular time axis: cumulative sum of NNI durations, beat onset at t=0.
    irregular_t_s = np.concatenate(([0.0], np.cumsum(nni_ms[:-1]))) / 1000.0
    duration_s = irregular_t_s[-1] + nni_ms[-1] / 1000.0

    # Step 2: linear detrend (applied to the irregular NNI value sequence,
    # per the order given in the spec -- detrend happens BEFORE resampling).
    detrended_ms = signal.detrend(nni_ms, type="linear")

    # Step 3: uniform 4 Hz axis + linear interpolation.
    n_uniform = int(np.floor(duration_s * RESAMPLE_HZ)) + 1
    uniform_t_s = np.arange(n_uniform) / RESAMPLE_HZ
    uniform_t_s = uniform_t_s[uniform_t_s <= irregular_t_s[-1]]
    if len(uniform_t_s) < 4:
        return BlockSeries(participant, time, condition, block, np.array([]), np.array([]), n_beats, duration_s,
                            "excluded_insufficient_duration")
    resampled_ms = np.interp(uniform_t_s, irregular_t_s, detrended_ms)

    return BlockSeries(participant, time, condition, block, uniform_t_s, resampled_ms, n_beats, duration_s, "")


# ---------------------------------------------------------------------------
# Step 4: spectral estimation
# ---------------------------------------------------------------------------
def resting_fft_psd(x_ms: np.ndarray, fs: float = RESAMPLE_HZ, nfft: int = REST_NFFT) -> tuple[np.ndarray, np.ndarray]:
    """Windowed FFT periodogram, zero-padded to NFFT. Scaling divides by the
    window's own power (sum of squared window coefficients), not just N, so
    the taper doesn't bias the absolute PSD magnitude -- and it uses N (true
    sample count), not NFFT, so zero-padding only densifies the frequency
    axis, per your note that it must not inflate apparent resolution."""
    n = len(x_ms)
    window = signal.windows.get_window(REST_WINDOW, n) if REST_WINDOW else np.ones(n)
    windowed = x_ms * window
    spectrum = np.fft.rfft(windowed, n=nfft)
    psd = (np.abs(spectrum) ** 2) / (fs * np.sum(window ** 2))
    psd[1:-1] *= 2.0  # one-sided spectrum: double all bins except DC and Nyquist
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, psd


def task_welch_psd(x_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(TASK_NPERSEG, len(x_ms))
    noverlap = min(TASK_NOVERLAP, nperseg - 1) if nperseg > 1 else 0
    freqs, psd = signal.welch(
        x_ms, fs=TASK_FS, window=TASK_WINDOW, nperseg=nperseg,
        noverlap=noverlap, nfft=TASK_NFFT, detrend=False, scaling="density",
    )
    return freqs, psd


def compute_block_psd(block: BlockSeries) -> tuple[np.ndarray, np.ndarray]:
    if block.condition == "Task":
        return task_welch_psd(block.x_ms)
    return resting_fft_psd(block.x_ms)


# ---------------------------------------------------------------------------
# Step 8: triangular-weighting smoothing
# ---------------------------------------------------------------------------
def triangular_smooth(freqs: np.ndarray, psd: np.ndarray, halfwidth_hz: float = SMOOTH_HALFWIDTH_HZ) -> np.ndarray:
    if len(freqs) < 3:
        return psd.copy()
    df = freqs[1] - freqs[0]
    half_bins = max(1, int(round(halfwidth_hz / df)))
    kernel_x = np.arange(-half_bins, half_bins + 1)
    kernel = 1.0 - np.abs(kernel_x) / (half_bins + 1)
    kernel = kernel / kernel.sum()
    return np.convolve(psd, kernel, mode="same")


# ---------------------------------------------------------------------------
# Step 9-10: band integration
# ---------------------------------------------------------------------------
def band_power(freqs: np.ndarray, psd: np.ndarray, low_hz: float, high_hz: float) -> float:
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if mask.sum() < 2:
        return np.nan
    integrate = getattr(np, "trapezoid", None) or np.trapz  # numpy >=2.0 renamed trapz -> trapezoid
    return float(integrate(psd[mask], freqs[mask]))


def band_metrics_row(freqs: np.ndarray, smoothed_psd: np.ndarray) -> dict[str, float]:
    lf = band_power(freqs, smoothed_psd, *BAND_EDGES_HZ["LF"])
    hf = band_power(freqs, smoothed_psd, *BAND_EDGES_HZ["HF"])
    total = lf + hf
    lf_hf = lf / hf if hf else np.nan
    return {
        "LF_power": lf, "HF_power": hf, "Total_power": total,
        "LF_HF_ratio": lf_hf,
        "log_LF_HF_ratio": np.log(lf_hf) if lf_hf and lf_hf > 0 else np.nan,
        "LF_percent": (lf / total * 100.0) if total else np.nan,
        "HF_percent": (hf / total * 100.0) if total else np.nan,
    }


# ---------------------------------------------------------------------------
# Group-level mean +/- 95% CI across participants, per frequency bin
# (mirrors hrv_time_domain.py's t-based CI so the two scripts stay
# methodologically consistent).
# ---------------------------------------------------------------------------
def mean_ci_across_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = matrix.shape[0]
    mean = np.nanmean(matrix, axis=0)
    if n >= 2:
        se = np.nanstd(matrix, axis=0, ddof=1) / np.sqrt(n)
        ci_half = stats.t.ppf(0.975, n - 1) * se
        lower, upper = mean - ci_half, mean + ci_half
    else:
        lower = upper = np.full_like(mean, np.nan)
    return mean, lower, upper, n


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def process_all_blocks(nni: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Returns (block_band_power_df, raw_psd_store, smoothed_psd_store).

    *_psd_store: {(participant, time, condition, block): (freqs, psd)}
    """
    rows: list[dict[str, object]] = []
    raw_store: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
    smooth_store: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    keys = ["participant", "Time", "Condition", "Block"]
    for (participant, time, condition, block), group in nni.groupby(keys, dropna=False, sort=True):
        series = build_block_series(participant, time, condition, block, group)
        row: dict[str, object] = {
            "Participant": participant, "Time": time, "Condition": condition, "Block": block,
            "n_beats": series.n_beats, "duration_s": series.duration_s, "status": series.status or "ok",
        }
        if series.status:  # non-empty status string == excluded
            rows.append(row)
            continue

        freqs, psd = compute_block_psd(series)
        smoothed = triangular_smooth(freqs, psd)
        key = (participant, time, condition, block)
        raw_store[key] = (freqs, psd)
        smooth_store[key] = (freqs, smoothed)
        row.update(band_metrics_row(freqs, smoothed))
        rows.append(row)

    return pd.DataFrame(rows), raw_store, smooth_store


def condition_band_power(block_band_power: pd.DataFrame) -> pd.DataFrame:
    """Step 11: average block-level band-power metrics -> condition-level."""
    metric_cols = ["LF_power", "HF_power", "Total_power",
                   "LF_HF_ratio", "log_LF_HF_ratio", "LF_percent", "HF_percent"]
    usable = block_band_power.loc[block_band_power["status"].eq("ok")]
    rows: list[dict[str, object]] = []
    for (participant, time, condition), group in usable.groupby(["Participant", "Time", "Condition"], sort=True):
        row: dict[str, object] = {"Participant": participant, "Time": time, "Condition": condition,
                                   "n_blocks_used": len(group)}
        for col in metric_cols:
            row[col] = group[col].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def collapse_participant_condition_psd(store: dict, time: str, condition: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """One PSD curve per participant for a given Time/Condition: average
    across that participant's own blocks first (used for condition-level
    plots, so each participant contributes exactly one curve to the CI)."""
    by_participant: dict[str, list[np.ndarray]] = {}
    freqs_ref = None
    for (participant, t, c, _block), (freqs, psd) in store.items():
        if t != time or c != condition:
            continue
        freqs_ref = freqs
        by_participant.setdefault(participant, []).append(psd)
    return {p: (freqs_ref, np.mean(np.vstack(curves), axis=0)) for p, curves in by_participant.items()}


def block_index_psd(store: dict, time: str, condition: str) -> dict[str, dict[str, np.ndarray]]:
    """{block_label: {participant: psd}} for a given Time/Condition, used for
    block-level plots (one line per block index, e.g. EO1/EO2/EO3, each
    line's CI computed across participants -- see DESIGN DECISION in chat
    about what "block-level ... participant-level PSD" CI means)."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for (participant, t, c, block), (_freqs, psd) in store.items():
        if t != time or c != condition:
            continue
        out.setdefault(block, {})[participant] = psd
    return out


def plot_condition_level(store: dict, output_dir: Path, suffix: str) -> None:
    conditions = [("Pre", "EO"), ("Pre", "EC"), ("Post", "EO"), ("Post", "EC"), ("Task", "Task")]
    for time, condition in conditions:
        by_participant = collapse_participant_condition_psd(store, time, condition)
        if not by_participant:
            continue
        freqs = next(iter(by_participant.values()))[0]
        matrix = np.vstack([psd for _freqs, psd in by_participant.values()])
        mean, lower, upper, n = mean_ci_across_rows(matrix)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(freqs, mean, color="C0", label=f"mean (n={n})")
        ax.fill_between(freqs, lower, upper, color="C0", alpha=0.25, label="95% CI")
        ax.set_xlim(0, 0.5)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("PSD (ms$^2$/Hz)")
        ax.set_title(f"{time} {condition} - condition-level {suffix} PSD")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"condition_{time}_{condition}_{suffix}_psd.png", dpi=150)
        plt.close(fig)


def plot_block_level(store: dict, output_dir: Path, suffix: str) -> None:
    for time in RESTING_TIMES:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for ax, condition in zip(axes, RESTING_CONDITIONS):
            by_block = block_index_psd(store, time, condition)
            for block_label in sorted(by_block):
                participants = by_block[block_label]
                freqs = next(f for (p, t, c, b), (f, _psd) in store.items()
                             if t == time and c == condition and b == block_label)
                matrix = np.vstack(list(participants.values()))
                mean, lower, upper, n = mean_ci_across_rows(matrix)
                line, = ax.plot(freqs, mean, label=f"{block_label} (n={n})")
                ax.fill_between(freqs, lower, upper, color=line.get_color(), alpha=0.2)
            ax.set_xlim(0, 0.5)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_title(condition)
            ax.legend()
        axes[0].set_ylabel("PSD (ms$^2$/Hz)")
        fig.suptitle(f"{time} - block-level {suffix} PSD")
        fig.tight_layout()
        fig.savefig(output_dir / f"block_{time}_{suffix}_psd.png", dpi=150)
        plt.close(fig)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    args = parse_args()
    nni = load_nni(args.input)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    block_band_power, raw_store, smooth_store = process_all_blocks(nni)
    condition_power = condition_band_power(block_band_power)

    block_band_power.to_csv(args.output_dir / "block_band_power.csv", index=False, encoding="utf-8-sig")
    condition_power.to_csv(args.output_dir / "condition_band_power.csv", index=False, encoding="utf-8-sig")
    excluded = block_band_power.loc[block_band_power["status"].ne("ok")]
    excluded.to_csv(args.output_dir / "frequency_domain_exclusions.csv", index=False, encoding="utf-8-sig")

    plot_condition_level(raw_store, figures_dir, "raw")
    plot_condition_level(smooth_store, figures_dir, "smoothed")
    plot_block_level(raw_store, figures_dir, "raw")
    plot_block_level(smooth_store, figures_dir, "smoothed")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256(Path(__file__)),
        "input_file": {"path": str(args.input), "sha256": sha256(args.input)},
        "fixed_parameters": {
            "resample_hz": RESAMPLE_HZ, "rest_nfft": REST_NFFT, "rest_window": REST_WINDOW,
            "task_fs": TASK_FS, "task_window": TASK_WINDOW, "task_nperseg": TASK_NPERSEG,
            "task_noverlap": TASK_NOVERLAP, "task_nfft": TASK_NFFT,
            "smooth_halfwidth_hz": SMOOTH_HALFWIDTH_HZ, "band_edges_hz": BAND_EDGES_HZ,
            "max_interp_gap_beats": MAX_INTERP_GAP_BEATS,
        },
        "resolved_design_decisions": [
            "Resting FFT uses a Hamming taper, same as Task, with window-power-corrected PSD scaling; "
            "this is independent of Task's 180s/nperseg=720 segment length.",
            "VLF removed entirely (not resolvable at 120s or 180s epochs); Total_power = LF + HF.",
            "Gaps of ineligible beats up to MAX_INTERP_GAP_BEATS (3) consecutive beats are linearly "
            "interpolated to keep the block contiguous; longer/edge gaps still exclude the whole block. "
            "RMSSD in hrv_time_domain.py was deliberately NOT changed to bypass its adjacent-pair gap "
            "check -- if more data should count there, raise hrv_preprocess.py's max_consecutive_artifacts "
            "instead, upstream.",
        ],
        "design_decisions_still_open": [
            "Block-level plots show one line per block index (EO1/EO2/EO3), each CI computed across "
            "participants; condition-level plots collapse each participant to one curve first, then "
            "compute CI across participants. Confirmed workable but not yet validated on real data.",
        ],
        "python": sys.version, "platform": platform.platform(),
    }
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote frequency-domain outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

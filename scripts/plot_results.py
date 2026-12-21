"""Create the four Section 7 figures and print their sanity checks."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "figures"

GLOBAL_SHALLOW = "#0072B2"
GLOBAL_DEEP = "#D55E00"
LOCAL_SHALLOW = "#009E73"
LOCAL_DEEP = "#CC79A7"
FIT_COLOR = "#000000"


def _select(frame: pd.DataFrame, sort_by: str, **filters: object) -> pd.DataFrame:
    selected = frame
    for column, value in filters.items():
        selected = selected[selected[column] == value]
    if selected.empty:
        raise ValueError(f"No rows match {filters}")
    return selected.sort_values(sort_by)


def _require_positive_intervals(frame: pd.DataFrame, label: str) -> None:
    columns = ["var_grad", "ci_low", "ci_high"]
    if (frame[columns] <= 0).any().any():
        raise ValueError(
            f"{label} has a non-positive variance or confidence limit"
        )


def _fit_exponential(
    num_qubits: np.ndarray,
    variance: np.ndarray,
) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(num_qubits, np.log2(variance), deg=1)
    fitted = slope * num_qubits + intercept
    observed = np.log2(variance)
    residual = float(np.sum((observed - fitted) ** 2))
    total = float(np.sum((observed - np.mean(observed)) ** 2))
    r_squared = 1.0 - residual / total
    return float(2.0**intercept), float(-slope), r_squared


def _plot_series(
    axis: plt.Axes,
    x_values: np.ndarray,
    frame: pd.DataFrame,
    color: str,
    label: str,
) -> None:
    axis.plot(
        x_values,
        frame["var_grad"].to_numpy(dtype=float),
        marker="o",
        color=color,
        label=label,
    )
    axis.fill_between(
        x_values,
        frame["ci_low"].to_numpy(dtype=float),
        frame["ci_high"].to_numpy(dtype=float),
        color=color,
        alpha=0.2,
        linewidth=0,
    )


def _outside_legend(axis: plt.Axes, anchor_y: float = 1.0) -> None:
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, anchor_y),
        borderaxespad=0.0,
        frameon=False,
    )


def _style_variance_axis(axis: plt.Axes, xlabel: str, title: str) -> None:
    axis.set_yscale("log")
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Gradient variance")
    axis.set_title(title)
    axis.grid(True, which="both", axis="y", alpha=0.3)


def _save(figure: plt.Figure, filename: str) -> None:
    path = FIGURE_DIR / filename
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {path}", flush=True)


def _plot_scaling(experiment: pd.DataFrame) -> tuple[float, float, float, float]:
    shallow_global = _select(
        experiment,
        "num_qubits",
        regime="shallow",
        observable="global",
        mode="uniform",
    )
    deep_global = _select(
        experiment,
        "num_qubits",
        regime="deep",
        observable="global",
        mode="uniform",
    )
    shallow_local = _select(
        experiment,
        "num_qubits",
        regime="shallow",
        observable="local",
        mode="uniform",
    )
    deep_local = _select(
        experiment,
        "num_qubits",
        regime="deep",
        observable="local",
        mode="uniform",
    )
    shallow_fit = _fit_exponential(
        shallow_global["num_qubits"].to_numpy(dtype=float),
        shallow_global["var_grad"].to_numpy(dtype=float),
    )
    deep_fit = _fit_exponential(
        deep_global["num_qubits"].to_numpy(dtype=float),
        deep_global["var_grad"].to_numpy(dtype=float),
    )

    figure, axis = plt.subplots(figsize=(10.8, 5.6))
    series = (
        (shallow_global, GLOBAL_SHALLOW, "Global, shallow L=4"),
        (deep_global, GLOBAL_DEEP, "Global, deep L=2N"),
        (shallow_local, LOCAL_SHALLOW, "Local, shallow L=4"),
        (deep_local, LOCAL_DEEP, "Local, deep L=2N"),
    )
    for frame, color, label in series:
        _plot_series(
            axis,
            frame["num_qubits"].to_numpy(dtype=float),
            frame,
            color,
            label,
        )

    deep_qubits = deep_global["num_qubits"].to_numpy(dtype=float)
    deep_a, deep_b, deep_r2 = deep_fit
    axis.plot(
        deep_qubits,
        deep_a * 2.0 ** (-deep_b * deep_qubits),
        color=FIT_COLOR,
        linestyle="--",
        label="Deep global fit",
    )
    shallow_a, shallow_b, shallow_r2 = shallow_fit
    axis.text(
        1.02,
        1.0,
        "\n".join(
            (
                "Global gradient variance",
                r"$a \times 2^{-bN}$",
                f"Deep: a={deep_a:.3f}, b={deep_b:.3f}, "
                f"$R^2$={deep_r2:.3f}",
                f"Shallow: a={shallow_a:.3f}, b={shallow_b:.3f}, "
                f"$R^2$={shallow_r2:.3f}",
            )
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=10,
    )
    _style_variance_axis(
        axis,
        "Number of qubits, N",
        "Global vs local gradient variance",
    )
    _outside_legend(axis, anchor_y=0.58)
    _save(figure, "fig1_global_vs_local_scaling.png")
    return shallow_b, shallow_r2, deep_b, deep_r2


def _plot_depth(experiment: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(10.2, 5.4))
    for observable, color, label in (
        ("global", GLOBAL_DEEP, "Global"),
        ("local", LOCAL_SHALLOW, "Local"),
    ):
        frame = _select(
            experiment,
            "depth",
            num_qubits=8,
            observable=observable,
            mode="uniform",
        )
        _plot_series(
            axis,
            frame["depth"].to_numpy(dtype=float),
            frame,
            color,
            label,
        )
    _style_variance_axis(
        axis,
        "Circuit depth, L",
        "Depth transition at N = 8",
    )
    _outside_legend(axis)
    _save(figure, "fig2_depth_transition.png")


def _plot_mitigation(experiment: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(10.2, 5.4))
    for mode, color, label in (
        ("uniform", GLOBAL_SHALLOW, "Uniform"),
        ("identity_init", GLOBAL_DEEP, "Identity initialization"),
    ):
        frame = _select(
            experiment,
            "num_qubits",
            depth=8,
            observable="global",
            mode=mode,
        )
        _plot_series(
            axis,
            frame["num_qubits"].to_numpy(dtype=float),
            frame,
            color,
            label,
        )
    _style_variance_axis(
        axis,
        "Number of qubits, N",
        "Initialization mitigation at L = 8",
    )
    _outside_legend(axis)
    _save(figure, "fig3_mitigation_comparison.png")


def _plot_histograms(grads_n4: np.ndarray, grads_n12: np.ndarray) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    axes[0].hist(
        grads_n4,
        bins=40,
        color=GLOBAL_SHALLOW,
        density=True,
        edgecolor="white",
    )
    axes[0].set_xlim(-0.7, 0.7)
    axes[0].set_title("N = 4")

    axes[1].hist(
        grads_n12,
        bins=40,
        range=(-0.05, 0.05),
        color=GLOBAL_DEEP,
        density=True,
        edgecolor="white",
    )
    axes[1].axvline(
        -0.03,
        color=FIT_COLOR,
        linestyle="--",
        label="±0.03",
    )
    axes[1].axvline(0.03, color=FIT_COLOR, linestyle="--")
    axes[1].set_xlim(-0.05, 0.05)
    axes[1].set_title("N = 12")
    axes[1].legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=False,
    )

    for axis in axes:
        axis.set_xlabel(r"Gradient, $\partial C/\partial\theta_0$")
        axis.set_ylabel("Probability density")
    figure.suptitle("Raw gradient concentration")
    _save(figure, "fig4_gradient_histograms.png")


def _strictly_decreasing(values: np.ndarray) -> bool:
    return bool(values.size > 1 and np.all(values[:-1] > values[1:]))


def _report_checks(
    experiments: list[pd.DataFrame],
    scaling: pd.DataFrame,
    mitigation: pd.DataFrame,
    deep_b: float,
    deep_r2: float,
    grads_n4: np.ndarray,
    grads_n12: np.ndarray,
) -> bool:
    max_abs_mean = float(
        np.max(np.abs(pd.concat([frame["mean_grad"] for frame in experiments])))
    )
    zero_mean_ok = max_abs_mean < 0.05

    monotonic = {
        "shallow global": _strictly_decreasing(
            _select(
                scaling,
                "num_qubits",
                regime="shallow",
                observable="global",
                mode="uniform",
            )["var_grad"].to_numpy()
        ),
        "deep global": _strictly_decreasing(
            _select(
                scaling,
                "num_qubits",
                regime="deep",
                observable="global",
                mode="uniform",
            )["var_grad"].to_numpy()
        ),
        "experiment 3 global": _strictly_decreasing(
            _select(
                mitigation,
                "num_qubits",
                observable="global",
                mode="uniform",
            )["var_grad"].to_numpy()
        ),
    }
    monotonic_ok = all(monotonic.values())
    fit_ok = 0.85 <= deep_b <= 1.15 and deep_r2 > 0.97

    n4_min = float(np.min(grads_n4))
    n4_max = float(np.max(grads_n4))
    n4_ok = n4_min <= -0.45 and n4_max >= 0.45
    within_narrow = float(np.mean(np.abs(grads_n12) <= 0.03))
    n12_ok = within_narrow >= 0.95

    print(
        f"Zero-mean check: {'PASS' if zero_mean_ok else 'FAIL'} "
        f"(max |mean_grad|={max_abs_mean:.4f})",
        flush=True,
    )
    monotonic_detail = ", ".join(
        f"{name}={'yes' if passed else 'no'}"
        for name, passed in monotonic.items()
    )
    print(
        f"Monotonic decay check: {'PASS' if monotonic_ok else 'FAIL'} "
        f"({monotonic_detail})",
        flush=True,
    )
    print(
        f"Exponential fit check: {'PASS' if fit_ok else 'FAIL'} "
        f"(deep global b={deep_b:.4f}, R^2={deep_r2:.4f})",
        flush=True,
    )
    print(
        "Histogram check: "
        f"{'PASS' if n4_ok and n12_ok else 'FAIL'} "
        f"(N=4 range=[{n4_min:.3f}, {n4_max:.3f}], "
        f"N=12 within ±0.03: {within_narrow:.1%})",
        flush=True,
    )
    return zero_mean_ok and monotonic_ok and fit_ok and n4_ok and n12_ok


def main() -> None:
    """Write all four figures, then report the Section 7 checks."""
    scaling = pd.read_csv(DATA_DIR / "exp1_qubit_scaling.csv")
    depth = pd.read_csv(DATA_DIR / "exp2_depth_sweep.csv")
    mitigation = pd.read_csv(DATA_DIR / "exp3_mitigation.csv")
    with np.load(DATA_DIR / "exp4_raw_grads.npz") as raw:
        grads_n4 = np.asarray(raw["grads_n4"], dtype=np.float64)
        grads_n12 = np.asarray(raw["grads_n12"], dtype=np.float64)

    _require_positive_intervals(scaling, "Experiment 1")
    _require_positive_intervals(depth, "Experiment 2")
    _require_positive_intervals(mitigation, "Experiment 3")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    _shallow_b, _shallow_r2, deep_b, deep_r2 = _plot_scaling(scaling)
    _plot_depth(depth)
    _plot_mitigation(mitigation)
    _plot_histograms(grads_n4, grads_n12)
    passed = _report_checks(
        [scaling, depth, mitigation],
        scaling,
        mitigation,
        deep_b,
        deep_r2,
        grads_n4,
        grads_n12,
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

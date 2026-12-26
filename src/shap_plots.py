import matplotlib.pyplot as plt
import numpy as np


def summary(values, features, names, folder):
    order = np.argsort(np.abs(values).mean(axis=0))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.asarray(names)[order], np.abs(values[:, order]).mean(axis=0))
    ax.set_xlabel("Mean absolute SHAP value (log-odds)")
    ax.set_title("LightGBM feature contributions")
    fig.tight_layout()
    fig.savefig(folder / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(8, 6))
    for position, column in enumerate(order):
        feature = features[:, column]
        span = np.ptp(feature)
        colour = (feature - feature.min()) / span if span else np.zeros_like(feature)
        dots = ax.scatter(values[:, column], position + rng.uniform(-0.25, 0.25, len(feature)),
                          c=colour, cmap="coolwarm", vmin=0, vmax=1, s=8, alpha=0.6)
    ax.set_yticks(range(len(names)), np.asarray(names)[order])
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("SHAP value (log-odds)")
    ax.set_title("LightGBM SHAP summary")
    fig.colorbar(dots, ax=ax, label="Feature value, scaled within feature")
    fig.tight_layout()
    fig.savefig(folder / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def waterfall(values, names, base, path):
    order = np.argsort(np.abs(values))[::-1]
    ordered = values[order]
    starts = base + np.cumsum(np.r_[0.0, ordered[:-1]])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(order)), ordered, left=starts,
            color=["#d65f5f" if value > 0 else "#4c78a8" for value in ordered])
    ax.set_yticks(range(len(order)), np.asarray(names)[order])
    ax.invert_yaxis()
    ax.set_xlabel("Raw margin (log-odds)")
    ax.set_title(f"LightGBM SHAP waterfall | base {base:.3f} → {base + values.sum():.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

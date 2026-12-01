import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def biplot(
    df: pd.DataFrame,
    feature_names: list[str],
    scores: np.ndarray,
    loadings: np.ndarray,
    colorby_cat: str,
    top_n: int,
    legend_loc: str = "best",
) -> None:
    """Plots a dual-axis 2D PCA biplot of sample scores and top feature loadings.

    Displays sample scores on the primary (bottom and left) axes colored by a
    categorical column, and overlays the top feature loadings on secondary
    (top and right) axes. Both coordinate systems are centered at (0, 0) and
    proportionally scaled so loading directions align with the score space.

    Args:
        df: DataFrame containing the categorical column used to color samples.
            Must align row-wise with `scores`.
        feature_names: Names of the input features corresponding to the rows of
            `loadings`.
        scores: PCA-transformed sample coordinates of shape
            `(n_samples, n_components)` with at least 2 components. Only the
            first two components (PC1, PC2) are plotted.
        loadings: PCA feature loadings of shape `(n_features, n_components)`
            with at least 2 components. All columns are used to rank top
            features per component; only the first two components are plotted.
        colorby_cat: Column name in `df` used to group and color scatter points.
            Missing values are labeled as `"Missing"`.
        top_n: Number of top features to draw as loading vectors, selected by
            taking the highest absolute-loading feature per PC (deduplicated in
            PC order) followed by remaining features in original column order.
            If 0 or negative, no arrows are plotted.
        legend_loc: Matplotlib legend location string (e.g., `"best"`,
            `"upper left"`). Defaults to `"best"`.
    """
    S, L = scores[:, :2], loadings[:, :2]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    fig.subplots_adjust(left=0.09, right=0.90, top=0.90, bottom=0.09)

    # Primary axes: sample scores
    cats = df[colorby_cat].fillna("Missing").astype(str).to_numpy()
    for cat in np.unique(cats):
        ax.scatter(*S[cats == cat].T, label=cat, alpha=0.5)

    sx, sy = np.max(np.abs(S), axis=0) * 1.1
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    ax.set(xlim=(-sx, sx), ylim=(-sy, sy), xlabel="PC1 Score", ylabel="PC2 Score")
    ax.spines[["top", "right"]].set_visible(False)

    # Secondary axes: feature loadings
    c = "crimson"
    ax2 = ax.inset_axes([0, 0, 1, 1], facecolor="none")
    ax2.xaxis.set(ticks_position="top", label_position="top")
    ax2.yaxis.set(ticks_position="right", label_position="right")
    ax2.tick_params(colors=c)
    ax2.spines[["top", "right"]].set_color(c)
    ax2.spines[["bottom", "left"]].set_visible(False)

    # Select top_n features as in erdogant/pca: best per PC, then remaining ("weak")
    best_idx = list(dict.fromkeys(np.argmax(np.abs(loadings), axis=0)))
    best_set = set(best_idx)
    weak_idx = [i for i in range(len(feature_names)) if i not in best_set]
    top_idx = (best_idx + weak_idx)[: max(top_n, 0)]

    if top_idx:
        top_L = L[top_idx]
        zeros = np.zeros(len(top_idx))
        ax2.quiver(zeros, zeros, top_L[:, 0], top_L[:, 1],
                   angles="xy", scale_units="xy", scale=1, color=c, width=0.005)
        for i in top_idx:
            ax2.text(
                *(L[i] * 1.15),
                feature_names[i],
                color=c,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2, foreground="white")],
            )

    ref_L = L[top_idx] if top_idx else L
    k = np.max(np.abs(ref_L) / [sx, sy]) * 1.25
    ax2.set(xlim=(-sx * k, sx * k), ylim=(-sy * k, sy * k),
            xlabel="PC1 Loading", ylabel="PC2 Loading")
    ax2.xaxis.label.set_color(c)
    ax2.yaxis.label.set_color(c)

    ax2.legend(*ax.get_legend_handles_labels(), title=colorby_cat,
               loc=legend_loc, framealpha=0.85)
    plt.show()

def screeplot(
    pve: np.ndarray,
    cum_pve: np.ndarray,
    title: str,
) -> None:
    """Plots a combined PCA scree plot and cumulative PVE curve.

    Displays the individual proportion of variance explained (PVE) per
    principal component as a bar chart and overlays the cumulative PVE as a
    line plot on the same axes, along with a dashed horizontal reference line
    at the 90% variance threshold.

    Args:
        pve: Proportion of variance explained by each individual principal
            component, of shape `(n_components,)` with values in `[0, 1]`.
        cum_pve: Cumulative proportion of variance explained across components,
            of shape `(n_components,)` with non-decreasing values in `[0, 1]`.
    """
    components = np.arange(1, len(pve) + 1)
    fig, ax = plt.subplots(figsize=(6.5, 3))

    ax.bar(components, pve, alpha=0.6, color="steelblue", label="Individual PVE")
    ax.plot(components, cum_pve, marker="o", linestyle="-", color="darkorange", label="Cumulative PVE")
    ax.axhline(0.90, color="gray", linestyle="--", label="90% variance threshold")

    ax.set_title(title)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("PVE")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(components)
    ax.legend(loc="center right")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()

import os
import random
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from globals_vars import FONT_SIZE, format_db_name


N_YTICKS = 5  # keys chosen from the data: 0, ..., just above the largest value
# Exact y-axis keys (MSE). The axis runs from the first to the last key (+ Y_PAD). None = choose from the data.
Y_TICKS = None
# Per-dataset overrides of Y_TICKS (dataset name -> keys, or None = choose from the data).
Y_TICKS_BY_DATASET = {
    # 'spitz': (0, 50, 100, 150),
}
Y_PAD = 0.01  # fraction of the key range added below the first and above the last key, so markers there are not cut

# Line style per metric (the colour is the method). The ball line is dotted with hollow markers, so it stays
# readable where it lies on top of the centroid / diameter lines.
METRIC_STYLES = {
    'centroid': dict(linestyle='-', label='Centroid'),
    'diameter': dict(linestyle='--', label='Diameter'),
    'ball': dict(linestyle=':', label='Ball'),
}


def _format_linear_tick(value, _pos):
    """3 significant figures (1500 -> 1.5K)."""
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value / 1000:.3g}K"
    return f"{value:.3g}"


def plot_convex_mse(convex_data, dataset, distributions, output_dir, method_order, colors, markers, labels,
                    grid_tag="", xticks=(10, 20, 30), ylim=None, yticks="default", xscale="linear",
                    metrics=("centroid", "diameter", "ball"), legend=None):
    """xticks: query percents on the x-axis. xscale="category" puts the query percents at evenly spaced
    positions, so 1/2/5% stay readable next to 10-30%.
    yticks: exact y-axis keys; the axis runs from min(yticks) to max(yticks), padded by Y_PAD.
    None = N_YTICKS keys chosen from the data. "default" = Y_TICKS_BY_DATASET[dataset], else Y_TICKS.
    ylim: explicit (lo, hi), overrides the range from yticks. The 15x15 paper figure: ylim=(-2, 85),
    yticks=(0, 40, 80), metrics=("centroid", "diameter").
    metrics: which lines to draw (centroid = solid, diameter = dashed, ball = smallest-enclosing-ball centre,
    dotted). legend: None = only for spitz / highway / busstop (paper layout)."""
    if isinstance(yticks, str) and yticks == "default":
        yticks = Y_TICKS_BY_DATASET.get(dataset, Y_TICKS)
    db_data = convex_data.get(dataset, {})
    if not db_data:
        return

    n_cols = len(distributions)
    fig, axes = plt.subplots(1, n_cols, figsize=(11 * n_cols + 2, 11), sharey=True)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)

    lines_for_legend = []
    labels_for_legend = []
    y_max = 0.0
    summary_rows = []  # (dist, query, method label, {metric: MSE}) for the text summary

    for ax, dist in zip(axes, distributions):
        data = db_data.get(dist, {})

        for method in method_order:
            method_runs = data.get(method, [])
            if not method_runs:
                continue

            method_runs.sort(key=lambda x: x[0])
            x_vals = [r[0] for r in method_runs]
            if xscale == "category":
                x_vals = [list(xticks).index(q) for q in x_vals]
            ys = {'centroid': [r[1] for r in method_runs], 'diameter': [r[2] for r in method_runs]}
            if all(len(r) > 3 for r in method_runs):
                ys['ball'] = [r[3] for r in method_runs]

            c = colors.get(method, '#000000')
            m = markers.get(method, 'o')
            l = labels.get(method, method)
            for i, r in enumerate(method_runs):
                summary_rows.append((dist, r[0], l, {k: v[i] for k, v in ys.items() if k in metrics}))

            z_cent = 3
            z_diam = 2
            lw = 8.0  # Matplotlib's default line width

            # Pull "even_less" to the front and make it thinner
            if method == "even_less":
                z_cent = 10
                z_diam = 9
                lw = lw - 2

            # Calculate a darker version of the base color 'c'
            # 0.7 means it will be 30% darker. Adjust this decimal to tune the darkness.
            r, g, b = mcolors.to_rgb(c)
            darken_factor = 0.99
            c_darker = (r * darken_factor, g * darken_factor, b * darken_factor)

            line1 = None
            for metric in metrics:
                if metric not in ys:
                    continue
                y_max = max(y_max, max(ys[metric]))
                style = METRIC_STYLES[metric]['linestyle']
                if metric == 'centroid':  # solid line (original color 'c')
                    line, = ax.plot(x_vals, ys[metric], marker=m, linestyle=style, label=l, color=c,
                                    zorder=(z_cent - 1), linewidth=lw, alpha=0.9)
                elif metric == 'diameter':  # dashed line and its marker (darker color 'c_darker')
                    line, = ax.plot(x_vals, ys[metric], marker=m, linestyle=style, color=c_darker,
                                    zorder=(z_diam * 2), linewidth=lw)
                else:  # ball: dotted, hollow markers, drawn on top
                    line, = ax.plot(x_vals, ys[metric], marker=m, linestyle=style, color=c,
                                    markerfacecolor='white', markeredgewidth=lw * 0.6,
                                    zorder=(z_diam * 2 + 1), linewidth=lw)
                if line1 is None:
                    line1 = line

            if line1 is not None and l not in labels_for_legend:
                lines_for_legend.append(line1)
                labels_for_legend.append(l)

        # ax.set_xlabel('Query Percent')  # Removed to use global label
        if ax == axes[0]:
            ax.set_ylabel('MSE', fontsize=FONT_SIZE + 30)

        # Fixed query-percent axis labels
        if xscale == "category":
            ax.set_xlim(-0.3, len(xticks) - 0.7)
            ax.set_xticks(list(range(len(xticks))))
        else:
            ax.set_xlim(min(xticks) - 1, max(xticks) + 1)
            ax.set_xticks(list(xticks))
        if len(xticks) > 3:  # many ticks: no % sign (the axis title says Query Percent), smaller font
            ax.set_xticklabels([f'{q:g}' for q in xticks], fontsize=FONT_SIZE - 16)
        else:
            ax.set_xticklabels([f'{q:g}%' for q in xticks], fontsize=FONT_SIZE - 10)
        ax.tick_params(axis='y', labelsize=FONT_SIZE - 10, pad=40)

        ax.set_title(f'{dist.capitalize()}', fontsize=FONT_SIZE + 40)  # Removed " Dist."
        ax.grid(True, zorder=0)

    # y-axis keys, shared by every panel (sharey)
    if yticks is None and y_max > 0:  # N_YTICKS evenly spaced round keys from 0 to just above the largest value
        step = y_max / (N_YTICKS - 1)
        mag = 10.0 ** np.floor(np.log10(step))
        step = mag * np.ceil(step / mag)  # one significant figure, rounded up
        yticks = tuple(step * np.arange(N_YTICKS))
    if yticks is not None:
        lo, hi = min(yticks), max(yticks)
        pad = Y_PAD * (hi - lo)
        for ax in axes:
            ax.set_yticks(list(yticks))
            ax.yaxis.set_major_formatter(FuncFormatter(_format_linear_tick))
            ax.minorticks_off()
        axes[0].set_ylim(lo - pad, hi + pad)
    if ylim is not None:
        axes[0].set_ylim(*ylim)

    # Replicate the Massive Super Title across the entire width
    fig.text(0.01, 0.5, format_db_name(dataset), va='center', ha='center',
                 rotation='vertical', fontsize=FONT_SIZE + 20, fontweight='bold')
    show_legend = legend if legend is not None else dataset in ("spitz", "highway", "busstop")
    if show_legend:
        # Line-style key (black), above the method key
        style_handles = [Line2D([], [], color='black', linewidth=8.0, linestyle=METRIC_STYLES[k]['linestyle'],
                                label=METRIC_STYLES[k]['label']) for k in metrics]
        fig.legend(handles=style_handles, loc='lower center', bbox_to_anchor=(0.5, 0.92),
                   ncol=len(style_handles), frameon=False, fontsize=FONT_SIZE + 20,
                   handlelength=1.0, columnspacing=1.0, handletextpad=0.3)
        fig.legend(lines_for_legend, labels_for_legend,
                   loc='lower center', bbox_to_anchor=(0.5, 0.78),
                   ncol=len(method_order), frameon=False, fontsize=FONT_SIZE + 20,
                   handlelength=1.0,
                   markerscale=1.0,
                   columnspacing=0.5,
                   handletextpad=0.2)

    # (Left, Bottom, Top, Wspace) spacing tweaked to fit the massive labels
    # this squeezes the individual plots
    plt.subplots_adjust(left=0.16, bottom=0.3, top=0.75, wspace=0.2, right=1.0)

    # Add the single, centered global x-label
    fig.text(0.55, 0.12, 'Query Percent', va='center', ha='center', fontsize=FONT_SIZE + 30)

    filename = f'{dataset}_convex_mse_combined{grid_tag}.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight')
    y_lo, y_hi = axes[0].get_ylim()
    shown_ticks = [t for t in axes[0].get_yticks() if y_lo <= t <= y_hi]
    plt.close(fig)

    print(_format_summary(dataset, grid_tag, filename, summary_rows, metrics, (y_lo, y_hi), shown_ticks,
                          show_legend))


def _format_summary(dataset, grid_tag, filename, rows, metrics, y_range, ticks, show_legend):
    """Plain-text description of one figure, for a reader who cannot see it: layout, then a row per
    (distribution, query %, method) with the y-value of every line at that x position."""
    def g(x):  # whole numbers from 100 up, else 3 significant figures
        return f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}"

    names = {'centroid': 'Centroid', 'diameter': 'Diameter', 'ball': 'Ball'}
    styles = {'centroid': 'solid', 'diameter': 'dashed', 'ball': 'dotted, hollow markers'}
    y_lo, y_hi = y_range
    dists = list(dict.fromkeys(r[0] for r in rows))
    lines = [f"\nConvex-hull MSE line plot: {format_db_name(dataset)}{grid_tag} ({filename})",
             f"  Panels left to right: {', '.join(d.capitalize() for d in dists)} (shared y-axis 'MSE', linear). "
             f"x = query percent, evenly spaced.",
             f"  y-axis {g(y_lo)} to {g(y_hi)}, ticks {', '.join(g(t) for t in ticks)}.",
             "  One colour/marker per method; line style per metric: "
             + ", ".join(f"{names[k]} = {styles[k]}" for k in metrics)
             + ". Per record, the convex hull of its positions over all output databases gives one point per "
               "metric (Centroid = hull centroid, Diameter = midpoint of the hull diameter, Ball = centre of the "
               "smallest enclosing ball); value = squared distance of that point to the truth / dims, averaged "
               "over records. Lower = better.",
             f"  Keys shown above the panels: {'yes' if show_legend else 'no'}."]
    header = ["Dist", "Query", "Method"] + [names[k] for k in metrics] + ["Off axis"]
    table = [header]
    for dist, query, method, vals in rows:
        off = [names[k] for k in metrics if k in vals and not (y_lo <= vals[k] <= y_hi)]
        table.append([dist, f"{query:g}%", method] + [g(vals[k]) if k in vals else "-" for k in metrics]
                     + [",".join(off) or "-"])
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    lines += [("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths))).rstrip() for r in table]
    return "\n".join(lines)
import os
import random
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from globals_vars import (
    FONT_SIZE_BIG_LABEL,
    FONT_SIZE_SUBTITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_LEGEND,
    FONT_SIZE_TICK,
    FIG_WIDTH,
    ROW_PANEL_HEIGHT,
    LINE_WIDTH,
    LEGEND_MARKERSCALE,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLETEXTPAD,
    LEGEND_HANDLELENGTH,
    SAVE_PAD_INCHES,
    LEGEND_DATASET,
    XLABEL_DATASET,
    SUBTITLE_DATASET,
    should_show,
    compute_row_margins,
    panel_wspace,
    format_db_name,
)


N_YTICKS = 5  # keys chosen from the data: 0, ..., just above the largest value
# Exact y-axis keys (MSE). The axis runs from the first to the last key (+ Y_PAD). None = choose from the data.
Y_TICKS = None
# Per-dataset overrides of Y_TICKS (dataset name -> keys, or None = choose from the data).
Y_TICKS_BY_DATASET = {
    # 'spitz': (0, 50, 100, 150),
}
Y_PAD = 0.01  # fraction of the key range added below the first and above the last key, so markers there are not cut
# Log y-axis keys (MSE). If set (for every dataset here, or for one in Y_TICKS_LOG_BY_DATASET), the axis is log
# and Y_TICKS / Y_TICKS_BY_DATASET are ignored. A sub-1 lowest key (such as 0.3) or an explicit 0 key is labelled
# "0", just above the x-axis (LOG_ZERO_PAD), and every value below it (including perfect reconstructions with
# MSE 0) is DRAWN on that "0" line; the printed summary keeps the real values. None = linear axis.
Y_TICKS_LOG = (0.3, 3, 30, 300, 3000)  # evenly spaced: 0.3 is labelled "0", then 3, 30, 300, 3K
# Per-dataset log keys (dataset name -> keys, or None = linear for that dataset). Wins over Y_TICKS_BY_DATASET.
Y_TICKS_LOG_BY_DATASET = {
    'nh': (0.3, 3, 30, 300),  # 16x16x14 grid (~10.6x smaller MSE than 50x50); Ball stays < 200
}
LOG_Y_PAD = 0.02  # log axis: room above the top key (and below the lowest key when not labelled "0"), as a fraction of the key range
# Log axis: gap below the "0" key, as a fraction of the key range, so the "0" line and the markers on it sit just
# above the x-axis (the axis "goes slightly negative"). 0 = "0" exactly on the x-axis, markers there cut in half.
LOG_ZERO_PAD = 0.03
# Width (inches) set aside for the y tick labels (compute_row_margins' default is 0.24). Wider keys such as
# "1.5K" push the 'MSE' label left into the rotated dataset name; a larger value widens the left margin,
# which leaves a gap between the dataset name and the y label.
YTICK_WIDTH_IN = 0.32

# Line style per metric (the colour is the method). The ball line is dotted with hollow markers, so it stays
# readable where it lies on top of the centroid line. (The hull-diameter midpoint is no longer plotted; the
# loader still returns it as r[2] of each run tuple.)
METRIC_STYLES = {
    'centroid': dict(linestyle='-', label='Centroid'),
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
                    metrics=("centroid", "ball"), legend=None, show_subtitles=None, show_xlabel=None,
                    score="mse", yticks_log="default"):
    """xticks: query percents on the x-axis. xscale="category" puts the query percents at evenly spaced
    positions, so 1/2/5% stay readable next to 10-30%.
    yticks: exact y-axis keys; the axis runs from min(yticks) to max(yticks), padded by Y_PAD.
    None = N_YTICKS keys chosen from the data. "default" = Y_TICKS_BY_DATASET[dataset], else Y_TICKS.
    yticks_log: log y-axis keys; if not None the axis is log and yticks is ignored. A sub-1 lowest key (such as
    0.3) or an explicit 0 key is labelled "0", a small gap (LOG_ZERO_PAD) above the x-axis, and values below the
    lowest key (including MSE 0) are drawn on that "0" line; the printed summary keeps the real values. "default" =
    Y_TICKS_LOG_BY_DATASET[dataset] if the dataset is there, else Y_TICKS_LOG. None = linear.
    ylim: explicit (lo, hi), overrides the range from yticks. The 15x15 paper figure: ylim=(-2, 85),
    yticks=(0, 40, 80).
    metrics: which lines to draw (centroid = solid, ball = smallest-enclosing-ball centre, dotted).
    legend / show_subtitles / show_xlabel: None = use globals_vars.py dataset filters.
    score: what convex_data holds (load_convex_mse_data(score=...)): "mse" or "pairwise"; sets the summary text (the y-axis title is 'MSE', or 'MSE (log)' on a log axis, either way)."""
    if isinstance(yticks, str) and yticks == "default":
        yticks = Y_TICKS_BY_DATASET.get(dataset, Y_TICKS)
    if isinstance(yticks_log, str) and yticks_log == "default":
        yticks_log = Y_TICKS_LOG_BY_DATASET.get(dataset, Y_TICKS_LOG)
    log = yticks_log is not None
    log_zero = None  # log y-value labelled "0" on the x-axis (from an explicit 0 or a sub-1 lowest tick like 0.3)
    log_floor = None  # lowest key on the log axis; values below it are drawn here
    if log:
        positive = sorted(t for t in yticks_log if t > 0)
        if any(t == 0 for t in yticks_log):
            log_zero = positive[0] / (positive[1] / positive[0] if len(positive) >= 2 else 10.0)
            yticks = [log_zero] + positive
        else:
            yticks = positive
            if positive and positive[0] < 1:
                log_zero = positive[0]
        log_floor = yticks[0]
    db_data = convex_data.get(dataset, {})
    if not db_data:
        return

    n_cols = len(distributions)
    show_legend = should_show(LEGEND_DATASET, dataset, legend)
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles)
    has_xlabel = should_show(XLABEL_DATASET, dataset, show_xlabel)

    m = compute_row_margins(has_xlabel=has_xlabel, has_subtitles=show_sub, n_top_legends=2 if show_legend else 0,
                            ytick_width_in=YTICK_WIDTH_IN)
    panel_h = ROW_PANEL_HEIGHT
    fig_w = FIG_WIDTH
    fig_h = m['bottom'] + panel_h + m['top']

    fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h), sharey=True)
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
            ys = {'centroid': [r[1] for r in method_runs]}  # r[2] = diameter midpoint, not plotted
            if all(len(r) > 3 for r in method_runs):
                ys['ball'] = [r[3] for r in method_runs]

            c = colors.get(method, '#000000')
            mk = markers.get(method, 'o')
            l = labels.get(method, method)
            for i, r in enumerate(method_runs):
                summary_rows.append((dist, r[0], l, {k: v[i] for k, v in ys.items() if k in metrics}))

            z_cent = 3
            z_ball = 4
            lw = LINE_WIDTH

            # Pull "even_less" to the front and make it thinner
            if method == "even_less":
                z_cent = 10
                z_ball = 11
                lw = lw * 0.75

            line1 = None
            for metric in metrics:
                if metric not in ys:
                    continue
                y_max = max(y_max, max(ys[metric]))
                style = METRIC_STYLES[metric]['linestyle']
                y_draw = np.maximum(ys[metric], log_floor) if log else ys[metric]  # below lowest log key: drawn at it
                # Clipped to the panel: with LOG_ZERO_PAD = 0, a marker on the x-axis shows only its top half.
                if metric == 'centroid':  # solid line
                    line, = ax.plot(x_vals, y_draw, marker=mk, linestyle=style, label=l, color=c,
                                    zorder=z_cent, linewidth=lw, alpha=0.9, clip_on=True)
                else:  # ball: dotted, hollow markers, drawn on top
                    line, = ax.plot(x_vals, y_draw, marker=mk, linestyle=style, color=c,
                                    markerfacecolor='white', markeredgewidth=lw * 0.6,
                                    zorder=z_ball, linewidth=lw, clip_on=True)
                if line1 is None:
                    line1 = line

            if line1 is not None and l not in labels_for_legend:
                lines_for_legend.append(line1)
                labels_for_legend.append(l)

        if ax == axes[0]:
            ax.set_ylabel('MSE (log)' if log else 'MSE', fontsize=FONT_SIZE_LABEL)

        # Fixed query-percent axis labels
        if xscale == "category":
            ax.set_xlim(-0.3, len(xticks) - 0.7)
            ax.set_xticks(list(range(len(xticks))))
        else:
            ax.set_xlim(min(xticks) - 1, max(xticks) + 1)
            ax.set_xticks(list(xticks))
        if len(xticks) > 3:  # many ticks: no % sign (the axis title says Query Percent)
            ax.set_xticklabels([f'{q:g}' for q in xticks], fontsize=FONT_SIZE_TICK)
        else:
            ax.set_xticklabels([f'{q:g}%' for q in xticks], fontsize=FONT_SIZE_TICK)
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK, pad=2)

        if show_sub:
            ax.set_title(f'{dist.capitalize()}', fontsize=FONT_SIZE_SUBTITLE)
        ax.grid(True, zorder=0)
        ax.spines['bottom'].set_zorder(20)  # x-axis line over the cut-off markers sitting on it

    # y-axis keys, shared by every panel (sharey)
    if log:
        for ax in axes:
            ax.set_yscale('log')
            ax.set_yticks(list(yticks))
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda v, _pos: "0" if log_zero and np.isclose(v, log_zero) else _format_linear_tick(v, _pos)))
            ax.minorticks_off()
        lo, hi = min(yticks), max(yticks)
        pad = (hi / lo) ** LOG_Y_PAD
        pad_lo = (hi / lo) ** LOG_ZERO_PAD if log_zero is not None else pad  # small gap under the "0" key
        axes[0].set_ylim(lo / pad_lo, hi * pad)
    elif yticks is None and y_max > 0:  # N_YTICKS evenly spaced round keys from 0 to just above the largest value
        step = y_max / (N_YTICKS - 1)
        mag = 10.0 ** np.floor(np.log10(step))
        step = mag * np.ceil(step / mag)  # one significant figure, rounded up
        yticks = tuple(step * np.arange(N_YTICKS))
    if yticks is not None and not log:
        lo, hi = min(yticks), max(yticks)
        pad = Y_PAD * (hi - lo)
        for ax in axes:
            ax.set_yticks(list(yticks))
            ax.yaxis.set_major_formatter(FuncFormatter(_format_linear_tick))
            ax.minorticks_off()
        axes[0].set_ylim(lo - pad, hi + pad)
    if ylim is not None:
        axes[0].set_ylim(*ylim)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w
    axes_mid_y = (m['bottom'] + panel_h / 2) / fig_h
    panel_top = m['bottom'] + panel_h

    # Rotated dataset label on the left
    fig.text(m['name_x'] / fig_w, axes_mid_y, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

    if show_legend:
        # Method key on top, line-style key directly below it (above the subplot titles)
        fig.legend(lines_for_legend, labels_for_legend,
                   loc='lower center',
                   bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_ys'][1]) / fig_h),
                   ncol=len(method_order), frameon=False, fontsize=FONT_SIZE_LEGEND,
                   handlelength=LEGEND_HANDLELENGTH, markerscale=LEGEND_MARKERSCALE,
                   columnspacing=LEGEND_COLUMNSPACING, handletextpad=LEGEND_HANDLETEXTPAD,
                   borderaxespad=0.0)
        style_handles = [Line2D([], [], color='black', linewidth=LINE_WIDTH, linestyle=METRIC_STYLES[k]['linestyle'],
                                label=METRIC_STYLES[k]['label']) for k in metrics]
        fig.legend(handles=style_handles, loc='lower center',
                   bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_ys'][0]) / fig_h),
                   ncol=len(style_handles), frameon=False, fontsize=FONT_SIZE_LEGEND,
                   handlelength=LEGEND_HANDLELENGTH, columnspacing=LEGEND_COLUMNSPACING,
                   handletextpad=LEGEND_HANDLETEXTPAD, borderaxespad=0.0)

    wspace = panel_wspace(n_cols, m['left'], m['right'], gap_in=0.18, fig_w=fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h, wspace=wspace)

    # Single centered global x-label
    if has_xlabel:
        fig.text(axes_mid_x, m['xlabel_y'] / fig_h, 'Query Percent', va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL)

    filename = f'{dataset}_convex_mse_combined{grid_tag}.pdf'.replace('_pad10', '')
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    y_lo, y_hi = axes[0].get_ylim()
    shown_ticks = [t for t in axes[0].get_yticks() if y_lo <= t <= y_hi or np.isclose(t, y_lo) or np.isclose(t, y_hi)]
    plt.close(fig)

    print(_format_summary(dataset, grid_tag, filename, summary_rows, metrics, (y_lo, y_hi), shown_ticks,
                          show_legend, score, log_zero=log_zero if log else None,
                          log_floor=log_floor if log else None, log=log))


def _format_summary(dataset, grid_tag, filename, rows, metrics, y_range, ticks, show_legend, score="mse",
                    log_zero=None, log_floor=None, log=False):
    """Plain-text description of one figure, for a reader who cannot see it: layout, then a row per
    (distribution, query %, method) with the y-value of every line at that x position."""
    def g(x):  # whole numbers from 100 up, else 3 significant figures
        return f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}"

    names = {'centroid': 'Centroid', 'ball': 'Ball'}
    styles = {'centroid': 'solid', 'ball': 'dotted, hollow markers'}
    y_lo, y_hi = y_range
    floor_label = "0" if log_zero is not None else (g(log_floor) if log_floor is not None else None)
    if log_zero is not None:
        floor_note = f" (the '0' key is at {g(log_zero)}, just above the x-axis; values below it are drawn on it)"
    elif log_floor is not None:
        floor_note = f" (values below {g(log_floor)} are drawn at {g(log_floor)})"
    else:
        floor_note = ""
    dists = list(dict.fromkeys(r[0] for r in rows))
    ylab = 'Pairwise MSE' if score == "pairwise" else 'MSE'
    value = ("pairwise MSE of the database those points form: mean over record pairs of (estimated distance "
             "- true distance)^2" if score == "pairwise" else
             "squared distance of that point to the truth / dims, averaged over records")
    lines = [f"\nConvex-hull {ylab} line plot: {format_db_name(dataset)}{grid_tag} ({filename})",
             f"  Panels left to right: {', '.join(d.capitalize() for d in dists)} (shared y-axis '{ylab}', "
             f"{'log' if log else 'linear'}). x = query percent, evenly spaced.",
             f"  y-axis {g(y_lo)} to {g(y_hi)}, ticks "
             + ", ".join("0" if log_zero and np.isclose(t, log_zero) else g(t) for t in ticks)
             + floor_note + ".",
             "  One colour/marker per method; line style per metric: "
             + ", ".join(f"{names[k]} = {styles[k]}" for k in metrics)
             + ". Per record, the convex hull of its positions over all output databases gives one point per "
               "metric (Centroid = mean position over all databases, Ball = centre of the smallest enclosing ball); "
               f"value = {value}. Lower = better.",
             f"  Keys shown above the panels: {'yes' if show_legend else 'no'}."]
    header = ["Dist", "Query", "Method"] + [names[k] for k in metrics] + [
        "Off axis" + (f" / at {floor_label}" if log_floor is not None else "")]
    table = [header]
    for dist, query, method, vals in rows:
        off = []
        for k in metrics:
            if k not in vals:
                continue
            v = vals[k]
            if log_floor is not None and v < log_floor:
                off.append(f"{names[k]} at {floor_label}")
            elif not (y_lo <= v <= y_hi or np.isclose(v, y_lo) or np.isclose(v, y_hi)):
                off.append(names[k])
        table.append([dist, f"{query:g}%", method] + [g(vals[k]) if k in vals else "-" for k in metrics]
                     + [",".join(off) or "-"])
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    lines += [("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths))).rstrip() for r in table]
    return "\n".join(lines)
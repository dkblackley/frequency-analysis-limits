import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import to_rgba
from globals_vars import (
    FONT_SIZE_BIG_LABEL,
    FONT_SIZE_SUBTITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_LEGEND,
    FONT_SIZE_TICK,
    FIG_WIDTH,
    ROW_PANEL_HEIGHT,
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
    format_y_axis,
)


N_YTICKS = 4  # linear axis with y_ticks=None: 0, ..., largest whisker
# Default linear y-axis keys (MSE). The axis runs exactly from the first to the last key.
Y_TICKS = (0, 1000, 2000, 3000, 4000)
# Room added below the lowest and above the highest key, as a fraction of the axis span (in decades on a
# log axis), so a whisker that ends exactly on a key is not hidden by the axis frame.
Y_PAD = 0.05
# Default log y-axis keys: 1, 10, 100, 1K, 10K evenly spaced. Every MSE below the lowest key (1), incl. 0, is drawn
# at it. Used when the caller passes no y_ticks_log and the dataset is in neither dict below. None = linear (the
# caller's y_ticks).
Y_TICKS_LOG = (1, 10, 100, 1000, 10000)
# Per-dataset y-axis keys, overriding what the caller passes (dataset name -> keys). A dataset in
# Y_TICKS_LOG_BY_DATASET gets a log axis with those keys (see y_ticks_log); else one in
# Y_TICKS_BY_DATASET gets a linear axis with those keys (None = keys chosen from the data); else the caller's
# y_ticks / y_ticks_log are used.
Y_TICKS_BY_DATASET = {
    # 'spitz': (0, 500, 1000, 1500),
}
Y_TICKS_LOG_BY_DATASET = {
    'nh': (1, 10, 100, 1000),  # 16x16x14 grid (~10.6x smaller MSE than 50x50); whiskers reach ~1.06K, axis ends at ~1.41K
}
# Width (inches) set aside for the y tick labels (compute_row_margins' default is 0.24). Wider keys such as
# "2.5K" push the y label left into the rotated dataset name; a larger value widens the left margin, which
# leaves a gap between the dataset name and the y label.
YTICK_WIDTH_IN = 0.32



def _format_linear_tick(value, _pos):
    """3 significant figures, so the evenly spaced ticks (and the whisker top) read accurately."""
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value / 1000:.3g}K"
    return f"{value:.3g}"


def plot_mse_boxplots(json_path, dataset, distributions, output_dir, method_order, colors, labels,
                      queries=(10.0, 20.0, 30.0), legend=None, show_subtitles=None, show_xlabel=None,
                      tag="", y_ticks=Y_TICKS, y_ticks_log="default", ylabel="MSE"):
    """queries: query percents, one evenly spaced group each.
    ylabel: y-axis title (" (log)" appended on a log axis), e.g. "Pairwise MSE" for build_box_data(score="pairwise").
    legend / show_subtitles / show_xlabel: None = use globals_vars.py dataset filters.
    y_ticks: exact keys of the linear MSE axis; the axis stops exactly at min and max (anything outside is
    clipped). None = N_YTICKS keys chosen from the data.
    y_ticks_log: "default" = Y_TICKS_LOG (top of this file; None there = linear). If given, the MSE axis is log-scale with exactly these keys (y_ticks is then ignored);
    every MSE below the lowest key (including exact 0s, which a log axis cannot show) is DRAWN at that key
    (1 by default). The printed summary keeps the real values. A key of 0 is still allowed: it is drawn one step
    below the smallest positive key (the same ratio as between the two smallest positive keys) and labelled "0".
    Y_TICKS_LOG_BY_DATASET / Y_TICKS_BY_DATASET (top of this file) override y_ticks_log / y_ticks per dataset."""
    if dataset in Y_TICKS_LOG_BY_DATASET:
        y_ticks_log = Y_TICKS_LOG_BY_DATASET[dataset]
    elif dataset in Y_TICKS_BY_DATASET:
        y_ticks, y_ticks_log = Y_TICKS_BY_DATASET[dataset], None
    elif isinstance(y_ticks_log, str) and y_ticks_log == "default":
        y_ticks_log = Y_TICKS_LOG
    log = y_ticks_log is not None
    log_zero = None  # where the "0" key sits on a log axis
    if log:
        positive = sorted(t for t in y_ticks_log if t > 0)
        if any(t == 0 for t in y_ticks_log):
            step = positive[1] / positive[0] if len(positive) >= 2 else 10.0
            log_zero = positive[0] / step
            yticks = [log_zero] + positive
        else:
            yticks = positive
    else:
        yticks = y_ticks
    npz_path = os.path.splitext(json_path)[0] + ".npz"
    use_npz = os.path.exists(npz_path) and (
        not os.path.exists(json_path) or os.path.getmtime(npz_path) >= os.path.getmtime(json_path) - 1.0
    )
    if not use_npz and not os.path.exists(json_path):
        print(f"[SKIP] Boxplot JSON not found: {json_path}")
        return

    if use_npz:
        db_data = {}
        with np.load(npz_path, allow_pickle=False) as z:
            index = json.loads(str(z["_index"].item()))
            for i, (dist, meth, q) in enumerate(index):
                db_data.setdefault(dist, {}).setdefault(meth, []).append(
                    [float(q), np.asarray(z[f"vals:{i}"], dtype=np.float64)]
                )
    else:
        with open(json_path, 'r') as f:
            db_data = json.load(f)

    n_cols = len(distributions)
    show_legend = should_show(LEGEND_DATASET, dataset, legend)
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles)
    has_xlabel = should_show(XLABEL_DATASET, dataset, show_xlabel)

    m = compute_row_margins(has_xlabel=has_xlabel, has_subtitles=show_sub, has_top_legend=show_legend,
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

    y_top = 0.0
    summary_rows = []  # (dist, query, method label, stats) for the text summary
    for ax, dist in zip(axes, distributions):
        data = db_data.get(dist, {})

        positions = []
        bp_data = []
        box_colors = []
        present = [meth for meth in method_order if data.get(meth)]
        for q_idx, query in enumerate(queries):
            for m_idx, method in enumerate(present):
                method_runs = data.get(method, [])

                # Retrieve the raw MSEs array mapped to this specific query
                target_mses = next((mses for q, mses in method_runs if q == query), [])

                if len(target_mses):
                    target_mses = np.asarray(target_mses, dtype=np.float64)
                    summary_rows.append((dist, query, labels.get(method, method), _box_stats(target_mses)))
                    if log:  # drawn at the lowest key: anything below it, incl. MSE 0 (summary keeps real values)
                        target_mses = np.maximum(target_mses, yticks[0])
                    bp_data.append(target_mses)
                    # Shift the boxes slightly so they cluster around the main query tick mark
                    offset = (m_idx - (len(present) - 1) / 2) * 0.27
                    positions.append(q_idx + offset)
                    box_colors.append(colors.get(method, '#000000'))

        if bp_data:
            if log:
                ax.set_yscale('log')
            ax.yaxis.set_major_formatter(FuncFormatter(format_y_axis))

            bps = ax.boxplot(bp_data, positions=positions, widths=0.22, patch_artist=True,
                             showfliers=False,  # Hides extreme outliers for a cleaner look
                             boxprops=dict(linewidth=0.6),
                             medianprops=dict(linewidth=0.8),
                             whiskerprops=dict(linewidth=0.6),
                             capprops=dict(linewidth=0.6))

            # Loop through boxes, medians, and colors simultaneously
            for patch, median, color in zip(bps['boxes'], bps['medians'], box_colors):
                transparent_color = to_rgba(color, alpha=0.55)
                patch.set_facecolor(transparent_color)
                patch.set_edgecolor(color)
                median.set_color(color)

            if not log and yticks is None:  # top of the highest whisker (the largest 'tail'), shared y-axis
                caps = [y for cap in bps['caps'] for y in cap.get_ydata()]
                if caps:
                    y_top = max(y_top, max(caps))

        ax.set_xticks(range(len(queries)))
        ax.set_xlim(-0.6, len(queries) - 0.4)
        ax.set_xticklabels([f'{q:g}%' for q in queries], fontsize=FONT_SIZE_TICK)
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)

        if show_sub:
            ax.set_title(f'{dist.capitalize()}', fontsize=FONT_SIZE_SUBTITLE)
        ax.grid(True, zorder=0, axis='y', which='major', linestyle='--', alpha=1.0)

        if ax == axes[0]:
            ax.set_ylabel(ylabel if (not log or '(log)' in ylabel) else f'{ylabel} (log)', fontsize=FONT_SIZE_LABEL)

    if yticks is not None:  # fixed keys, axis exactly from the lowest to the highest key (shared y-axis)
        for ax in axes:
            ax.set_yticks(list(yticks))
            ax.yaxis.set_major_formatter(FuncFormatter(
                (lambda v, pos: "0" if log_zero and np.isclose(v, log_zero) else format_y_axis(v, pos))
                if log else _format_linear_tick))
            ax.minorticks_off()
        lo, hi = min(yticks), max(yticks)
        if log:
            pad = (hi / lo) ** Y_PAD
            axes[0].set_ylim(lo / pad, hi * pad)
        else:
            pad = (hi - lo) * Y_PAD
            axes[0].set_ylim(lo - pad, hi + pad)
    elif not log and y_top > 0:
        step = 10.0 * np.ceil(y_top / (N_YTICKS - 1) / 10.0)
        ticks = step * np.arange(N_YTICKS)
        for ax in axes:
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(_format_linear_tick))
        axes[0].set_ylim(0.0, ticks[-1] * 1.06)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w
    axes_mid_y = (m['bottom'] + panel_h / 2) / fig_h
    panel_top = m['bottom'] + panel_h

    # Rotated dataset label on the left
    fig.text(m['name_x'] / fig_w, axes_mid_y, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

    if show_legend:
        legend_elements = [Patch(facecolor=colors[meth], label=labels.get(meth, meth), alpha=0.7)
                           for meth in method_order if db_data.get(distributions[0], {}).get(meth)]
        fig.legend(handles=legend_elements, loc='lower center',
                   bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_y']) / fig_h),
                   ncol=len(method_order), frameon=False, fontsize=FONT_SIZE_LEGEND,
                   handlelength=LEGEND_HANDLELENGTH, handleheight=0.8,
                   columnspacing=LEGEND_COLUMNSPACING, handletextpad=LEGEND_HANDLETEXTPAD,
                   borderaxespad=0.0)

    wspace = panel_wspace(n_cols, m['left'], m['right'], gap_in=0.14, fig_w=fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h, wspace=wspace)
    if has_xlabel:
        fig.text(axes_mid_x, m['xlabel_y'] / fig_h, 'Query Percent', va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL)

    filename = f'{dataset}{tag}_mse_distribution_boxplot.pdf'.replace('_pad10', '')
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    plt.close(fig)

    axis_top = max(yticks) if yticks is not None else None
    axis_low = 0 if log_zero or yticks is None else min(yticks)  # the lowest key as labelled
    print(_format_summary(dataset, tag, summary_rows, axis_top, ylabel, axis_low))


def _box_stats(values):
    """The numbers one box shows (matplotlib's defaults: whiskers at the furthest point within 1.5 IQR)."""
    v = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo = v[v >= q1 - 1.5 * iqr].min()
    hi = v[v <= q3 + 1.5 * iqr].max()
    return dict(q1=q1, median=med, q3=q3, whisker_lo=lo, whisker_hi=hi, values=v)


def _format_summary(dataset, tag, rows, axis_top, ylabel="MSE", axis_low=0):
    """One plain-text table per plot: a row per (distribution, query %, method) box."""
    def g(x):  # plain numbers: whole numbers from 100 up, else 3 significant figures
        return f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}"

    header = ["Dist", "Query", "Method", "Median", "Box Q1-Q3", "Whiskers"] + (["Cut off"] if axis_top else [])
    table = [header]
    for dist, query, method, s in rows:
        row = [dist, f"{query:g}%", method, g(s['median']), f"{g(s['q1'])}-{g(s['q3'])}",
               f"{g(s['whisker_lo'])}-{g(s['whisker_hi'])}"]
        if axis_top:  # values above the top of the y-axis (not visible in the figure)
            row.append(str(int((s['values'] > axis_top).sum())))
        table.append(row)
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    lines = [f"\n{ylabel} box plot: {format_db_name(dataset)}{tag}"
             + (f" (y-axis {g(axis_low)}-{g(axis_top)})" if axis_top else "")]
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in table]
    return "\n".join(lines)
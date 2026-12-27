import os
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

from globals_vars import (
    FONT_SIZE_BIG_LABEL,
    FONT_SIZE_SUBTITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_LEGEND,
    FONT_SIZE_TICK,
    FIG_WIDTH,
    ROW_PANEL_HEIGHT,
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


DEFAULT_Y_TICKS = (0, 1, 10, 100, 1000)
Y_PAD_FRAC = 0.02  # padding above the top tick / below the bottom tick, as a fraction of the axis height


def format_tick_label(value):
    """0 -> '0', 1000 -> '1k', 1e6 -> '1M', otherwise '%g'."""
    for scale, suffix in ((1e6, 'M'), (1e3, 'k')):
        if abs(value) >= scale:
            return f"{value / scale:g}{suffix}"
    return f"{value:g}"


def plot_grid_by_mse(grid_data, dataset, distributions, output_dir, method_order, colors, markers, labels,
                     legend=None, show_subtitles=None, show_xlabel=None, y_ticks=DEFAULT_Y_TICKS):
    """y_ticks: exact y-axis tick values. The axis is symlog (linear on [0, 1], log above),
    so 0 and 1 are both shown as distinct ticks."""
    db_data = grid_data.get(dataset, {})
    if not db_data:
        return

    n_cols = len(distributions)
    show_legend = should_show(LEGEND_DATASET, dataset, legend)
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles)
    has_xlabel = should_show(XLABEL_DATASET, dataset, show_xlabel)

    m = compute_row_margins(has_xlabel=has_xlabel, has_subtitles=show_sub, has_top_legend=show_legend)
    panel_h = ROW_PANEL_HEIGHT
    fig_w = FIG_WIDTH
    fig_h = m['bottom'] + panel_h + m['top']

    fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h), sharey=True)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)  # Give us full layout control

    lines_for_legend = []
    labels_for_legend = []

    for ax, dist in zip(axes, distributions):
        data = db_data.get(dist, {})

        for idx, method in enumerate(method_order):
            method_runs = data.get(method, [])
            if not method_runs:
                continue

            method_runs.sort(key=lambda x: x[0])
            x_vals = [r[0] for r in method_runs]
            y_vals = [max(0.0, r[1]) for r in method_runs]

            c = colors.get(method, '#000000')
            mk = markers.get(method, 'o')
            l = labels.get(method, method)

            # Earlier in the legend = drawn on top (first method gets the highest zorder)
            z = 3 + (len(method_order) - idx)
            line, = ax.plot(x_vals, y_vals, marker=mk, linestyle='-', label=l, color=c, zorder=z)

            # Store handle for the global legend, avoiding duplicates
            if l not in labels_for_legend:
                lines_for_legend.append(line)
                labels_for_legend.append(l)

        ax.set_yscale('symlog', linthresh=1.0, linscale=1.0)
        ax.yaxis.set_major_locator(FixedLocator(list(y_ticks)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: format_tick_label(v)))
        # Axis spans exactly bottom tick .. top tick, plus a tiny pad (computed in symlog display space)
        tr = ax.yaxis.get_transform()
        lo, hi = tr.transform([min(y_ticks), max(y_ticks)])
        pad = (hi - lo) * Y_PAD_FRAC
        ax.set_ylim(*tr.inverted().transform([lo - pad, hi + pad]))

        ax.set_xticks([20, 30, 40, 50])
        ax.set_xticklabels(['20', '30', '40', '50'], fontsize=FONT_SIZE_TICK)
        ax.set_xlim(19, 51)

        if ax == axes[0]:
            ax.set_ylabel('MSE (log)', fontsize=FONT_SIZE_LABEL)

        if show_sub:
            ax.set_title(f'{dist.capitalize()}', fontsize=FONT_SIZE_SUBTITLE)
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK, pad=2)
        ax.grid(True, zorder=0)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w
    axes_mid_y = (m['bottom'] + panel_h / 2) / fig_h
    panel_top = m['bottom'] + panel_h

    fig.text(m['name_x'] / fig_w, axes_mid_y, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

    if show_legend:
        fig.legend(lines_for_legend, labels_for_legend,
                   loc='lower center',
                   bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_y']) / fig_h),
                   ncol=len(method_order), frameon=False, fontsize=FONT_SIZE_LEGEND,
                   handlelength=LEGEND_HANDLELENGTH, markerscale=LEGEND_MARKERSCALE,
                   columnspacing=LEGEND_COLUMNSPACING, handletextpad=LEGEND_HANDLETEXTPAD,
                   borderaxespad=0.0)

    wspace = panel_wspace(n_cols, m['left'], m['right'], gap_in=0.18, fig_w=fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h, wspace=wspace)
    if has_xlabel:
        fig.text(axes_mid_x, m['xlabel_y'] / fig_h, 'Grid Size', va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL)

    filename = f'mse_grid_{dataset}.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    plt.close(fig)
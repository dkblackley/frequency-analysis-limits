import os
import matplotlib.pyplot as plt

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


def plot_running_time_lines(time_data, dataset, distributions, output_dir, method_order, colors, markers, labels,
                            legend=None, show_subtitles=None, show_xlabel=None):
    """
    Expects time_data formatted as: time_data[dataset][distribution][method] = [(10, time10), (20, time20), (30, time30)]
    """
    db_data = time_data.get(dataset, {})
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

    fig.set_layout_engine(None)

    lines_for_legend = []
    labels_for_legend = []

    for ax, dist in zip(axes, distributions):
        data = db_data.get(dist, {})

        for method in method_order:
            method_runs = data.get(method, [])
            if not method_runs:
                continue

            # Sort by query percent (x-axis)
            method_runs.sort(key=lambda x: x[0])
            x_vals = [r[0] for r in method_runs]

            # Ensure no zeroes exist to prevent log-scale math errors
            y_vals = [max(0.0001, r[1]) for r in method_runs]

            c = colors.get(method, '#000000')
            mk = markers.get(method, 'o')
            l = labels.get(method, method)

            line, = ax.plot(x_vals, y_vals, marker=mk, linestyle='-', label=l, alpha=0.9, color=c, zorder=3)

            if l not in labels_for_legend:
                lines_for_legend.append(line)
                labels_for_legend.append(l)

        if ax == axes[0]:
            ax.set_ylabel('Time Taken (s)', fontsize=FONT_SIZE_LABEL)

        # Use log scale due to large runtime variance
        ax.set_yscale('log')

        # Force strict 10-20-30 axis labels
        ax.set_xticks([10, 20, 30])
        ax.set_xlim(7.5, 32.5)
        ax.set_xticklabels(['10%', '20%', '30%'], fontsize=FONT_SIZE_TICK)
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)

        if show_sub:
            ax.set_title(f'{dist.capitalize()}', fontsize=FONT_SIZE_SUBTITLE)

        # Add horizontal grid lines for easier log scale reading
        ax.grid(True, zorder=0)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w
    axes_mid_y = (m['bottom'] + panel_h / 2) / fig_h
    panel_top = m['bottom'] + panel_h

    # Rotated dataset label on the left
    fig.text(m['name_x'] / fig_w, axes_mid_y, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

    # Single shared legend at the top (above titles)
    if show_legend and lines_for_legend:
        fig.legend(lines_for_legend, labels_for_legend,
                   loc='lower center', bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_y']) / fig_h),
                   ncol=len(method_order), frameon=False, fontsize=FONT_SIZE_LEGEND,
                   markerscale=LEGEND_MARKERSCALE, handlelength=LEGEND_HANDLELENGTH,
                   columnspacing=LEGEND_COLUMNSPACING, handletextpad=LEGEND_HANDLETEXTPAD,
                   borderaxespad=0.0)

    wspace = panel_wspace(n_cols, m['left'], m['right'], 0.22, fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h, wspace=wspace)

    # Single centered global x-label
    if has_xlabel:
        fig.text(axes_mid_x, m['xlabel_y'] / fig_h, 'Query Percent', va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL)

    filename = f'{dataset}_running_time_lines_combined.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    plt.close(fig)
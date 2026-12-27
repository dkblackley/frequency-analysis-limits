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
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLETEXTPAD,
    LEGEND_HANDLELENGTH,
    SAVE_PAD_INCHES,
    LEGEND_DATASET,
    SUBTITLE_DATASET,
    should_show,
    compute_row_margins,
    panel_wspace,
    format_db_name,
)


def plot_running_time_bar(time_data, dataset, distributions, output_dir, method_order, colors, labels,
                          legend=None, show_subtitles=None):
    """
    Plots a grouped bar chart for running times across multiple distributions.
    Expects time_data formatted as: time_data[dataset][distribution][method] = time_in_seconds
    """
    db_data = time_data.get(dataset, {})
    if not db_data:
        return

    n_cols = len(distributions)
    show_legend = should_show(LEGEND_DATASET, dataset, legend)
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles)

    m = compute_row_margins(has_xlabel=False, has_xticks=False, has_subtitles=show_sub,
                            has_top_legend=show_legend)
    panel_h = ROW_PANEL_HEIGHT
    fig_w = FIG_WIDTH
    fig_h = m['bottom'] + panel_h + m['top']

    fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h), sharey=True)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)

    bars_for_legend = []
    labels_for_legend = []

    for ax, dist in zip(axes, distributions):
        dist_data = db_data.get(dist, {})

        # Plot a bar for each method
        for i, method in enumerate(method_order):
            time_val = dist_data.get(method, 0.0)
            if time_val == 0.0:
                continue

            c = colors.get(method, '#000000')
            l = labels.get(method, method)

            bar = ax.bar(i, time_val, color=c, zorder=3, alpha=0.9, edgecolor='black', linewidth=0.5)

            # Store the first instance of each bar for the global legend
            if l not in labels_for_legend:
                bars_for_legend.append(bar[0])
                labels_for_legend.append(l)

        if ax == axes[0]:
            ax.set_ylabel('Time Taken (s)', fontsize=FONT_SIZE_LABEL)

        # Log scale is required due to large runtime variance
        ax.set_yscale('log')

        # Remove the x-ticks completely since the global legend handles method identification
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)

        if show_sub:
            ax.set_title(f'{dist.capitalize()}', fontsize=FONT_SIZE_SUBTITLE)

        # Add horizontal grid lines behind the bars for easier reading of log scales
        ax.grid(True, axis='y', zorder=0, linestyle='--', alpha=0.7)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w
    axes_mid_y = (m['bottom'] + panel_h / 2) / fig_h
    panel_top = m['bottom'] + panel_h

    # Rotated dataset label on the left
    fig.text(m['name_x'] / fig_w, axes_mid_y, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

    # Single shared legend at the top (above titles)
    if show_legend and bars_for_legend:
        fig.legend(bars_for_legend, labels_for_legend,
                   loc='lower center', bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_y']) / fig_h),
                   ncol=len(method_order), frameon=False, fontsize=FONT_SIZE_LEGEND,
                   handlelength=LEGEND_HANDLELENGTH, handleheight=0.8,
                   columnspacing=LEGEND_COLUMNSPACING, handletextpad=LEGEND_HANDLETEXTPAD,
                   borderaxespad=0.0)

    wspace = panel_wspace(n_cols, m['left'], m['right'], 0.16, fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h, wspace=wspace)

    filename = f'{dataset}_running_time_combined.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    plt.close(fig)
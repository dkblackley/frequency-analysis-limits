import os
import matplotlib.pyplot as plt
from globals_vars import (
    FONT_SIZE_BIG_TITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_LEGEND,
    FONT_SIZE_TICK,
    FIG_WIDTH,
    SINGLE_PANEL_HEIGHT,
    LEGEND_MARKERSCALE,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLETEXTPAD,
    LEGEND_HANDLELENGTH,
    SAVE_PAD_INCHES,
    LEGEND_DATASET,
    XLABEL_DATASET,
    SUPERTITLE_DATASET,
    should_show,
    compute_row_margins,
    format_db_name,
)


def plot_limits_time_per_recon(time_data, dataset, distributions, output_dir, dist_colors, dist_markers,
                               legend=None, show_supertitle=None, show_xlabel=None):
    db_data = time_data.get(dataset, {})
    if not db_data:
        return

    show_legend = should_show(LEGEND_DATASET, dataset, legend)
    show_super = should_show(SUPERTITLE_DATASET, dataset, show_supertitle)
    has_xlabel = should_show(XLABEL_DATASET, dataset, show_xlabel)

    # Single plot per dataset, matching FIG_WIDTH so font sizes match multi-panel figures
    m = compute_row_margins(
        has_dataset_name=False,
        has_xlabel=has_xlabel,
        has_subtitles=False,
        has_top_legend=show_legend,
        has_big_title=show_super,
        ytick_width_in=0.28,
    )
    panel_h = SINGLE_PANEL_HEIGHT
    fig_w = FIG_WIDTH
    fig_h = m['bottom'] + panel_h + m['top']
    panel_top = m['bottom'] + panel_h

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.set_layout_engine(None)

    lines_for_legend = []
    labels_for_legend = []

    # Hardcoded to only evaluate LAMa/limits
    method = "limits"

    for dist in distributions:
        dist_data = db_data.get(dist, {})
        method_runs = dist_data.get(method, [])
        if not method_runs:
            continue

        method_runs.sort(key=lambda x: x[0])
        x_vals = [r[0] for r in method_runs]

        # Calculate time per reconstruction
        y_vals = [(max(0.0001, r[1]) / 10001.0) for r in method_runs]

        c = dist_colors.get(dist, '#000000')
        mk = dist_markers.get(dist, 'o')
        l = dist.capitalize()

        line, = ax.plot(x_vals, y_vals, marker=mk, linestyle='-', label=l, alpha=0.9, color=c, zorder=3)

        lines_for_legend.append(line)
        labels_for_legend.append(l)

    if not lines_for_legend:
        plt.close(fig)
        return

    ax.set_ylabel('Time per Recon. (s)', fontsize=FONT_SIZE_LABEL)
    if has_xlabel:
        ax.set_xlabel('Query Percent', fontsize=FONT_SIZE_LABEL)

    # Force strict 10-20-30 axis labels
    ax.set_xticks([10, 20, 30])
    ax.set_xlim(9.5, 30.5)
    ax.set_xticklabels(['10%', '20%', '30%'], fontsize=FONT_SIZE_TICK)
    ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK)

    ax.grid(True, zorder=0)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w

    if show_super:
        fig.text(axes_mid_x, (panel_top + m['big_title_y']) / fig_h,
                 f'{format_db_name(dataset)} - LAMa',
                 va='center', ha='center', fontsize=FONT_SIZE_BIG_TITLE, fontweight='bold')

    # Legend at the top (above title) using Distribution mapped handles
    if show_legend:
        fig.legend(lines_for_legend, labels_for_legend,
                   loc='lower center', bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_y']) / fig_h),
                   ncol=len(distributions), frameon=False, fontsize=FONT_SIZE_LEGEND,
                   markerscale=LEGEND_MARKERSCALE, handlelength=LEGEND_HANDLELENGTH,
                   columnspacing=LEGEND_COLUMNSPACING, handletextpad=LEGEND_HANDLETEXTPAD,
                   borderaxespad=0.0)

    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h)

    filename = f'{dataset}_limits_time_per_recon.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    plt.close(fig)
import os
import json
import matplotlib.pyplot as plt

import main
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
    VC_PANEL_GAP,
    compute_row_margins,
    panel_wspace,
)


def plot_vc_bounds(json_filepath, output_dir):
    if not os.path.exists(json_filepath):
        print(f"Error: Could not find {json_filepath}")
        return

    with open(json_filepath, 'r') as f:
        data = json.load(f)

    distributions = ["uniform", "gaussian", "beta"]
    n_cols = len(distributions)

    m = compute_row_margins(has_dataset_name=False, has_top_legend=True)
    panel_h = ROW_PANEL_HEIGHT
    fig_w = FIG_WIDTH
    fig_h = m['bottom'] + panel_h + m['top']
    panel_top = m['bottom'] + panel_h

    fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h), sharey=True)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)

    lines_for_legend = []
    labels_for_legend = []

    for ax, dist in zip(axes, distributions):
        dist_data = data.get(dist, {})
        if not dist_data:
            continue

        max_err = dist_data.get("true_max_err", [])
        vc_bnd = dist_data.get("vc_bound", [])

        x_vals = list(range(1, len(max_err) + 1))

        # Plot Max Error (Solid Blue Square)
        l1, = ax.plot(x_vals, max_err, marker='s', linestyle='-', color='#0072B2',
                      linewidth=LINE_WIDTH * 0.8, markersize=2.0, markevery=5,
                      label='Empirical Error', zorder=3)

        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1.0'])
        ax.tick_params(axis='both', which='major', labelsize=FONT_SIZE_TICK, pad=2)

        # Plot VC Bound (Dotted Red Line, no markers)
        l3, = ax.plot(x_vals, vc_bnd, marker='', linestyle=':', color='red',
                      linewidth=LINE_WIDTH, label='VC Bound', zorder=2)

        if ax == axes[0]:
            lines_for_legend.extend([l1, l3])
            labels_for_legend.extend(['Empirical Error', 'Theoretical Approximation'])
            ax.set_ylabel('Error', fontsize=FONT_SIZE_LABEL)

        ax.set_title(f'{dist.capitalize()}', fontsize=FONT_SIZE_SUBTITLE)
        ax.grid(True, zorder=0)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(0, 1)

    axes_mid_x = (m['left'] + (fig_w - m['left'] - m['right']) / 2) / fig_w

    # Single shared legend at the top (above titles)
    fig.legend(lines_for_legend, labels_for_legend,
               loc='lower center', bbox_to_anchor=(axes_mid_x, (panel_top + m['top_legend_y']) / fig_h),
               ncol=2, frameon=False, fontsize=FONT_SIZE_LEGEND,
               markerscale=LEGEND_MARKERSCALE * 1.4, handlelength=LEGEND_HANDLELENGTH,
               handletextpad=LEGEND_HANDLETEXTPAD, columnspacing=LEGEND_COLUMNSPACING,
               borderaxespad=0.0, borderpad=-0.05)

    wspace = panel_wspace(n_cols, m['left'], m['right'], VC_PANEL_GAP, fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h, wspace=wspace)

    # Global X-Axis Label
    fig.text(axes_mid_x, m['xlabel_y'] / fig_h, 'Number of Queries Issued', va='center', ha='center',
             fontsize=FONT_SIZE_BIG_LABEL)

    os.makedirs(output_dir, exist_ok=True)
    filename = 'vc_bounds_combined.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    plt.close(fig)
    print(f"Saved plot to ./{output_dir}/{filename}")


if __name__ == "__main__":
    main.setup_sleek_style()
    # Point this to your generated JSON
    plot_vc_bounds("../vc_bounds_results.json", "plots")
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

from falzon import falzon_mse_distribution
from globals_vars import (
    FONT_SIZE_BIG_TITLE,
    FONT_SIZE_BIG_LABEL,
    FONT_SIZE_SUBTITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_TICK,
    FIG_WIDTH as DEFAULT_FIG_WIDTH,
    FALZON_PANEL_HEIGHT,
    SAVE_PAD_INCHES,
    XLABEL_DATASET,
    SUPERTITLE_DATASET,
    SUBTITLE_DATASET,
    should_show,
    compute_row_margins,
    format_db_name,
    format_y_axis,
)
from plot_falzon import load_lama_mses

# ==========================================
# LAYOUT (all in inches), separate from plot_falzon.py
# ==========================================
PANEL_WIDTH = 1.35              # width of each individual histogram (used only when FIG_WIDTH is None)
PANEL_HEIGHT = FALZON_PANEL_HEIGHT  # height of each individual histogram
PANEL_GAP = 0.10                # gap between the LAMa panels (Gaussian -> Beta -> Uniform)
FALZON_GAP = 0.22               # gap between the last LAMa panel and the Falzon (Any Dist.) panel
FIG_WIDTH = DEFAULT_FIG_WIDTH   # fixed total row width so font sizes match all other figures
XLABEL_EVERY_ROW = False        # True: every dataset gets the big x-axis label
                                # False: only the row called with show_xlabel=True (the bottom row)


def plot_falzon_any_histograms(paths, grid, dataset, output_dir, colors, labels, show_header=None,
                               show_xlabel=None, show_supertitle=None, show_subtitles=None):
    """
    One row of MSE-by-all-reconstructions histograms: LAMa under each distribution, then a
    single Falzon et al. (CCS 2020) panel. Falzon et al.'s output E(D) does not depend on the
    query distribution (see falzon.py), so it gets one "Any Dist." column.

    paths:       {dist: (hist_json_path, recon_json_path)}, in left-to-right order.
    show_header: optional override for both supertitle and subtitles; None = use globals_vars filters.
    show_xlabel: optional override for the big x-axis label; None = use XLABEL_DATASET from globals_vars.py.
    """
    # (column title, method, MSEs)
    columns = []
    true_pts = None
    for dist, (hist_json_path, recon_json_path) in paths.items():
        if not os.path.exists(recon_json_path):
            print(f"[SKIP] LAMa reconstruction JSON not found: {recon_json_path}")
            columns.append((f'{dist.capitalize()} Dist.', 'limits', []))
            continue

        if true_pts is None:
            with open(recon_json_path, 'r') as f:
                true_pts = [p["true"] for p in json.load(f)[0]]

        columns.append((f'{dist.capitalize()} Dist.', 'limits',
                        load_lama_mses(hist_json_path, recon_json_path, labels['limits'])))

    if true_pts is None:
        return

    falzon_mses, r = falzon_mse_distribution(true_pts, grid)
    if 2 ** r > 2 ** 20:
        print(f"[WARN] {dataset}: Falzon et al. E(D) has 4 x 2^{r} databases, histogram is sampled")
    columns.append(('Any Dist.', 'falzon', falzon_mses.tolist()))

    def make_bins(mses):
        local_max_mse = max(mses)
        local_max_mse = 1.0 if local_max_mse <= 0.0 else local_max_mse * 1.05
        return np.linspace(0.0, local_max_mse, 7)

    # One y-limit for the whole row, so panels with the same data always get the same y-axis
    y_max = max([8] + [np.histogram(mses, bins=make_bins(mses))[0].max() for _, _, mses in columns if mses])

    show_super = should_show(SUPERTITLE_DATASET, dataset, show_supertitle if show_supertitle is not None else show_header)
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles if show_subtitles is not None else show_header)

    has_xlabel = XLABEL_EVERY_ROW or should_show(XLABEL_DATASET, dataset, show_xlabel)
    m = compute_row_margins(
        has_xlabel=has_xlabel,
        has_subtitles=show_sub,
        has_group_titles=show_sub,
        has_big_title=show_super,
        right_in=0.06,
    )

    n_cols = len(columns)
    gaps = (n_cols - 2) * PANEL_GAP + FALZON_GAP

    if FIG_WIDTH is None:
        panel_width = PANEL_WIDTH
        fig_width = m['left'] + n_cols * panel_width + gaps + m['right']
    else:
        fig_width = FIG_WIDTH
        panel_width = (fig_width - m['left'] - m['right'] - gaps) / n_cols
        if panel_width <= 0:
            raise ValueError(f"FIG_WIDTH = {FIG_WIDTH} is too small for the margins and gaps")

    fig_height = m['bottom'] + PANEL_HEIGHT + m['top']
    panels_top = (m['bottom'] + PANEL_HEIGHT) / fig_height
    panels_mid_y = (m['bottom'] + PANEL_HEIGHT / 2) / fig_height
    panels_mid_x = (m['left'] + (fig_width - m['left'] - m['right']) / 2) / fig_width

    fig = plt.figure(figsize=(fig_width, fig_height))
    fig.set_layout_engine(None)

    x = m['left']
    for i, (title, method, mses) in enumerate(columns):
        if i == n_cols - 1:
            x += FALZON_GAP - PANEL_GAP

        ax = fig.add_axes([x / fig_width, m['bottom'] / fig_height,
                           panel_width / fig_width, PANEL_HEIGHT / fig_height])

        if show_sub:
            fig.text((x + panel_width / 2) / fig_width, panels_top + m['group_title_y'] / fig_height,
                     title, va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

        x += panel_width + PANEL_GAP

        if not mses:
            ax.set_axis_off()
            continue

        c = colors.get(method, '#000000')
        ax.hist(mses, bins=make_bins(mses), color=c, alpha=0.55, edgecolor=c, linewidth=0.5, rwidth=0.9)
        ax.set_ylim(0, y_max)

        if show_sub:
            ax.set_title(f'{labels.get(method, method)}', fontsize=FONT_SIZE_SUBTITLE, pad=3)

        if i == 0:
            ax.set_ylabel('# of Solutions', fontsize=FONT_SIZE_LABEL)

        ax.tick_params(axis='x', labelsize=FONT_SIZE_TICK)
        ax.tick_params(axis='y', labelsize=FONT_SIZE_TICK, labelleft=(i == 0))

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))

        ax.yaxis.set_major_formatter(FuncFormatter(format_y_axis))
        ax.xaxis.set_major_formatter(FuncFormatter(format_y_axis))

        ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Rotated dataset label on the left
    fig.text(m['name_x'] / fig_width, panels_mid_y, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE_BIG_LABEL, fontweight='bold')

    # Single shared x-axis label under the whole row
    if has_xlabel:
        fig.text(panels_mid_x, m['xlabel_y'] / fig_height,
                 'Mean Squared Error (MSE)', va='center', ha='center', fontsize=FONT_SIZE_BIG_LABEL)

    if show_super:
        fig.text(panels_mid_x, panels_top + m['big_title_y'] / fig_height,
                 f"{labels['limits']} vs Falzon et al.", va='center', ha='center',
                 fontsize=FONT_SIZE_BIG_TITLE, fontweight='bold')

    filename = f'falzon_any_histogram_{dataset}.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight', pad_inches=SAVE_PAD_INCHES)
    plt.close(fig)

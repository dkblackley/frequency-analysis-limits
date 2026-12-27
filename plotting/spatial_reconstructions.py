import os
import json
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from globals_vars import (
    FONT_SIZE_SUBTITLE,
    FONT_SIZE_LEGEND,
    FIG_WIDTH,
    SPATIAL_2D_PANEL_HEIGHT,
    FIG_HEIGHT_3D,
    LEGEND_MARKER_SIZE,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLETEXTPAD,
    LEGEND_SCATTER_HANDLELENGTH,
    SAVE_PAD_INCHES,
    LEGEND_DATASET,
    SUPERTITLE_DATASET,
    SUBTITLE_DATASET,
    should_show,
    compute_row_margins,
    panel_wspace,
    format_db_name,
)


def plot_spatial_reconstruction(json_path, dataset, dist, output_dir, method_order, colors, labels,
                                legend=None, show_supertitle=None, show_subtitles=None):
    if not os.path.exists(json_path):
        print(f"[SKIP] Spatial JSON not found: {json_path}")
        return

    with open(json_path, 'r') as f:
        export_data = json.load(f)

    true_coords = export_data.get("true_coords", [])
    method_coords = export_data.get("method_coords", {})

    plot_methods = [m for m in method_order if m in method_coords]
    n_cols = len(plot_methods)

    if n_cols == 0:
        return

    show_legend = should_show(LEGEND_DATASET, dataset, legend)
    show_super = should_show(SUPERTITLE_DATASET, dataset, show_supertitle)
    show_sub = should_show(SUBTITLE_DATASET, dataset, show_subtitles)

    m = compute_row_margins(
        has_dataset_name=False, has_ylabel=False, has_xlabel=False, has_xticks=False,
        has_subtitles=show_sub, has_top_legend=show_legend, has_big_title=show_super,
        ytick_width_in=0.0, right_in=0.04,
    )
    panel_h = SPATIAL_2D_PANEL_HEIGHT
    fig_w = FIG_WIDTH
    fig_h = m['bottom'] + panel_h + m['top']
    panel_top = m['bottom'] + panel_h

    fig, axes = plt.subplots(1, n_cols, figsize=(fig_w, fig_h), sharey=True, sharex=True)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)

    # 1. Calculate global boundaries for consistent scaling across subplots
    all_pts = list(true_coords)
    for pts in method_coords.values():
        all_pts.extend(pts)

    all_pts = np.array(all_pts)
    if len(all_pts) > 0:
        min_x, max_x = all_pts[:, 0].min(), all_pts[:, 0].max()
        min_y, max_y = all_pts[:, 1].min(), all_pts[:, 1].max()
    else:
        min_x, max_x, min_y, max_y = 0, 1, 0, 1

    edge_margin_x = max((max_x - min_x) * 0.05, 1.0)
    edge_margin_y = max((max_y - min_y) * 0.05, 1.0)

    # Scale dot area gently with FIG_WIDTH so points stay crisp at any width
    dot_scale = (fig_w / 3.5) ** 1.3

    # 2. Render Subplots
    legend_handles = []
    gt_added = False
    for ax, method in zip(axes, plot_methods):
        c = colors.get(method, '#000000')
        method_name = labels.get(method, method)
        recon_pts = np.array(method_coords[method])
        true_pts = np.array(true_coords)

        if method_name == "Remin":
            method_name = "Remin+"
            c = colors.get("reminp", "#000000")

        # Plot Ground Truth
        if len(true_pts) > 0:
            ax.scatter(true_pts[:, 0], true_pts[:, 1], c="whitesmoke", s=6 * dot_scale, alpha=0.85,
                       label="Ground Truth", zorder=1, edgecolors='gainsboro', linewidths=0.4, rasterized=True)
            if not gt_added:
                legend_handles.append(Line2D(
                    [], [], marker='o', linestyle='None',
                    markerfacecolor='whitesmoke', markeredgecolor='silver', markeredgewidth=0.6,
                    markersize=LEGEND_MARKER_SIZE, label="Ground Truth",
                ))
                gt_added = True

        # Plot Reconstructed
        if len(recon_pts) > 0:
            ax.scatter(recon_pts[:, 0], recon_pts[:, 1], c=c, s=2.5 * dot_scale, alpha=1.0,
                       label=method_name, zorder=2, edgecolors=c, linewidths=0.25, rasterized=True)
            legend_handles.append(Line2D(
                [], [], marker='o', linestyle='None',
                markerfacecolor=c, markeredgecolor=c, markeredgewidth=0.4,
                markersize=LEGEND_MARKER_SIZE, label=method_name,
            ))

        if show_sub:
            ax.set_title(method_name, fontsize=FONT_SIZE_SUBTITLE, pad=3)

        ax.set_xlim(min_x - edge_margin_x, max_x + edge_margin_x)
        ax.set_ylim(min_y - edge_margin_y, max_y + edge_margin_y)

        ax.grid(False)
        ax.axis('off')

    # Single shared legend at the top (above suptitle and subtitles) so scatter points are never obscured
    if show_legend and legend_handles:
        fig.legend(
            handles=legend_handles,
            loc='lower center',
            bbox_to_anchor=(0.5, (panel_top + m['top_legend_y']) / fig_h),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=FONT_SIZE_LEGEND,
            handlelength=LEGEND_SCATTER_HANDLELENGTH,
            handletextpad=LEGEND_HANDLETEXTPAD,
            columnspacing=LEGEND_COLUMNSPACING,
            borderaxespad=0.0,
        )

    # 3. Big Title
    if show_super:
        fig.text(0.5, (panel_top + m['big_title_y']) / fig_h,
                 f'{format_db_name(dataset)} - {dist.capitalize()} Distribution',
                 va='center', ha='center', fontsize=FONT_SIZE_SUBTITLE, fontweight='bold')

    wspace = panel_wspace(n_cols, m['left'], m['right'], gap_in=0.14, fig_w=fig_w)
    plt.subplots_adjust(left=m['left'] / fig_w, right=1 - m['right'] / fig_w,
                        bottom=m['bottom'] / fig_h, top=panel_top / fig_h, wspace=wspace)

    filename = f'{dataset}_{dist}_reconstruction.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf',
                bbox_inches='tight', pad_inches=SAVE_PAD_INCHES, dpi=300)
    plt.close(fig)


def plot_3d_reconstruction(json_filepath, output_dir):
    """Replaces standalone plot_reconstruction script from Source 9"""
    if not os.path.exists(json_filepath):
        print(f"[SKIP] 3D JSON not found: {json_filepath}")
        return

    with open(json_filepath, 'r') as f:
        data = json.load(f)

    true_points = np.array(data.get("true_points", []))
    centroid_points = np.array(data.get("centroid_points", []))

    if len(true_points) == 0 or len(centroid_points) == 0:
        return

    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT_3D))
    fig.set_layout_engine(None)

    # Calculate global 3D limits to match camera views
    all_pts = np.vstack((true_points, centroid_points))
    mid_vals = (all_pts.max(axis=0) + all_pts.min(axis=0)) * 0.5
    max_range = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() / 2.0

    method_titles = {
        'centroid': 'Centroid Reconstruction',
        'ball': 'Ball Reconstruction',
        'diameter': 'Diameter Midpoint Reconstruction',
        'lowest-cost': 'Lowest-Cost Reconstruction',
    }
    recon_title = method_titles.get(data.get("method", "centroid"), 'Centroid Reconstruction')
    axes_config = [
        (1, true_points, 'lightgrey', 'dimgrey', 'Ground Truth'),
        (2, centroid_points, '#0072B2', 'white', recon_title)
    ]

    dot_scale = (FIG_WIDTH / 3.5) ** 1.3
    title_widths_in = []
    for idx, pts, c, edge_c, title in axes_config:
        ax = fig.add_subplot(1, 2, idx, projection='3d')

        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=c, s=1.6 * dot_scale, alpha=0.9, edgecolors=edge_c, linewidth=0.2)

        t = ax.set_title(title, fontsize=FONT_SIZE_SUBTITLE - 4, fontweight="bold", y=0.96, pad=2)
        title_widths_in.append(t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi)

        ax.set_xlim(mid_vals[0] - max_range, mid_vals[0] + max_range)
        ax.set_ylim(mid_vals[1] - max_range, mid_vals[1] + max_range)
        ax.set_zlim(mid_vals[2] - max_range, mid_vals[2] + max_range)

        # Remove axes ticks
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))

        # Solid, thin grey grid lines
        ax.xaxis._axinfo["grid"].update({"color": "lightgrey", "linewidth": 0.35, "linestyle": "-"})
        ax.yaxis._axinfo["grid"].update({"color": "lightgrey", "linewidth": 0.35, "linestyle": "-"})
        ax.zaxis._axinfo["grid"].update({"color": "lightgrey", "linewidth": 0.35, "linestyle": "-"})

        ax.view_init(elev=20, azim=45)

        # 3D axes stay square and would sit centred in their wide slots, leaving a big
        # empty gap between the panels: anchor them towards the middle of the figure.
        ax.set_anchor('E' if idx == 1 else 'W')

    # Slots just wide enough for each square cube, gap_in inches apart, centred.
    bottom, top = 0.02, 0.92
    cube_in = (top - bottom) * FIG_HEIGHT_3D
    # Smallest gap that keeps the (centred) titles title_clearance_in apart; the titles,
    # not the cubes, are the widest thing, so they set how close the panels can get.
    title_clearance_in = 0.12
    gap_in = max(0.1, sum(title_widths_in) / 2 + title_clearance_in - cube_in)
    side_in = (FIG_WIDTH - 2 * cube_in - gap_in) / 2
    plt.subplots_adjust(left=side_in / FIG_WIDTH, right=1 - side_in / FIG_WIDTH,
                        bottom=bottom, top=top, wspace=gap_in / cube_in)

    filename = '3d_reconstruction_plot.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf',
                bbox_inches='tight', pad_inches=SAVE_PAD_INCHES, transparent=True)
    plt.close(fig)
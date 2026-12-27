import os
import json
import numpy as np
import matplotlib.pyplot as plt

from globals_vars import (
    FONT_SIZE_SUBTITLE,
    FIG_WIDTH,
    FIG_HEIGHT_3D,
    SAVE_PAD_INCHES,
)


def plot_3d_reconstruction(json_filepath, output_dir):
    """Plots side-by-side 3D ground truth vs reconstructed points from dump_3d_points output."""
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

# ==========================================
# FONT SIZES (pt, true-to-scale at FIG_WIDTH)
# ==========================================
SCALE = 2.0
FONT_SIZE_BIG_TITLE = 11 * SCALE   # Big titles (figure-level headers)
FONT_SIZE_BIG_LABEL = 9 * SCALE   # Big labels spanning multiple plots (global axis labels, dataset names, group titles)
FONT_SIZE_SUBTITLE = 9 * SCALE     # Sub-titles above a single subplot (e.g. "Uniform", "Gaussian", method names)
FONT_SIZE_LABEL = 8 * SCALE        # Per-axis labels (e.g. "MSE", "# of Solutions", "Time Taken (s)")
FONT_SIZE_LEGEND = 9 * SCALE       # Legends
FONT_SIZE_TICK = 7 * SCALE         # Axis tick labels

# Backward-compatible alias
FONT_SIZE = FONT_SIZE_LABEL

PT_TO_IN = 1.0 / 72.0

# ==========================================
# STANDARD FIGURE DIMENSIONS (inches)
# ==========================================
# Every figure targets FIG_WIDTH so font sizes stay visually consistent across
# 1-panel and multi-panel figures. Edit FIG_WIDTH, the panel heights, or any
# FONT_SIZE_* above and all plots automatically adjust margins and panel widths.
FIG_WIDTH = 7.0
ROW_PANEL_HEIGHT = 0.75        # Subplot height for multi-panel 1-row plots
FALZON_PANEL_HEIGHT = 0.45     # Subplot height for Falzon histogram rows
SINGLE_PANEL_HEIGHT = 1.0      # Subplot height for 1-panel figures (time per recon)
SPATIAL_2D_PANEL_HEIGHT = 0.9 # Subplot height for 2D spatial reconstructions
FIG_HEIGHT_3D = 1.75            # Total height for 2-panel 3D reconstruction

# Convenience default figsize height for matplotlib rcParams
FIG_HEIGHT_SINGLE = SINGLE_PANEL_HEIGHT + 0.85

# Stroke / marker / save defaults
AXES_LINEWIDTH = 0.75
LINE_WIDTH = 1.5
MARKER_SIZE = 4.5
LEGEND_MARKERSCALE = 1.5           # Scale factor for line-plot markers inside legends
LEGEND_MARKER_SIZE = 5.0           # Point diameter (pt) for scatter-plot dots inside legends
LEGEND_COLUMNSPACING = 0.5         # Horizontal gap between legend entries (font-size units)
LEGEND_HANDLETEXTPAD = 0.25        # Horizontal gap between legend icon and its text (font-size units)
LEGEND_HANDLELENGTH = 1.25          # Width of line/bar/patch handles in legends (font-size units)
LEGEND_SCATTER_HANDLELENGTH = 0.8  # Width of dot-only handles in scatter legends (font-size units)
LEGEND_ROW_GAP = 0.06              # Vertical gap (in) between stacked legend rows
SAVE_PAD_INCHES = 0.02

# Horizontal gap (in) between neighbouring subplots, per figure
VC_PANEL_GAP = 0.34                # do_vc_plot.py (VC bound vs empirical error)

# ==========================================
# PER-DATASET DISPLAY FILTERS
# ==========================================
# None = show on every dataset; a dataset name (e.g. "shopparis", "spitz") = show only on
# that dataset; a list/tuple/set of names = show on those datasets; False = hide everywhere.
LEGEND_DATASET = "spitz"
XLABEL_DATASET = ["busstop", "shopparis", "cali", "highway", "nh"]
SUPERTITLE_DATASET = "spitz"
# SUPERTITLE_DATASET = None
SUBTITLE_DATASET = "spitz"
# SUBTITLE_DATASET = None


def should_show(target, dataset, override=None):
    """Return True if a figure element configured by `target` should be shown for `dataset`."""
    if override is not None:
        return bool(override)
    if target is None:
        return True
    if target is False:
        return False
    if isinstance(target, str):
        return dataset == target
    return dataset in target


def compute_row_margins(
    has_dataset_name=True,
    has_ylabel=True,
    has_xlabel=True,
    has_xticks=True,
    has_subtitles=True,
    has_top_legend=False,
    n_top_legends=0,
    has_bottom_legend=False,
    n_bottom_legends=0,
    has_big_title=False,
    has_group_titles=False,
    ytick_width_in=0.24,
    right_in=0.08,
):
    """Compute font-aware figure margins (in inches) and key anchor offsets so editing
    FIG_WIDTH or any FONT_SIZE_* keeps labels, titles, and legends cleanly spaced."""
    left_in = 0.04
    name_x_in = 0.04 + (FONT_SIZE_BIG_LABEL * PT_TO_IN) / 2
    if has_dataset_name:
        left_in += FONT_SIZE_BIG_LABEL * PT_TO_IN + 0.08
    if has_ylabel:
        left_in += FONT_SIZE_LABEL * PT_TO_IN + 0.09
    left_in += ytick_width_in

    n_bot = max(n_bottom_legends, 1 if has_bottom_legend else 0)
    bottom_in = 0.04
    bottom_legend_ys_in = []
    for _ in range(n_bot):
        bottom_legend_ys_in.append(bottom_in - 0.02)
        bottom_in += FONT_SIZE_LEGEND * PT_TO_IN + LEGEND_ROW_GAP
    bottom_legend_y_in = bottom_legend_ys_in[0] if bottom_legend_ys_in else 0.02
    xlabel_y_in = bottom_in + (FONT_SIZE_BIG_LABEL * PT_TO_IN) / 2
    if has_xlabel:
        bottom_in += FONT_SIZE_BIG_LABEL * PT_TO_IN + 0.08
    if has_xticks:
        bottom_in += FONT_SIZE_TICK * PT_TO_IN + 0.08

    # Stack top elements upward from the top edge of the subplot panels:
    # subtitles -> group titles -> big title / suptitle -> top legend(s)
    y_above = 0.02
    if has_subtitles:
        y_above += FONT_SIZE_SUBTITLE * PT_TO_IN + 0.09
    group_title_y_in = y_above + (FONT_SIZE_BIG_LABEL * PT_TO_IN) / 2
    if has_group_titles:
        y_above += FONT_SIZE_BIG_LABEL * PT_TO_IN + 0.07
    big_title_y_in = y_above + (FONT_SIZE_BIG_TITLE * PT_TO_IN) / 2 + 0.02
    if has_big_title:
        y_above += FONT_SIZE_BIG_TITLE * PT_TO_IN + 0.08
    n_top = max(n_top_legends, 1 if has_top_legend else 0)
    top_legend_ys_in = []
    for _ in range(n_top):
        top_legend_ys_in.append(y_above - 0.02)
        y_above += FONT_SIZE_LEGEND * PT_TO_IN + LEGEND_ROW_GAP
    top_legend_y_in = top_legend_ys_in[0] if top_legend_ys_in else y_above
    top_in = max(y_above + 0.03, 0.06)

    return dict(
        left=left_in,
        right=right_in,
        bottom=bottom_in,
        top=top_in,
        name_x=name_x_in,
        xlabel_y=xlabel_y_in,
        bottom_legend_y=bottom_legend_y_in,
        bottom_legend_ys=bottom_legend_ys_in,
        group_title_y=group_title_y_in,
        top_legend_y=top_legend_y_in,
        top_legend_ys=top_legend_ys_in,
        big_title_y=big_title_y_in,
    )


def panel_wspace(n_cols, left_in, right_in, gap_in, fig_w=None):
    """Convert a desired physical gap (inches) between subplots into matplotlib wspace."""
    if n_cols <= 1:
        return 0.0
    if fig_w is None:
        fig_w = FIG_WIDTH
    panel_w = (fig_w - left_in - right_in - (n_cols - 1) * gap_in) / n_cols
    if panel_w <= 0:
        raise ValueError(f"FIG_WIDTH={fig_w} is too small for {n_cols} columns with gap_in={gap_in}")
    return gap_in / panel_w

def format_db_name(db: str) -> str:
    match db:
        case "shopparis":
            return "Paris"
        case "busstop":
            return "Shanghai"
        case "cali":
            return "California"
        case "drink":
            return "Amsterdam"
        case "highway":
            return "Manhattan"
        case "spitz":
            return "Spitz"
        case "nh":
            return "New Hamp."
        case _:
            return db


def format_y_axis(value, tick_number):
    if value >= 1000:
        # 1500 -> "1.5K", so neighbouring ticks don't both read "1K"
        if value % 1000:
            return f"{value / 1000:.1f}K"
        return f"{int(value / 1000)}K"

    if 0 < value < 1:  # 0.1, 0.01 (log axes reaching near-exact reconstructions)
        return f"{value:g}"
    return f"{int(value)}"
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.transforms import Bbox

from data_loader import calculate_mse
from globals_vars import FONT_SIZE, format_db_name, format_y_axis


def plot_reconstruction_histograms(json_path, dataset, dist, output_dir, method_order, colors, labels):
    if not os.path.exists(json_path):
        print(f"[SKIP] Histogram JSON not found: {json_path}")
        return

    with open(json_path, 'r') as f:
        mse_data = json.load(f)

    # Filter to ensure we only plot methods available in the JSON file
    plot_methods = [m for m in method_order if m in mse_data or labels.get(m, m) in mse_data]
    n_cols = len(plot_methods)

    if n_cols == 0:
        return

    fig, axes = plt.subplots(1, n_cols, figsize=(11 * n_cols + 2, 11), sharey=False)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)

    for ax, method in zip(axes, plot_methods):
        # Rust outputs labels directly for this struct, so we fetch by the label name
        method_key = labels.get(method, method)

        # Structure is [ [list_of_mses], best_mse ]
        mses = mse_data.get(method_key, [[], 0.0])[0]
        c = colors.get(method, '#000000')

        if not mses:
            continue

        min_mse = 0.0
        local_max_mse = max(mses)

        if local_max_mse <= 0.0:
            local_max_mse = 1.0
        else:
            local_max_mse *= 1.05


        bins = np.linspace(min_mse, local_max_mse, 7)

        ax.hist(mses, bins=bins, color=c, alpha=0.55, edgecolor=c, linewidth=2, rwidth=0.9)

        ax.set_title(f'{method_key}', fontsize=FONT_SIZE + 40)
        if ax == axes[1]:
            ax.set_xlabel('MSE', fontsize=FONT_SIZE + 30)

        if ax == axes[0]:
            ax.set_ylabel('# of Solutions', fontsize=FONT_SIZE + 10, y=0.6)
            ax.set_ylim(0, 8)

        ax.tick_params(axis='x', labelsize=FONT_SIZE - 10)
        ax.tick_params(axis='y', labelsize=FONT_SIZE - 10)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

        ax.yaxis.set_major_formatter(FuncFormatter(format_y_axis))
        ax.xaxis.set_major_formatter(FuncFormatter(format_y_axis))

        ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Massive Rotated Super Title
    fig.text(0.08, 0.65, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE + 20, fontweight='bold')

    # Centered top title for the current distribution
    fig.text(0.55, 1.0, f'{dist.capitalize()} Dist.', va='center', ha='center',
             fontsize=FONT_SIZE + 40)

    plt.subplots_adjust(left=0.16, bottom=0.4, top=0.75, wspace=0.3, right=1.0)

    filename = f'mse_histogram_{dataset}_{dist}.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight')
    plt.close(fig)



def _stream_reconstruction_mses(path, chunk_size=4 * 1024 * 1024):
    """Stream-read a `[ [ {true, reconstructed}, ... ], ... ]` reconstruction JSON file
    one database at a time so multi-GB files (e.g. 1M DBs ~ 13 GB) use O(1) RAM."""
    decoder = json.JSONDecoder()
    mses = []
    buf = ""
    idx = 0
    eof = False

    def refill(f):
        nonlocal buf, idx, eof
        if idx > 0:
            buf = buf[idx:]
            idx = 0
        chunk = f.read(chunk_size)
        if not chunk:
            eof = True
            return False
        buf += chunk
        return True

    with open(path, 'r') as f:
        # Advance to opening '[' of the outer list
        while True:
            while idx < len(buf) and buf[idx] in ' \t\r\n':
                idx += 1
            if idx < len(buf):
                if buf[idx] != '[':
                    raise ValueError(f"Expected '[' at start of {path}")
                idx += 1
                break
            if not refill(f):
                return mses

        # Decode one database (`run`) at a time
        while True:
            while True:
                while idx < len(buf) and buf[idx] in ' \t\r\n,':
                    idx += 1
                if idx < len(buf):
                    break
                if not refill(f):
                    return mses
            if buf[idx] == ']':
                return mses

            while True:
                try:
                    run, idx = decoder.raw_decode(buf, idx)
                    break
                except json.JSONDecodeError:
                    if not refill(f):
                        raise

            mses.append(calculate_mse(
                [p["true"] for p in run],
                [p["reconstructed"] for p in run],
            ))
            if idx >= chunk_size:
                buf = buf[idx:]
                idx = 0


def plot_lama_flat_distributions(base_dir, dataset, output_dir, grid="50x50_pad10"):
    """Replaces plot_lama_distributions from flat_dist_hist.rs"""
    distributions = ["gaussian", "uniform", "flat"]
    dist_to_mse = {}

    # 1. Load the Data dynamically (new _p1 naming first, legacy _e0_d* fallback for 15x15)
    for dist in distributions:
        candidates = [
            f"{base_dir}/{grid}/{dataset}/limits/{dataset}_{dist}_p1_reconstruction.json",
            f"{base_dir}/{grid}/{dataset}/limits/{dataset}_{dist}_e0_d0.1_reconstruction.json",
            f"{base_dir}/{grid}/{dataset}/limits/{dataset}_{dist}_e0_d0.001_reconstruction.json",
        ]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:
            print(f"[SKIP] LAMa Flat data not found: {candidates[0]}")
            continue

        mses = _stream_reconstruction_mses(path)

        if mses:
            print(f"{dataset} ({grid}) {dist}: {len(mses)} DBs, "
                  f"min MSE {min(mses):.2f}, max MSE {max(mses):.2f}")
            dist_to_mse[dist] = mses

    plot_dists = [d for d in distributions if d in dist_to_mse]
    n_cols = len(plot_dists)
    if n_cols == 0:
        return

    # 2. Setup Canvas
    fig, axes = plt.subplots(1, n_cols, figsize=(11 * n_cols + 2, 11), sharey=False)
    if n_cols == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    fig.set_layout_engine(None)
    lama_color = '#0072B2'

    # 3. Plot Histograms
    for i, (ax, dist) in enumerate(zip(axes, plot_dists)):
        mses = dist_to_mse[dist]

        min_mse = 0.0
        raw_max = max(mses)
        all_zero = raw_max <= 0.0
        local_max_mse = 1.0 if all_zero else raw_max * 1.05

        bins = np.linspace(min_mse, local_max_mse, 7)

        ax.hist(mses, bins=bins, color=lama_color, alpha=0.55, edgecolor=lama_color, linewidth=2, rwidth=0.9)

        ax.set_title(f'{dist.capitalize()} Dist.', fontsize=FONT_SIZE + 25, loc='center', x=0.55)

        if i == n_cols // 2:
            ax.set_xlabel('MSE', fontsize=FONT_SIZE + 30)

        if all_zero and len(mses) <= 2:
            ax.set_ylim(0, 2)

        if i == 0:
            ax.set_ylabel('# of Solutions', fontsize=FONT_SIZE - 1, y=0.4)

        ax.tick_params(axis='x', labelsize=FONT_SIZE - 10)
        ax.tick_params(axis='y', labelsize=FONT_SIZE - 10)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(format_y_axis))

        if all_zero:
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(['0', '0.5', '1'], fontsize=FONT_SIZE - 10)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(format_y_axis))

        ax.grid(axis='y', linestyle='--', alpha=0.7)

    # 4. Massive Rotated Super Title
    fig.text(0.08, 0.55, format_db_name(dataset), va='center', ha='center',
             rotation='vertical', fontsize=FONT_SIZE + 10, fontweight='bold')

    plt.subplots_adjust(left=0.16, bottom=0.4, top=0.75, wspace=0.3, right=1.0)

    filename = f'histogram_{dataset}_lama_flat.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf', bbox_inches='tight')
    plt.close(fig)

def _fit_noise_layout(fig, n_cols, ax_w, ax_h, gap, margins, name_text, super_text, pad=0.3):
    """Place the axes and figure texts from margins in inches, then widen any margin whose side has content
    falling outside the figure (or closer than pad inches to its edge) and place everything again. Text sizes
    are in points and every position is relative to the axes in inches, so one correction is enough."""
    name_left = margins["left"] - 1.05          # dataset name's centre, in inches left of the first axes
    title_above = ax_h + margins["top"] - 0.3   # super title's top edge, in inches above the axes' bottom

    def place():
        fig_w = margins["left"] + n_cols * ax_w + (n_cols - 1) * gap + margins["right"]
        fig_h = margins["bottom"] + ax_h + margins["top"]
        fig.set_size_inches(fig_w, fig_h)
        fig.subplots_adjust(left=margins["left"] / fig_w, right=1 - margins["right"] / fig_w,
                            bottom=margins["bottom"] / fig_h, top=1 - margins["top"] / fig_h, wspace=gap / ax_w)
        # Dataset name: 1.05 in from the left edge before any growth, centred on the axes' height
        name_text.set_position(((margins["left"] - name_left) / fig_w, (margins["bottom"] + ax_h / 2) / fig_h))
        if super_text is not None:
            # Super title: centred over the axes, a fixed height above them (just under the top edge before
            # any growth, so extra top margin goes above it, not between it and the 'TV x' titles)
            super_text.set_position(((margins["left"] + (fig_w - margins["left"] - margins["right"]) / 2) / fig_w,
                                     (margins["bottom"] + title_above) / fig_h))
        return fig_w, fig_h

    fig_w, fig_h = place()
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()   # puts the axis labels where they will be drawn
    # fig.get_tightbbox ignores how far an axis label runs ALONG its axis (the tall '# of Solutions' overhangs
    # the short axes above and below), so add every axis label's full extent explicitly
    labels = [lab for ax in fig.axes for lab in (ax.xaxis.label, ax.yaxis.label) if lab.get_text()]
    content = Bbox.union([fig.get_tightbbox(renderer)] +
                         [lab.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
                          for lab in labels])   # inches
    grow = {"left": pad - content.x0, "bottom": pad - content.y0,
            "right": content.x1 - (fig_w - pad), "top": content.y1 - (fig_h - pad)}
    for side, extra in grow.items():
        if extra > 0:
            margins[side] += extra
    place()


def plot_lama_noise_distributions(base_dir, dataset, output_dir, dist="gaussian", noises=(0.01, 0.03, 0.05),
                                  grid="15x15", show_xlabel=None, show_titles=None):
    """Like plot_lama_flat_distributions, but one column per TV distance of the known query distribution
    from the true one (perfect-setting noise sweep, results <dataset>_<dist>_p1_noise<tv>).

    show_titles: draw the per-column 'TV <x>' titles and the '<Dist> Distribution' super title.
    Defaults to True only for spitz (the top row of the stacked figure).
    show_xlabel: draw the 'MSE' x label under the middle column. Defaults to True only for shopparis."""
    if show_titles is None:
        show_titles = dataset == "spitz"
    if show_xlabel is None:
        show_xlabel = dataset == "shopparis"
    noise_to_mse = {}

    for noise in noises:
        path = f"{base_dir}/{grid}/{dataset}/limits/{dataset}_{dist}_p1_noise{noise:g}_reconstruction.json"
        if not os.path.exists(path):
            print(f"[SKIP] LAMa noise data not found: {path}")
            continue

        with open(path, 'r') as f:
            all_data = json.load(f)

        noise_to_mse[noise] = [calculate_mse([p["true"] for p in run], [p["reconstructed"] for p in run])
                               for run in all_data]
        print(f"{dataset} {dist} TV {noise:g}: {len(all_data)} DBs, "
              f"min MSE {min(noise_to_mse[noise]):.2f}, max MSE {max(noise_to_mse[noise]):.2f}")

    if not noise_to_mse:
        return

    plot_noises = [n for n in noises if n in noise_to_mse]
    n_cols = len(plot_noises)

    # Layout in inches instead of bbox_inches='tight': the axes keep the same size in every row, and the
    # figure only grows (by PAD) on a side where something would fall out of it. See _fit_noise_layout.
    ax_w, ax_h, gap = 8.17, 3.85, 2.45               # one histogram, and the space between two of them
    margins = {"left": 5.6, "right": 0.8,            # dataset name + y label + y ticks | last x tick overhang
               "bottom": 4.4 if show_xlabel else 2.2,
               "top": 0.8 + (4.6 if show_titles else 0.0)}

    fig, axes = plt.subplots(1, n_cols, figsize=(1, 1), sharey=False)
    axes = [axes] if n_cols == 1 else axes.flatten()
    fig.set_layout_engine(None)
    lama_color = '#0072B2'

    for i, (ax, noise) in enumerate(zip(axes, plot_noises)):
        # Plot MSEs rounded to 2 dp (e.g. 0.006 counts as 0.01), so bars sit on the 0.01 ticks
        mses = [round(m, 2) for m in noise_to_mse[noise]]
        local_max_mse = max(mses)
        all_zero = local_max_mse <= 0.0
        local_max_mse = 1.0 if all_zero else local_max_mse * 1.05

        bins = np.linspace(0.0, local_max_mse, 7)
        ax.hist(mses, bins=bins, color=lama_color, alpha=0.55, edgecolor=lama_color, linewidth=2, rwidth=0.9)

        if show_titles:
            ax.set_title(f'TV {noise:g}', fontsize=FONT_SIZE + 25, loc='center', x=0.55)

        if show_xlabel and i == len(plot_noises) // 2:
            ax.set_xlabel('MSE', fontsize=FONT_SIZE + 30)

        if i == 0:
            ax.set_ylabel('# of Solutions', fontsize=FONT_SIZE - 10, y=0.4)

        ax.tick_params(axis='x', labelsize=FONT_SIZE - 10)
        ax.tick_params(axis='y', labelsize=FONT_SIZE - 10)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(format_y_axis))

        if all_zero:
            # Every reconstruction is exact: show a 0..1 axis instead of a degenerate one
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_xticklabels(['0', '0.5', '1'], fontsize=FONT_SIZE - 10)
        elif local_max_mse < 1.0:
            # Small (rounded) MSEs: ticks on multiples of 0.01 labelled to 2 dp, instead of 0.002, 0.004, ...
            n_hundredths = int(np.floor(local_max_mse / 0.01 + 1e-9))   # >= 1: the largest MSE is >= 0.01
            step = next(s for s in (1, 2, 5, 10, 20, 25, 50) if n_hundredths / s <= 4)   # at most 4 intervals
            ax.set_xticks(np.arange(0, n_hundredths + 1, step) * 0.01)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v, 2):g}"))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(format_y_axis))

        ax.grid(axis='y', linestyle='--', alpha=0.7)

    name_text = fig.text(0, 0, format_db_name(dataset), va='center', ha='center',
                         rotation='vertical', fontsize=FONT_SIZE + 5, fontweight='bold')
    super_text = fig.text(0, 0, f'{dist.capitalize()} Distribution', va='top', ha='center',
                          fontsize=FONT_SIZE + 40) if show_titles else None

    _fit_noise_layout(fig, n_cols, ax_w, ax_h, gap, margins, name_text, super_text)

    filename = f'histogram_{dataset}_{dist}_tv.pdf'
    plt.savefig(os.path.join(output_dir, filename), format='pdf')
    plt.close(fig)

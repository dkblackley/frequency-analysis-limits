import os
import matplotlib.pyplot as plt

from data_loader import (
    ensure_box_jsons,
    load_grid_mse_data,
    load_convex_mse_data,
    load_running_time_data,
    load_running_time_lines_data,
    with_own_grid_datasets,
)
from plot_boxplots_mse import plot_mse_boxplots
from plot_grid_mse import plot_grid_by_mse
from plot_convex_mse import plot_convex_mse
from plot_histograms import (
    ensure_histogram_jsons,
    plot_reconstruction_histograms_parallel,
    plot_lama_flat_distributions,
    plot_lama_noise_distributions,
)
from plot_falzon import plot_falzon_histograms
from plot_falzon_any import plot_falzon_any_histograms
from plot_falzon_guarantees import plot_falzon_guarantees
from plot_running_time import plot_running_time_bar
from plot_running_time_lines import plot_running_time_lines
from globals_vars import (
    FONT_SIZE_BIG_TITLE,
    FONT_SIZE_SUBTITLE,
    FONT_SIZE_LABEL,
    FONT_SIZE_LEGEND,
    FONT_SIZE_TICK,
    FIG_WIDTH,
    FIG_HEIGHT_SINGLE,
    AXES_LINEWIDTH,
    LINE_WIDTH,
    MARKER_SIZE,
)
from print_noise_table import (
    load_noise_data,
    print_noise_latex,
    save_noise_csv,
    load_noise_sweep_data,
    print_noise_sweep_latex,
    save_noise_sweep_csv,
)
from spatial_reconstructions import plot_3d_reconstruction, plot_spatial_reconstruction
from dump_3d_points import dump_3d_points

# ==========================================
# GLOBAL CONSTANTS & AESTHETICS
# ==========================================

COLORS = {
    'limits': '#0072B2',  # Blue (LAMa)
    'even_less': '#E69F00',  # Orange / Yellow
    'remin': '#009E73',  # Green
    'reminp': '#CC79A7',  # Purple (REMIN+)
    'falzon': '#D55E00',  # Vermilion (Falzon et al.)
}

MARKERS = {
    'limits': 's',
    'even_less': '*',
    'remin': 'o',
    'reminp': '^',
    'falzon': 'D',
}

LABELS = {
    'limits': 'LAMa',
    'even_less': 'Even Less',
    'remin': 'Remin',
    'reminp': 'Remin+',
    'falzon': 'Falzon',
}

METHOD_ORDER = ['limits', 'even_less', 'remin', 'reminp']


DEFAULT_GRID = "50x50"

# Score of the convex-hull and box plots: "mse" (distance of each record to its true position) or "pairwise"
# (data_loader.pairwise_mse: error of the distances BETWEEN records, so shifts, rotations and reflections cost
# nothing, a wrong scale does). The figure PDFs have the same name for both scores.
SCORE = "mse"
SCORE_LABEL = "MSE (log)"  # y-axis title of both plots, whatever SCORE is

# Orientation of LAMa's outputs in the convex-hull and box plots (data_loader.aligned_lama_space), uniform only: every
# run is re-oriented as a whole with the grid symmetry closest to LAMa's own run 1 at 1% of the queries (same dataset).
# No ground truth, but that run may itself be mirrored, and then all of them are. Where it does not exist, the first
# run there is at 1%, else the 5% run (a note is printed). Other modes per distribution: "truth" = closest to the TRUE
# database (an oracle, must be disclosed), a number = closest to all outputs at that query percent.
# {} = everything as saved.
LAMA_ALIGN = {"uniform": (1.0, 1)}


def setup_sleek_style():
    """Applies a modern, flat, and highly readable style to all matplotlib plots."""
    plt.rcParams.update({
        'font.size': FONT_SIZE_LABEL,
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'axes.titlesize': FONT_SIZE_SUBTITLE,
        'axes.labelsize': FONT_SIZE_LABEL,
        'xtick.labelsize': FONT_SIZE_TICK,
        'ytick.labelsize': FONT_SIZE_TICK,
        'legend.fontsize': FONT_SIZE_LEGEND,
        'figure.titlesize': FONT_SIZE_BIG_TITLE,
        'axes.linewidth': AXES_LINEWIDTH,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.autolayout': False,  # Disabled to allow manual global legend placement
        'grid.color': '#E5E5E5',
        'grid.linestyle': '--',
        'grid.alpha': 0.7,
        'grid.linewidth': 0.5,
        'figure.figsize': (FIG_WIDTH, FIG_HEIGHT_SINGLE),
        'axes.titlepad': 4,
        'axes.labelpad': 2.5,
        'xtick.major.size': 2.5,
        'xtick.major.width': AXES_LINEWIDTH,
        'xtick.major.pad': 2,
        'ytick.major.size': 2.5,
        'ytick.major.width': AXES_LINEWIDTH,
        'ytick.major.pad': 2,
        'lines.linewidth': LINE_WIDTH,
        'lines.markersize': MARKER_SIZE,
        'patch.linewidth': 0.6,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })


if __name__ == "__main__":
    setup_sleek_style()

    BASE_DIR = "../databases"
    OUTPUT_DIR = "plots"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    datasets = ["busstop", "shopparis", "cali", "drink", "highway", "spitz"]
    # datasets = [ "spitz", "shopparis"]
    methods = ["even_less", "remin", "limits"]
    grid_meth = methods + ["reminp"]
    distributions = ["uniform", "gaussian", "beta"]
    grid_sizes = [(n, f"{n}x{n}") for n in range(20, 51, 10)]
    query_percents_50 = (1.0, 2.0, 5.0)

    # # ---------------------------------------------------------
    # # 1. Grid Size vs MSE Plots
    # # ---------------------------------------------------------
    # print("Loading nested data for Grid Size vs MSE...")
    # grid_data = load_grid_mse_data(BASE_DIR, datasets, grid_meth, distributions, grid_sizes)
    #
    # print("Generating Grid vs MSE plots...")
    # for db in datasets:
    #     # Pass the whole list of distributions instead of iterating one by one
    #     plot_grid_by_mse(grid_data, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, MARKERS, LABELS)

    # # ---------------------------------------------------------
    # # 2. Query Percent vs MSE (Convex Hulls), DEFAULT_GRID (50x50; 50x50_pad10 = the 70x70 padded grid), score = SCORE
    # # LAMa: databases/<DEFAULT_GRID>/<db>/limits (merged runs); Even Less / Remin: databases/<DEFAULT_GRID>/<db>/{even_less,remin}.
    # # (The paper's original figure used 15x15: grid="15x15", limits_grid="15x15_average",
    # #  query_percents=(10.0, 20.0, 30.0), ylim=(-2, 85), yticks=(0, 40, 80), metrics=("centroid", "diameter") at the time; diameter is no longer plotted.)
    # # y-axis keys: N_YTICKS / Y_TICKS / Y_TICKS_BY_DATASET at the top of plot_convex_mse.py.
    # # Lines: centroid (solid), smallest-enclosing-ball centre (dotted).
    # # ---------------------------------------------------------
    # # nh (New Hampshire, 3D, 16x16x14) is added once its LAMa runs exist for all of these; until then it is skipped.
    # REBUILD_CONVEX = False  # reuses binary .npz caches in ../figures/convex/; changes or new source files auto-rebuild
    # sampled_datasets = with_own_grid_datasets(BASE_DIR, datasets, distributions, query_percents_50)
    # print(f"Loading nested data for Convex Hull metrics ({DEFAULT_GRID})...")
    # convex_50 = load_convex_mse_data(BASE_DIR, sampled_datasets, methods, distributions,
    #                                  grid=DEFAULT_GRID, limits_grid=DEFAULT_GRID, query_percents=query_percents_50,
    #                                  score=SCORE, lama_align=LAMA_ALIGN, rebuild=REBUILD_CONVEX)
    # print(f"Generating Convex Hull Query % vs MSE plots ({DEFAULT_GRID})...")
    # for db in sampled_datasets:
    #     plot_convex_mse(convex_50, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, MARKERS, LABELS,
    #                     grid_tag=f"_{DEFAULT_GRID}", xticks=query_percents_50, xscale="category", score=SCORE)

    # # BOX PLOTS (DEFAULT_GRID, score = SCORE): MSE / pairwise MSE of every database in each method's reconstruction space.
    # # LAMa = its output DBs, uniform re-oriented as LAMA_ALIGN says (to LAMa's 1% run 1), others as saved;
    # # Even Less / Remin = data_loader.BASELINE_SPACE (default "grid_extended": BASELINE_SAMPLES = 1000 placements,
    # # scales 0.1-2.5 x the grid, shifted right / up only, kept if at least one record is on the grid; no truth).
    # # Binary .npz caches are stored under ../figures/box/ (and parsed LAMa arrays under ../figures/lama_cache/);
    # # parameter changes or updated source files auto-rebuild.
    # # nh (New Hampshire, 3D, 16x16x14) is added once its LAMa runs exist for all of these; until then it is skipped.
    # REBUILD_BOX = False
    # sampled_datasets = with_own_grid_datasets(BASE_DIR, datasets, distributions, query_percents_50)
    # print(f"Generating Box Plots ({DEFAULT_GRID})...")
    # box_paths = ensure_box_jsons(BASE_DIR, sampled_datasets, distributions, methods, query_percents_50,
    #                              grid=DEFAULT_GRID, score=SCORE, lama_align=LAMA_ALIGN, rebuild=REBUILD_BOX)
    # for db in sampled_datasets:
    #     box_json_path = box_paths[db]
    #
    #     # plot_mse_boxplots(box_json_path, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS,
    #     #                   queries=query_percents_50, tag=f"_{DEFAULT_GRID}_low", y_ticks_log=(0, 10, 1000, 100000))
    #
    #     plot_mse_boxplots(box_json_path, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS,
    #                       queries=query_percents_50, tag=f"_{DEFAULT_GRID}",
    #                       ylabel=SCORE_LABEL,
    #                       # pairwise: plot_boxplots_mse.Y_TICKS_LOG (log 1-10K);
    #                       # mse: log 1-10K, MSEs below 1 drawn at 1 (grid_extended whiskers reach ~11.1K; the axis ends at ~15.8K)
    #                       y_ticks_log="default" if SCORE == "pairwise" else (1, 10, 100, 1000, 10000))
    #
    #     # # Two figures per database: low (1/2/3/5%) and high (10/20/30%) query percents
    #     # for part, queries in (("low", (1.0, 3.0, 5.0)), ("high", (10.0, 20.0, 30.0))):
    #     #     plot_mse_boxplots(box_json_path, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS,
    #     #                       queries=queries, tag=f"_{DEFAULT_GRID}_{part}")

    # # HISTOGRAMS
    # # 50x50, 100% queries: LAMa = its perfect-setting output DBs; Even Less / Remin / Remin+ = EVERY
    # # distinct placement in the grid_extended space (2 flips x 8 rotations x 25 scales x n*n shifts right / up, >= 1
    # # record on the grid, deduplicated; plot_histograms.HIST_SPACE).
    # # Set HIST_PAD = 10 to place 50x50 baseline embeddings in a 70x70 padded grid (true shifted by +pad);
    # # padded JSONs are cached separately as mse_histogram_<db>_<dist>_pad<pad>.json.
    # # Re-uses binary .npz MSE sidecars next to each .json; _meta changes or missing methods auto-rebuild.
    # REBUILD_HIST = False
    # HIST_PAD = 0
    # hist_datasets = datasets + ['nh']  # New Hampshire (3D, 16x16x14): LAMa only, the other panels say N/A
    # hist_methods = ['limits', 'even_less', 'remin']
    # # pad=10 baseline scale (LAMa auto-scales 0..max with the same # of bars and ticks):
    # #   x_ticks=(0, 800, 1600, 2400, 3200) -> 4 bars of width 800, ticks right on bar edges
    # #   x_ticks=(0, 1000, 2000, 3000), n_bins=4 -> 4 bars of width 750 with 0/1K/2K/3K ticks
    # print("Generating Histogram Plots...")
    # hist_paths = ensure_histogram_jsons(BASE_DIR, hist_datasets, distributions, hist_methods, LABELS,
    #                                     grid="50x50", query_pct=100.0, rebuild=REBUILD_HIST, pad=HIST_PAD)
    # # One process per figure (each parses a ~60 MB JSON); x axes: plot_reconstruction_histograms x_ticks="auto"
    # plot_reconstruction_histograms_parallel(hist_paths, hist_datasets, distributions, OUTPUT_DIR, hist_methods, COLORS,
    #                                         LABELS, panel_gap=0.6)


    # # ---------------------------------------------------------
    # # Noisy query distribution (--dist-noise) table
    # # ---------------------------------------------------------
    # print("Generating noisy-distribution tables...")
    # noise = 0.01
    # noise_data = load_noise_data(BASE_DIR, datasets, distributions, noise=noise, grid="15x15")
    # print_noise_latex(noise_data, datasets, distributions, noise=noise, metric="centroid")
    # print_noise_latex(noise_data, datasets, distributions, noise=noise, metric="diameter")
    # # save_noise_csv(noise_data, OUTPUT_DIR, noise=noise)
    #
    # # 100% of queries, distribution noise 1% / 2% / 3% (TV), eps = exact largest error
    # sweep_noises = (0.01, 0.02, 0.03, 0.04, 0.05)
    # sweep_data = load_noise_sweep_data(BASE_DIR, datasets, distributions, noises=sweep_noises, grid="15x15")
    # print_noise_sweep_latex(sweep_data, datasets, distributions, noises=sweep_noises)
    # save_noise_sweep_csv(sweep_data, OUTPUT_DIR, noises=sweep_noises)

    # # ---------------------------------------------------------
    # # LAMa Flat Distribution Histograms
    # # ---------------------------------------------------------
    # print("Generating LAMa Flat Distribution Plots...")
    # for db in datasets:
    #     # flat / perfect (p = 1) runs live in 50x50_pad10, not DEFAULT_GRID (see run_me.sh, commit a791842)
    #     plot_lama_flat_distributions(BASE_DIR, db, OUTPUT_DIR, grid="50x50_pad10")

    # # ---------------------------------------------------------
    # # LAMa TV-noise Histograms (50x50, falling back to 50x50_pad10; 5% and 30% queries): one row per dataset,
    # # one column per TV distance. Uniform runs with < 8 output DBs are shown as their 8-symmetry space.
    # # ---------------------------------------------------------
    # print("Generating LAMa TV-noise Histogram Plots...")
    # # One figure per distribution, one row per dataset; Spitz on top (TV titles), Paris at the bottom (x label)
    # # Written to OUTPUT_DIR/histogram_<db>_<dist>_p<pct>_tv.pdf
    # tv_rows = ["spitz", "busstop", "cali", "drink", "highway", "shopparis"]
    # for tv_pct in (0.05, 0.3):   # files histogram_<db>_<dist>_p<pct>_tv.pdf
    #     for noise_dist in ["uniform", "gaussian", "beta"]:
    #         for db in tv_rows:
    #             plot_lama_noise_distributions(BASE_DIR, db, OUTPUT_DIR, dist=noise_dist, noises=(0.01, 0.03, 0.05),
    #                                           grid=("50x50", "50x50_pad10"), query_pct=tv_pct,
    #                                           show_titles=(db == tv_rows[0]), show_xlabel=(db == tv_rows[-1]))

    # # ---------------------------------------------------------
    # # Falzon et al. Histograms (50x50, 100% queries)
    # # ---------------------------------------------------------
    # falzon_grid = (49, 49)
    # for db in datasets:
    #     paths = {
    #         d: (
    #             f"../figures/histogram_mse_sol_num/mse_histogram_{db}_{d}.json",
    #             f"{BASE_DIR}/50x50/{db}/limits/{db}_{d}_e0_d0.9_reconstruction.json",
    #         )
    #         for d in distributions
    #     }
    #     plot_falzon_histograms(paths, falzon_grid, db, OUTPUT_DIR, COLORS, LABELS)
    #     plot_falzon_any_histograms(paths, falzon_grid, db, OUTPUT_DIR, COLORS, LABELS)
    # for d in distributions:
    #     gpaths = {
    #         db: (
    #             f"../figures/histogram_mse_sol_num/mse_histogram_{db}_{d}.json",
    #             f"{BASE_DIR}/50x50/{db}/limits/{db}_{d}_e0_d0.9_reconstruction.json",
    #         )
    #         for db in datasets
    #     }
    #     plot_falzon_guarantees(gpaths, falzon_grid, d, OUTPUT_DIR, COLORS, LABELS)

    # # ---------------------------------------------------------
    # # Running Time Bar & Line Plots
    # # ---------------------------------------------------------
    # time_data = load_running_time_data(BASE_DIR, datasets, methods, distributions, grid=DEFAULT_GRID)
    # for db in datasets:
    #     plot_running_time_bar(time_data, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS)
    # time_lines = load_running_time_lines_data(BASE_DIR, datasets, methods, distributions,
    #                                           grid=DEFAULT_GRID, limits_grid=DEFAULT_GRID)
    # for db in datasets:
    #     plot_running_time_lines(time_lines, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, MARKERS, LABELS)

    # print("Generating 2D Spatial Reconstruction Plots...")
    # for db in datasets:
    #     # Assuming you ran the 50x50 grids in Rust, updating the path accordingly
    #     grid_size = 50
    #     json_path = f"../figures/{grid_size}x{grid_size}_recon/{db}_uniform_spatial_data.json"
    #
    #     plot_spatial_reconstruction(
    #         json_path=json_path,
    #         dataset=db,
    #         dist="uniform",
    #         output_dir=OUTPUT_DIR,
    #         method_order=METHOD_ORDER,
    #         colors=COLORS,
    #         labels=LABELS)


    # ---------------------------------------------------------
    # 3D Spatial Reconstruction Plots
    # ---------------------------------------------------------
    print("Generating 3D Spatial Reconstruction Plots...")
    points_json = dump_3d_points(
        recon="../databases/16x16x14/nh/limits/nh_gaussian_p0.01_reconstruction.json",
        out="../figures/3d_recon/points_dump.json",
        points="centroid",  # best | centroid | diameter | ball | lowest-cost
    )
    plot_3d_reconstruction(points_json, OUTPUT_DIR)

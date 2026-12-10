import os
import json
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

import plot_grid_mse
from data_loader import build_box_data, load_grid_mse_data, load_convex_mse_data, load_running_time_data, load_running_time_lines_data, \
    load_limits_samples_mse
from plot_boxplots_mse import plot_mse_boxplots
from plot_grid_mse import plot_grid_by_mse
from plot_convex_mse import plot_convex_mse
from plot_histograms import plot_reconstruction_histograms, plot_lama_flat_distributions, plot_lama_noise_distributions
from plot_falzon import plot_falzon_histograms
from plot_falzon_any import plot_falzon_any_histograms
from plot_falzon_guarantees import plot_falzon_guarantees
from plot_running_time import plot_running_time_bar
from plot_running_time_lines import plot_running_time_lines
from globals_vars import FONT_SIZE
from plot_limits_samples import print_limits_samples_latex

from print_time_per_recon_table import print_time_per_recon_latex
from print_noise_table import load_noise_data, print_noise_latex, save_noise_csv, \
    load_noise_sweep_data, print_noise_sweep_latex, save_noise_sweep_csv
from plot_limits_time_per_recon import plot_limits_time_per_recon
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

DIST_COLORS = {
    'uniform': '#56B4E9',  # Sky Blue
    'gaussian': '#E69F00',  # Orange
    'beta': '#009E73',  # Bluish Green
}

DIST_MARKERS = {
    'uniform': 'o',
    'gaussian': 's',
    'beta': '^',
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


def _write_box_json(base_dir, db, distributions, methods, query_percents):
    """Worker for the box-plot loop: build one dataset's box data and write it; returns the JSON path."""
    path = f"../figures/box/{db}_50x50_mse_distribution_boxplot.json"
    data = build_box_data(base_dir, db, distributions, methods, query_percents)
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def setup_sleek_style():
    """Applies a modern, flat, and highly readable style to all matplotlib plots."""
    plt.rcParams.update({
        'font.size': FONT_SIZE,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'serif'],
        'axes.titlesize': FONT_SIZE + 5,
        'axes.labelsize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE - 8,
        'ytick.labelsize': FONT_SIZE - 8,
        'legend.fontsize': FONT_SIZE - 12,
        'axes.linewidth': 2.0,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.autolayout': False,  # Disabled to allow manual global legend placement
        'grid.color': '#E5E5E5',
        'grid.linestyle': '--',
        'grid.alpha': 0.7,
        'figure.figsize': (17, 11),
        'axes.titlepad': 50,
        'axes.labelpad': 10,
        'lines.linewidth': 8.0,
        'lines.markersize': 30,
    })


if __name__ == "__main__":
    setup_sleek_style()

    BASE_DIR = "../databases"
    OUTPUT_DIR = "plots"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_grid_mse.FONT_SIZE = FONT_SIZE

    datasets = ["busstop", "shopparis", "cali", "drink", "highway", "spitz"]
    # datasets = [ "spitz"]
    methods = ["even_less", "remin", "limits"]
    grid_meth = methods + ["reminp"]
    distributions = ["uniform", "gaussian", "beta"]
    grid_sizes = [(n, f"{n}x{n}") for n in range(20, 51, 10)]
    # query_percents_50 = (1.0, 2.0, 5.0, 10.0, 20.0, 30.0)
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

    # ---------------------------------------------------------
    # 2. Query Percent vs MSE (Convex Hulls), 50x50 grid
    # LAMa: databases/50x50/<db>/limits (merged runs); Even Less / Remin: databases/50x50/<db>/{even_less,remin}.
    # (The paper's original figure used 15x15: grid="15x15", limits_grid="15x15_average",
    #  query_percents=(10.0, 20.0, 30.0), ylim=(-2, 85), yticks=(0, 40, 80), metrics=("centroid", "diameter").)
    # y-axis keys: N_YTICKS / Y_TICKS / Y_TICKS_BY_DATASET at the top of plot_convex_mse.py.
    # Lines: centroid (solid), diameter midpoint (dashed), smallest-enclosing-ball centre (dotted).
    # ---------------------------------------------------------
    print("Loading nested data for Convex Hull metrics (50x50)...")
    convex_50 = load_convex_mse_data(BASE_DIR, datasets, methods, distributions,
                                     grid="50x50", limits_grid="50x50", query_percents=query_percents_50)
    print("Generating Convex Hull Query % vs MSE plots (50x50)...")
    for db in datasets:
        plot_convex_mse(convex_50, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, MARKERS, LABELS,
                        grid_tag="_50x50", xticks=query_percents_50, xscale="category")

    # BOX PLOTS (50x50): MSE of every database in each method's reconstruction space.
    # LAMa = its output DBs as saved (orientation picked by Rust from leakage; data_loader ORIENTATION note);
    # Even Less / Remin = fit_placement_space (1000 placements, scale = largest that fits, no truth). JSON rebuilt each run.
    # print("Generating Box Plots...")
    # os.makedirs("../figures/box", exist_ok=True)
    # # One worker process per dataset builds + writes its JSON (CPU-bound Python: processes, not threads,
    # # because of the GIL). Plotting stays in this process (matplotlib is not safe to share).
    # with ProcessPoolExecutor(max_workers=len(datasets)) as pool:
    #     futures = {pool.submit(_write_box_json, BASE_DIR, db, distributions, methods, query_percents_50): db
    #                for db in datasets}
    #     box_paths = {}
    #     for fut in tqdm(as_completed(futures), total=len(futures)):
    #         box_paths[futures[fut]] = fut.result()
    # for db in datasets:
    #     box_json_path = box_paths[db]
    #     # Two figures per database: low (1/2/5%) and high (10/20/30%) query percents
    #     # for part, queries in (("low", (1.0, 2.0, 5.0)), ("high", (10.0, 20.0, 30.0))):
    #     #     plot_mse_boxplots(box_json_path, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS,
    #     #                       queries=queries, tag=f"_50x50_{part}")
    #
    #     plot_mse_boxplots(box_json_path, db, distributions, OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS,
    #                       queries=(1.0, 2.0, 5.0), tag=f"_50x50_low")

    # # HISTOGRAMS
    # print("Generating Histogram Plots...")
    # for db in datasets:
    #     # for dist in distributions:
    #     #     hist_json_path = f"../figures/histogram_mse_sol_num/mse_histogram_{db}_{dist}.json"
    #     #     plot_reconstruction_histograms(hist_json_path, db, dist, OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS)
    #
    #     hist_json_path = f"../figures/histogram_mse_sol_num/mse_histogram_{db}_uniform.json"
    #     plot_reconstruction_histograms(hist_json_path, db, "uniform", OUTPUT_DIR, METHOD_ORDER, COLORS, LABELS)


    # # ---------------------------------------------------------
    # # LAMa vs Falzon et al. Histograms (same data as the histograms above)
    # # ---------------------------------------------------------
    # print("Generating LAMa vs Falzon et al. Histogram Plots...")
    # falzon_grid = 50
    # falzon_dists = ["gaussian", "beta", "uniform"]  # left to right
    # # True: LAMa per distribution + one Falzon "Any Dist." column (plot_falzon_any.py)
    # # False: a LAMa/Falzon pair per distribution (plot_falzon.py)
    # falzon_any_dist = False
    # plot_falzon_row = plot_falzon_any_histograms if falzon_any_dist else plot_falzon_histograms
    # for db in datasets:
    #     paths = {dist: (f"../figures/histogram_mse_sol_num/mse_histogram_{db}_{dist}.json",
    #                     f"{BASE_DIR}/{falzon_grid}x{falzon_grid}/{db}/limits/{db}_{dist}_e0_d0.9_reconstruction.json")
    #              for dist in falzon_dists}
    #     # Spitz is the top row, so it carries the method/distribution titles, and Paris is the
    #     # bottom row, so it carries the x-axis label
    #     plot_falzon_row(paths, (falzon_grid, falzon_grid), db, OUTPUT_DIR, COLORS, LABELS,
    #                     show_header=(db == "spitz"), show_xlabel=(db == "shopparis"))

    # ---------------------------------------------------------
    # LAMa vs Falzon et al., With / Without Guarantees (one figure per distribution)
    # ---------------------------------------------------------
    # print("Generating LAMa vs Falzon et al. With/Without Guarantees Plots...")
    # falzon_grid = 50
    # # Rows top to bottom: Spitz on top (carries the titles), Paris at the bottom (x-axis label)
    # guarantee_rows = ["spitz", "busstop", "cali", "drink", "highway", "shopparis"]
    # for dist in ["gaussian", "beta", "uniform"]:
    #     paths = {db: (f"../figures/histogram_mse_sol_num/mse_histogram_{db}_{dist}.json",
    #                   f"{BASE_DIR}/{falzon_grid}x{falzon_grid}/{db}/limits/{db}_{dist}_e0_d0.9_reconstruction.json")
    #              for db in guarantee_rows}
    #     plot_falzon_guarantees(paths, (falzon_grid, falzon_grid), dist, OUTPUT_DIR, COLORS, LABELS)

    # # ---------------------------------------------------------
    # # Noisy query distribution (--dist-noise) table
    # # ---------------------------------------------------------
    # print("Generating noisy-distribution tables...")
    # noise = 0.01
    # noise_data = load_noise_data(BASE_DIR, datasets, distributions, noise=noise, grid="15x15")
    # print_noise_latex(noise_data, datasets, distributions, noise=noise, metric="centroid")
    # print_noise_latex(noise_data, datasets, distributions, noise=noise, metric="diameter")
    # save_noise_csv(noise_data, OUTPUT_DIR, noise=noise)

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
    #     plot_lama_flat_distributions(BASE_DIR, db, OUTPUT_DIR)

    # # ---------------------------------------------------------
    # # LAMa TV-noise Histograms (15x15, 100% queries): one row per dataset, one column per TV distance
    # # ---------------------------------------------------------
    # print("Generating LAMa TV-noise Histogram Plots...")
    # # One figure per distribution, one row per dataset; Spitz on top (TV titles), Paris at the bottom (x label)
    # # Written to OUTPUT_DIR/tv_noise_hist/histogram_<db>_<dist>_tv.pdf
    # tv_rows = ["spitz", "busstop", "cali", "drink", "highway", "shopparis"]
    # for noise_dist in ["uniform", "gaussian", "beta"]:
    #     for db in tv_rows:
    #         plot_lama_noise_distributions(BASE_DIR, db, OUTPUT_DIR, dist=noise_dist, noises=(0.01, 0.03, 0.05),
    #                                       show_header=(db == tv_rows[0]), show_xlabel=(db == tv_rows[-1]))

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
    #         labels=LABELS
    #     )

    # # ---------------------------------------------------------
    # # 3D Spatial Reconstruction Plots
    # # ---------------------------------------------------------
    # print("Generating 3D Spatial Reconstruction Plots...")
    # points_json = dump_3d_points(
    #     recon="../databases/16x16x14/nh/limits/nh_gaussian_p0.3_reconstruction.json",
    #     out="../figures/3d_recon/points_dump.json",
    #     points="centroid",  # best | centroid | diameter | lowest-cost
    # )
    # plot_3d_reconstruction(points_json, OUTPUT_DIR)

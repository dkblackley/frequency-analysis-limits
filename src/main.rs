use clap::Parser;
use frequency_analysis_limits::plotting::post::export_to_geo_and_align;
use frequency_analysis_limits::LAMA::{lama_attack, AttackOutcome, SampledSearch};
use log::{debug, error, info};

// Helps rayon when calling malloc
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug, Clone)]
#[command(version, about, long_about = None)]
pub struct Args {
    /// The path to the directory with files you want to load
    #[arg(short, long)]
    dir_path: String,
    /// If you want to save/checkpoint progress
    #[arg(short, long)]
    save: bool,

    /// Load checkpoints
    #[arg(short, long)]
    load: bool,

    /// Skip the LAMA attack (e.g. to only run --post)
    #[arg(long)]
    skip_lama: bool,

    /// The identifier for the specific function to load the file
    #[arg(short, long)]
    name: String,

    // The identifier for the specific function to load the file
    #[arg(long)]
    t: u64,

    #[arg(long, default_value = "5")]
    dim: usize,

    #[arg(long, default_value = "0")]
    padding: i64,

    #[arg(long, default_value = "uniform")]
    dist: String,

    #[arg(long)]
    post: bool,

    #[arg(long, default_value = "1.0")]
    query_percent: f64,

    /// How far (total variation distance) the true query distribution is from --dist.
    /// The attacker only knows --dist. With --query-percent 1.0 the attacker knows the resulting error
    /// bound and uses it as epsilon; with --query-percent < 1 the noise is unknown and epsilon is the
    /// VC bound only (the realistic case)
    #[arg(long, default_value = "0.0")]
    dist_noise: f64,

    /// Sampled setting (--query-percent < 1): number of independent LNS restarts
    #[arg(long, default_value = "64")]
    lns_restarts: usize,

    /// Sampled setting: wall-clock budget for the LNS in hours (0 = no limit). When it runs out the
    /// restarts stop and the best databases so far are written, instead of the job hitting its time limit
    #[arg(long, default_value = "0.0")]
    lns_hours: f64,

    /// Sampled setting: max rows kept for a pair whose two records are both re-solved in one LNS step
    #[arg(long, default_value = "1000")]
    lns_max_rows: usize,

    /// Sampled setting: how many distinct databases (all pairs within epsilon) to output, lowest error first
    #[arg(long, default_value = "1000")]
    lns_outputs: usize,

    /// Sampled setting with --lns-hours: a restart still outside epsilon is abandoned (and a new one
    /// started) after this many LNS steps without improving. Restarts that become consistent never are
    #[arg(long, default_value = "5000")]
    lns_stall_steps: usize,

    /// Sampled setting: a restart at most this many pairs outside epsilon gets 4x --lns-stall-steps
    #[arg(long, default_value = "20")]
    lns_near_pairs: i64,

    /// Sampled setting: if Pumpkin finds no t = 1 start, rerun the whole pipeline (new query sample)
    /// up to this many times in total. Later runs get what is left of --lns-hours
    #[arg(long, default_value = "10")]
    max_pipeline_attempts: usize,

    /// Sampled setting: seconds Pumpkin gets to find the t = 1 start (an all-different database from the
    /// t = 1 tables) before the pipeline is restarted. Dense datasets (highway) need more than 60
    #[arg(long, default_value = "60")]
    start_secs: f64,

    /// Sampled setting: how many all-different-only t = 1 start solves run in parallel (Pumpkin is
    /// single-threaded; each solve is its own Pumpkin model with its own seed, the first start found
    /// wins). 0 = as many as fit: min(threads, (memory limit x 0.85 - memory in use) / (1.5 x the
    /// measured size of one model)). A watchdog stops the newest solve when memory passes 92% of the limit
    #[arg(long, default_value = "0")]
    start_solves: usize,

    /// Sampled setting: memory limit (GB) used to size --start-solves 0. 0 = read the job's cgroup limit
    /// (what slurm granted); if that cannot be read, one solve only
    #[arg(long, default_value = "0")]
    start_mem_gb: f64,

    /// Perfect setting (--query-percent 1.0), t = 2: check pair constraints on demand with a Pumpkin
    /// propagator instead of building the pair tables. Same databases (test
    /// perfect_lazy_pairs_match_tables), far less memory; use it when the table path runs out of memory
    #[arg(long)]
    lazy_pairs: bool,

    /// Sampled setting: do NOT replace each output database by its best-scoring grid image (mirror image /
    /// rotation) under LAMa's own objective. That step uses only the leakage; default on
    #[arg(long)]
    no_symmetry_pick: bool,

    /// Sampled setting: seconds the symmetry pick may take after the LNS deadline (half polishing the
    /// 8 orientations of the best output in parallel, half collecting outputs around the winner)
    #[arg(long, default_value = "600")]
    symmetry_secs: f64,

    /// Sampled setting: never write an inconsistent output. If the pair LNS ends without a fully
    /// consistent database, nothing is written and the whole pipeline is rerun (new query sample) while
    /// --lns-hours has time left; if none does, the process exits with code 3 (slurm: FAILED), so
    /// run_me.sh resubmits. run_me.sh passes it for 2D runs; high-dim runs still write inconsistent output
    #[arg(long)]
    require_consistent: bool,

    /// Perfect setting (--query-percent 1.0): optional cap on total enumerated databases (0 = unlimited).
    /// When set, root placements are deterministically shuffled and sampled evenly across roots so
    /// huge reconstruction spaces (e.g. sparse datasets under flat queries) stay bounded in disk/time
    /// while smaller exact spaces are still enumerated completely.
    #[arg(long, default_value = "0")]
    max_solutions: usize,

    /// Sampled setting: once at least one consistent DB is found, stop LNS early if no new distinct
    /// consistent DB is added to the pool for this many seconds (0 = disabled).
    #[arg(long, default_value = "120")]
    lns_pool_stall_secs: f64,

    /// Sampled setting: once at least one consistent DB is found, stop LNS early if this many
    /// consecutive consistent restarts add 0 new distinct DBs (0 = disabled).
    #[arg(long, default_value = "8")]
    lns_pool_stall_restarts: usize,

    /// Sampled setting: every this many LNS steps, a still-inconsistent restart well behind the best
    /// restart (more than 1.1 x its pairs outside epsilon + 2) continues from a copy of it; every 4th
    /// restart never copies. 0 = off (restarts search alone, as before 2026-12-25)
    #[arg(long, default_value = "100")]
    lns_elite_every: usize,

    /// Sampled setting: top up each LNS step's freed records with records in a pair outside epsilon with
    /// the freed violated pair, instead of random records (the default). Hurt on the tight 2D datasets
    /// (restarts stuck a few pairs short), helped on a 3D grid with many free cells
    #[arg(long)]
    lns_related_fill: bool,

    /// Sampled setting: run OR-Tools CP-SAT sparse-backbone 2-step optimize-then-enumerate (up to
    /// --lns-outputs globally consistent DBs), falling back to Pumpkin LNS if OR-Tools finds none or
    /// exceeds memory. Needs a binary built with `--features ortools` (ORTOOLS_PREFIX).
    #[arg(long)]
    ortools_start: bool,

    /// Sampled setting, --ortools-start: disable Bernstein variance-scaled caps and use flat
    /// `--ortools-levels` (f * eps) instead. Bernstein is ON by default.
    #[arg(long)]
    no_ortools_bernstein: bool,

    /// Sampled setting, --ortools-start (Bernstein on): z-score ladder tried in ascending order
    #[arg(long, value_delimiter = ',', default_value = "1.5,2,2.5,3,3.5,4,5,7,inf")]
    ortools_z_levels: Vec<f64>,

    /// Sampled setting, --ortools-start (--no-ortools-bernstein): flat tightness levels f, tried in order
    #[arg(long, value_delimiter = ',', default_value = "0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.65,0.8,1")]
    ortools_levels: Vec<f64>,

    /// Sampled setting, --ortools-start: sparse backbone degree K (MWST union top-K pairs per record)
    #[arg(long, default_value = "8")]
    ortools_backbone_k: usize,

    /// Sampled setting, --ortools-start: seconds for all levels together (one level gets at most 300)
    #[arg(long, default_value = "900")]
    ortools_secs: f64,

    /// Sampled setting, --ortools-start: 2-step optimize budget in seconds before enumerating
    /// near-optimal DBs (automatically falls back to feasibility enumeration if 3-col cost tables
    /// exceed memory; 0 = skip opt)
    #[arg(long, default_value = "120")]
    ortools_opt_secs: f64,

    /// Sampled setting, --ortools-start: enumerate DBs with rounded cost <= ceil(margin * opt_val)
    #[arg(long, default_value = "1.15")]
    ortools_opt_margin: f64,
}

/// Strip a trailing `_run<digits>` suffix if present, returning `(base, Some("_run<digits>"))`.
fn split_run_suffix(name: &str) -> (&str, Option<&str>) {
    if let Some(idx) = name.rfind("_run") {
        let digits = &name[idx + 4..];
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            return (&name[..idx], Some(&name[idx..]));
        }
    }
    (name, None)
}

/// When `--padding > 0` for a 2D dataset or 3D `nh`, ensure `<base>_pad<P>/<name>/<name>.json` exists:
/// if missing, load the unpadded dataset (e.g. `50x50/<name>/<name>.json` or `16x16x14/nh/nh.json`),
/// shift every point by `+P` on each axis so it sits centered inside the padded grid, and atomically
/// write it to `<base>_pad<P>/<name>/<name>.json`. Subsequent runs load the existing padded file directly.
/// Returns the effective `dir_path` to use (preserving any `_run<k>` suffix).
fn ensure_padded_dataset(dir_path: &str, name: &str, padding: i64) -> String {
    if padding <= 0 || name == "grid" {
        return dir_path.to_string();
    }

    use std::fs;
    use std::path::Path;

    let trimmed = dir_path.trim_end_matches('/');
    let p = Path::new(trimmed);
    let parent = p.parent().unwrap_or_else(|| Path::new("."));
    let grid = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let (grid_no_run, run_suffix) = split_run_suffix(grid);
    let pad_tag = format!("_pad{padding}");

    let (effective_dir, base_padded_dir, unpadded_dir) = if let Some(unpadded_grid) =
        grid_no_run.strip_suffix(&pad_tag)
    {
        (
            p.to_path_buf(),
            parent.join(grid_no_run),
            parent.join(unpadded_grid),
        )
    } else {
        let padded_grid = format!("{grid_no_run}{pad_tag}");
        let base_padded = parent.join(&padded_grid);
        let eff = match run_suffix {
            Some(rs) => parent.join(format!("{padded_grid}{rs}")),
            None => base_padded.clone(),
        };
        (eff, base_padded, parent.join(grid_no_run))
    };

    let padded_file = base_padded_dir.join(name).join(format!("{name}.json"));
    if padded_file.exists() {
        debug!("Using existing padded dataset {}", padded_file.display());
    } else {
        let primary_src = unpadded_dir.join(name).join(format!("{name}.json"));
        let fallback_grid = if name == "nh" { "16x16x14" } else { "50x50" };
        let fallback_src = parent
            .join(fallback_grid)
            .join(name)
            .join(format!("{name}.json"));
        let src_file = if primary_src.exists() {
            primary_src
        } else if fallback_src.exists() {
            fallback_src
        } else {
            panic!(
                "Padded dataset {} does not exist and no unpadded source found at {} or {}",
                padded_file.display(),
                primary_src.display(),
                fallback_src.display()
            );
        };

        let raw = fs::read_to_string(&src_file).unwrap_or_else(|e| {
            panic!(
                "Failed to read unpadded dataset {}: {e}",
                src_file.display()
            )
        });
        if let Some(dir) = padded_file.parent() {
            fs::create_dir_all(dir).expect("Failed to create padded dataset directory");
        }
        let tmp_file = padded_file.with_extension(format!("json.tmp.{}", std::process::id()));
        let f = fs::File::create(&tmp_file).expect("Failed to create temp padded dataset file");
        let n_points = if name == "nh" {
            let coords: Vec<[f64; 3]> = serde_json::from_str(&raw).unwrap_or_else(|e| {
                panic!(
                    "Failed to parse unpadded 3D dataset {}: {e}",
                    src_file.display()
                )
            });
            let shifted: Vec<[i64; 3]> = coords
                .into_iter()
                .map(|[x, y, z]| {
                    [
                        (x.round() as i64) + padding,
                        (y.round() as i64) + padding,
                        (z.round() as i64) + padding,
                    ]
                })
                .collect();
            let count = shifted.len();
            serde_json::to_writer_pretty(f, &shifted).expect("Failed to write padded dataset JSON");
            count
        } else {
            let coords: Vec<[u64; 2]> = serde_json::from_str(&raw).unwrap_or_else(|e| {
                panic!(
                    "Failed to parse unpadded dataset {}: {e}",
                    src_file.display()
                )
            });
            let pad_u = padding as u64;
            let shifted: Vec<[u64; 2]> = coords
                .into_iter()
                .map(|[x, y]| [x + pad_u, y + pad_u])
                .collect();
            let count = shifted.len();
            serde_json::to_writer_pretty(f, &shifted).expect("Failed to write padded dataset JSON");
            count
        };
        fs::rename(&tmp_file, &padded_file).expect("Failed to finalize padded dataset JSON");
        info!(
            "Created padded dataset {} from {} (+{} on each axis, {} points)",
            padded_file.display(),
            src_file.display(),
            padding,
            n_points
        );
    }

    if effective_dir != base_padded_dir {
        let eff_file = effective_dir.join(name).join(format!("{name}.json"));
        if !eff_file.exists() && eff_file.symlink_metadata().is_err() {
            if let Some(dir) = eff_file.parent() {
                let _ = fs::create_dir_all(dir);
            }
            if let Some(base_grid) = base_padded_dir.file_name().and_then(|s| s.to_str()) {
                let rel_target = format!("../../{base_grid}/{name}/{name}.json");
                #[cfg(unix)]
                let _ = std::os::unix::fs::symlink(&rel_target, &eff_file);
                #[cfg(not(unix))]
                let _ = fs::copy(&padded_file, &eff_file);
            }
        }
    }

    effective_dir.to_string_lossy().into_owned()
}

fn main() {
    let args = Args::parse();

    env_logger::builder()
        .is_test(false)
        .filter_level(log::LevelFilter::Debug)
        .try_init()
        .expect("Logger failed to init!");

    debug!("Args handed in: {:?}", args);

    debug!(
        "Rayon is operating with {} threads.",
        rayon::current_num_threads()
    );

    if args.ortools_start && !cfg!(feature = "ortools") {
        error!("--ortools-start needs a binary built with `cargo build --release --features ortools`");
        std::process::exit(2);
    }
    let effective_dir_path = ensure_padded_dataset(&args.dir_path, &args.name, args.padding);

    if !args.skip_lama {
        let job_start = std::time::Instant::now();
        let mut written = false;
        for attempt in 1..=args.max_pipeline_attempts.max(1) {
            // later attempts only get what is left of the LNS budget, so the job still ends in time
            let lns_hours = if args.lns_hours > 0.0 {
                let left = args.lns_hours - job_start.elapsed().as_secs_f64() / 3600.0;
                if left <= 0.0 {
                    error!("No LNS time left for pipeline attempt {attempt}; giving up (nothing written)");
                    break;
                }
                left
            } else {
                0.0
            };
            let outcome = lama_attack(
                &args.name,
                &effective_dir_path,
                &args.dist,
                &args.t,
                &args.dim,
                &args.padding,
                &args.save,
                &args.query_percent,
                &args.dist_noise,
                &SampledSearch {
                    restarts: args.lns_restarts,
                    lns_hours,
                    max_rows_per_pair: args.lns_max_rows,
                    outputs: args.lns_outputs,
                    stall_steps: args.lns_stall_steps,
                    near_pairs: args.lns_near_pairs,
                    pipeline_attempt: attempt,
                    start_secs: args.start_secs,
                    start_solves: args.start_solves,
                    start_mem_gb: args.start_mem_gb,
                    lazy_pairs: args.lazy_pairs,
                    symmetry_pick: !args.no_symmetry_pick,
                    symmetry_secs: args.symmetry_secs,
                    require_consistent: args.require_consistent,
                    max_solutions: args.max_solutions,
                    pool_stall_secs: args.lns_pool_stall_secs,
                    pool_stall_restarts: args.lns_pool_stall_restarts,
                    elite_every: args.lns_elite_every,
                    related_fill: args.lns_related_fill,
                    ortools_start: args.ortools_start,
                    ortools_bernstein: !args.no_ortools_bernstein,
                    ortools_z_levels: args.ortools_z_levels.clone(),
                    ortools_levels: args.ortools_levels.clone(),
                    ortools_backbone_k: args.ortools_backbone_k,
                    ortools_secs: args.ortools_secs,
                    ortools_opt_secs: args.ortools_opt_secs,
                    ortools_opt_margin: args.ortools_opt_margin,
                },
            );
            match outcome {
                AttackOutcome::Finished => { written = true; break; }
                AttackOutcome::Failed => break,
                AttackOutcome::RestartNeeded | AttackOutcome::Inconsistent => {}
            }
            let why = if outcome == AttackOutcome::Inconsistent { "no consistent database" } else { "no t = 1 start" };
            if attempt == args.max_pipeline_attempts.max(1) {
                error!("{why} in {attempt} pipeline attempts; giving up (nothing written)");
            } else {
                info!("{why}: restarting the whole pipeline (attempt {} of {})", attempt + 1, args.max_pipeline_attempts);
            }
        }
        if args.require_consistent && !written {
            error!("--require-consistent and no consistent result was written: exit code 3 so the job is retried");
            std::process::exit(3);
        }
    }

    // Do post-processing - export to GeoJSON and align
    if args.post {
        let dir = &effective_dir_path;
        let remin_path = format!("{dir}/{0}/remin", args.name,);
        let less_path = format!("{dir}/{0}/even_less", args.name,);
        let unique_name = format!(
            "{0}_prob{1}.0_{2}",
            args.name, args.query_percent, args.dist
        );

        export_to_geo_and_align(
            dir,
            &remin_path,
            &less_path,
            &unique_name,
            &effective_dir_path,
            &args.name,
        );
    }

    info!("Moriturus te saluto");
}

#[cfg(test)]
mod tests {
    use super::*;
    use frequency_analysis_limits::dataloader::two_d::TwoDMap;
    use frequency_analysis_limits::dataloader::Searchable;

    #[test]
    fn ensure_padded_dataset_creates_and_reloads_without_double_padding() {
        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("50x50").join("toy");
        std::fs::create_dir_all(&src_dir).unwrap();
        let raw_pts: Vec<[u64; 2]> = vec![[1, 1], [25, 30], [50, 50]];
        std::fs::write(
            src_dir.join("toy.json"),
            serde_json::to_string(&raw_pts).unwrap(),
        )
        .unwrap();

        // 1) Passing 50x50_pad10 when it doesn't exist yet -> creates 50x50_pad10/toy/toy.json
        let pad_dir = tmp.path().join("50x50_pad10");
        let eff = ensure_padded_dataset(pad_dir.to_str().unwrap(), "toy", 10);
        assert_eq!(eff, pad_dir.to_str().unwrap());
        let pad_file = pad_dir.join("toy").join("toy.json");
        assert!(pad_file.exists());
        let saved: Vec<[u64; 2]> =
            serde_json::from_str(&std::fs::read_to_string(&pad_file).unwrap()).unwrap();
        assert_eq!(saved, vec![[11, 11], [35, 40], [60, 60]]);

        // 2) Loading that padded file with TwoDMap::new_unscaled(..., (10, 10), (10, 10))
        // must produce a 70x70 grid [0..69]^2 (NO double padding!) with true points centered at [10..59]
        let locs = TwoDMap::load_array_locations_from_file(pad_file.to_str().unwrap()).unwrap();
        let map = TwoDMap::new_unscaled(locs, "toy", (10, 10), (10, 10)).unwrap();
        assert_eq!(map.get_dom_pair(), (vec![0, 0], vec![69, 69]));
        let decrypted: Vec<Vec<f64>> = map
            .get_universe()
            .iter()
            .map(|v| map.decrypt_point_f64(v))
            .collect();
        assert_eq!(decrypted, vec![vec![0.0, 0.0], vec![24.0, 29.0], vec![49.0, 49.0]]);

        // 3) Passing unpadded 50x50 with --padding 10 redirects to 50x50_pad10 and reuses existing file
        let eff2 = ensure_padded_dataset(tmp.path().join("50x50").to_str().unwrap(), "toy", 10);
        assert_eq!(eff2, pad_dir.to_str().unwrap());

        // 4) Passing 50x50_pad10_run1 creates symlink and returns run1 dir
        let run1 = tmp.path().join("50x50_pad10_run1");
        let eff3 = ensure_padded_dataset(run1.to_str().unwrap(), "toy", 10);
        assert_eq!(eff3, run1.to_str().unwrap());
        assert!(run1.join("toy").join("toy.json").exists());
    }

    #[test]
    fn ensure_padded_dataset_3d_nh_creates_and_reloads_without_double_padding() {
        use frequency_analysis_limits::dataloader::three_d::ThreeDMap;

        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("16x16x14").join("nh");
        std::fs::create_dir_all(&src_dir).unwrap();
        let raw_pts: Vec<[i64; 3]> = vec![[1, 1, 1], [8, 10, 7], [16, 16, 14]];
        std::fs::write(
            src_dir.join("nh.json"),
            serde_json::to_string(&raw_pts).unwrap(),
        )
        .unwrap();

        let pad_dir = tmp.path().join("16x16x14_pad10");
        let eff = ensure_padded_dataset(pad_dir.to_str().unwrap(), "nh", 10);
        assert_eq!(eff, pad_dir.to_str().unwrap());
        let pad_file = pad_dir.join("nh").join("nh.json");
        assert!(pad_file.exists());
        let saved: Vec<[i64; 3]> =
            serde_json::from_str(&std::fs::read_to_string(&pad_file).unwrap()).unwrap();
        assert_eq!(saved, vec![[11, 11, 11], [18, 20, 17], [26, 26, 24]]);

        // Loading padded file with ThreeDMap::new_unscaled_padded(..., (10,10), (10,10), (10,10))
        // must produce a 36x36x34 grid [0..35, 0..35, 0..33] with true points decrypted to [0..15, 0..15, 0..13].
        let locs = ThreeDMap::load_array_locations_from_file(pad_file.to_str().unwrap()).unwrap();
        let map = ThreeDMap::new_unscaled_padded(locs, "nh", (10, 10), (10, 10), (10, 10)).unwrap();
        assert_eq!(map.get_dom_pair(), (vec![0, 0, 0], vec![35, 35, 33]));
        let decrypted: Vec<Vec<f64>> = map
            .get_universe()
            .iter()
            .map(|v| map.decrypt_point_f64(v))
            .collect();
        assert_eq!(
            decrypted,
            vec![
                vec![0.0, 0.0, 0.0],
                vec![7.0, 9.0, 6.0],
                vec![15.0, 15.0, 13.0]
            ]
        );

        // Reloading via unpadded dir with --padding 10 redirects to 16x16x14_pad10 without overwriting.
        let eff2 = ensure_padded_dataset(tmp.path().join("16x16x14").to_str().unwrap(), "nh", 10);
        assert_eq!(eff2, pad_dir.to_str().unwrap());
    }
}

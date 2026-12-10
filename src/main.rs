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
                &args.dir_path,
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
        let dir = &args.dir_path;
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
            &args.dir_path,
            &args.name,
        );
    }

    info!("Moriturus te saluto");
}

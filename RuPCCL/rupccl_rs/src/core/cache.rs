#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CleanupMode {
    Lazy,
    Eager,
}

#[derive(Clone, Debug)]
struct RuntimeConfig {
    threads: Option<usize>,
    parallel_min_rows: usize,
    cleanup_mode: CleanupMode,
}

impl RuntimeConfig {
    fn from_env() -> Self {
        let threads = std::env::var("RUPCCL_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|v| *v > 0);

        let parallel_min_rows = std::env::var("RUPCCL_PARALLEL_MIN_ROWS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(512);

        let cleanup_mode = match std::env::var("RUPCCL_CLEANUP_MODE") {
            Ok(v) if v.trim().eq_ignore_ascii_case("eager") => CleanupMode::Eager,
            _ => CleanupMode::Lazy,
        };

        Self {
            threads,
            parallel_min_rows,
            cleanup_mode,
        }
    }
}

fn runtime_config() -> &'static RuntimeConfig {
    static CONFIG: OnceLock<RuntimeConfig> = OnceLock::new();
    CONFIG.get_or_init(RuntimeConfig::from_env)
}

fn cleanup_mode() -> CleanupMode {
    runtime_config().cleanup_mode
}

fn cleanup_is_lazy() -> bool {
    cleanup_mode() == CleanupMode::Lazy
}

fn configured_thread_count() -> usize {
    runtime_config().threads.unwrap_or_else(rayon::current_num_threads)
}

fn should_parallel_rows(rows: usize) -> bool {
    rows >= runtime_config().parallel_min_rows && configured_thread_count() > 1
}

fn should_parallel_level(rows: usize, width: usize) -> bool {
    if !should_parallel_rows(rows) || width < 4 {
        return false;
    }
    let min_work = runtime_config().parallel_min_rows.saturating_mul(16);
    rows.saturating_mul(width) >= min_work
}

fn with_thread_pool<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        runtime_config().threads.and_then(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .ok()
        })
    });

    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}

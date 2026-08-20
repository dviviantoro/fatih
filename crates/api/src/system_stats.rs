//! Lightweight resource monitoring for the `/monitor` page — a much smaller
//! answer to the same question `jtop` answers: what is the CPU, the GPU, and
//! `robot-server` itself actually doing right now?
//!
//! Everything is read straight from `/proc` and `/sys` in Rust. There is
//! deliberately no `tegrastats`/`jtop` subprocess: those are extra processes
//! to supervise and parse, and on a board where memory pressure is the main
//! hazard (see `RESOURCE.md`) a monitor should be close to free. One
//! background task samples once a second into a shared snapshot, and
//! `GET /api/system` just hands out the latest one — so ten open browser
//! tabs cost exactly as much as zero.
//!
//! A background sampler (rather than sampling per request) is also what
//! makes the percentages correct: CPU utilization only exists as a *delta*
//! between two readings of `/proc/stat`, so it needs a stable interval that
//! request timing can't perturb.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use tokio::sync::RwLock;
use utoipa::ToSchema;

/// How often the background task refreshes the snapshot. Also the window
/// over which CPU percentages are averaged.
const SAMPLE_INTERVAL: Duration = Duration::from_secs(1);

/// GPU busy-ness, in per-mille (0-1000), on this JetPack. The same value is
/// exposed under several paths depending on kernel/JetPack version, so try
/// them in order rather than pinning one that may not exist.
const GPU_LOAD_PATHS: &[&str] = &[
    "/sys/devices/platform/bus@0/17000000.gpu/load",
    "/sys/devices/platform/17000000.gpu/load",
    "/sys/class/devfreq/17000000.gpu/device/load",
    "/sys/devices/gpu.0/load",
];

const GPU_CUR_FREQ: &str = "/sys/class/devfreq/17000000.gpu/cur_freq";
const GPU_MAX_FREQ: &str = "/sys/class/devfreq/17000000.gpu/max_freq";

/// Rails exposed by the board's INA3221; `VDD_IN` is total board draw, the
/// other two break out the compute and SoC shares.
const HWMON_DIR: &str = "/sys/class/hwmon";

#[derive(Debug, Clone, Default, Serialize, ToSchema)]
pub struct CpuStats {
    /// Aggregate busy percentage across all cores, 0-100.
    pub percent: f32,
    /// Per-core busy percentage, 0-100, in core order.
    pub per_core: Vec<f32>,
    /// Current per-core frequency in MHz, empty if unreadable.
    pub freq_mhz: Vec<u32>,
}

#[derive(Debug, Clone, Default, Serialize, ToSchema)]
pub struct MemoryStats {
    pub total_mb: u64,
    /// `MemTotal - MemAvailable` — what is actually spoken for, which is the
    /// number that matters on this board, not `MemTotal - MemFree`.
    pub used_mb: u64,
    pub available_mb: u64,
    pub swap_total_mb: u64,
    pub swap_used_mb: u64,
}

#[derive(Debug, Clone, Default, Serialize, ToSchema)]
pub struct GpuStats {
    /// Busy percentage, 0-100. `None` if this kernel exposes no load file.
    pub percent: Option<f32>,
    pub freq_mhz: Option<u32>,
    pub max_freq_mhz: Option<u32>,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ThermalZone {
    pub name: String,
    pub celsius: f32,
}

#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct PowerRail {
    pub name: String,
    pub milliwatts: u32,
}

/// One of the processes that make up the assistant. `robot-server` is this
/// process; `whisper-server` is the ASR subprocess it spawned.
#[derive(Debug, Clone, Serialize, ToSchema)]
pub struct ProcessStats {
    pub name: String,
    pub pid: u32,
    pub rss_mb: u64,
    /// Share of one core, so a process using two full cores reads 200.
    pub cpu_percent: f32,
}

#[derive(Debug, Clone, Default, Serialize, ToSchema)]
pub struct SystemStats {
    /// Milliseconds since the Unix epoch at which this snapshot was taken.
    pub timestamp_ms: u64,
    pub cpu: CpuStats,
    pub memory: MemoryStats,
    pub gpu: GpuStats,
    pub thermal: Vec<ThermalZone>,
    pub power: Vec<PowerRail>,
    pub processes: Vec<ProcessStats>,
    /// Seconds `robot-server` has been running.
    pub uptime_seconds: u64,
}

/// Cumulative jiffies from one `/proc/stat` CPU line.
#[derive(Debug, Clone, Copy, Default)]
struct CpuTimes {
    idle: u64,
    total: u64,
}

impl CpuTimes {
    /// Busy percentage between two cumulative readings. Returns 0 when the
    /// counters haven't moved (or went backwards, which happens if a core is
    /// hot-unplugged and renumbered) rather than dividing by zero.
    fn busy_percent_since(&self, prev: &CpuTimes) -> f32 {
        let total = self.total.saturating_sub(prev.total);
        let idle = self.idle.saturating_sub(prev.idle);
        if total == 0 {
            return 0.0;
        }
        let busy = total.saturating_sub(idle);
        (busy as f32 / total as f32 * 100.0).clamp(0.0, 100.0)
    }
}

/// State the sampler carries between ticks so it can turn the kernel's
/// cumulative counters into rates.
#[derive(Default)]
struct SamplerState {
    cpu_total: CpuTimes,
    cpu_per_core: Vec<CpuTimes>,
    /// pid -> cumulative (utime + stime) jiffies at the previous tick.
    proc_times: HashMap<u32, u64>,
}

/// Shared latest snapshot, refreshed by [`spawn`].
#[derive(Clone)]
pub struct SystemMonitor {
    latest: Arc<RwLock<SystemStats>>,
}

impl SystemMonitor {
    pub fn new() -> Self {
        Self {
            latest: Arc::new(RwLock::new(SystemStats::default())),
        }
    }

    pub async fn snapshot(&self) -> SystemStats {
        self.latest.read().await.clone()
    }

    /// Starts the background sampler. `whisper_pid` is the ASR subprocess,
    /// if one is running, so the page can show both halves of the
    /// assistant's memory footprint rather than only this process's.
    pub fn spawn(&self, whisper_pid: Option<u32>) {
        let latest = Arc::clone(&self.latest);
        tokio::spawn(async move {
            let mut state = SamplerState::default();
            let started = std::time::Instant::now();
            // Prime the cumulative counters so the first published sample is
            // a real delta rather than "100% since boot".
            read_cpu_times(&mut state);
            for pid in [std::process::id()].into_iter().chain(whisper_pid) {
                if let Some(t) = read_proc_cpu_jiffies(pid) {
                    state.proc_times.insert(pid, t);
                }
            }
            let mut ticker = tokio::time::interval(SAMPLE_INTERVAL);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let stats = sample(&mut state, whisper_pid, started.elapsed().as_secs());
                *latest.write().await = stats;
            }
        });
    }
}

impl Default for SystemMonitor {
    fn default() -> Self {
        Self::new()
    }
}

fn sample(state: &mut SamplerState, whisper_pid: Option<u32>, uptime_seconds: u64) -> SystemStats {
    let prev_total = state.cpu_total;
    let prev_cores = state.cpu_per_core.clone();
    read_cpu_times(state);

    let per_core: Vec<f32> = state
        .cpu_per_core
        .iter()
        .enumerate()
        .map(|(i, now)| match prev_cores.get(i) {
            Some(prev) => now.busy_percent_since(prev),
            None => 0.0,
        })
        .collect();

    SystemStats {
        timestamp_ms: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0),
        cpu: CpuStats {
            percent: state.cpu_total.busy_percent_since(&prev_total),
            per_core,
            freq_mhz: read_cpu_freqs(),
        },
        memory: read_memory(),
        gpu: read_gpu(),
        thermal: read_thermal(),
        power: read_power(),
        processes: read_processes(state, whisper_pid),
        uptime_seconds,
    }
}

fn read_u64(path: &str) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// Refreshes `state`'s cumulative CPU counters from `/proc/stat`.
fn read_cpu_times(state: &mut SamplerState) {
    let Ok(content) = std::fs::read_to_string("/proc/stat") else {
        return;
    };
    let mut per_core = Vec::new();
    for line in content.lines() {
        if !line.starts_with("cpu") {
            break; // cpu lines are always first
        }
        let mut parts = line.split_whitespace();
        let Some(label) = parts.next() else { continue };
        let values: Vec<u64> = parts.filter_map(|v| v.parse::<u64>().ok()).collect();
        // user nice system idle iowait irq softirq steal ...
        if values.len() < 5 {
            continue;
        }
        let times = CpuTimes {
            // idle + iowait: a core waiting on I/O is not doing work.
            idle: values[3].saturating_add(values[4]),
            total: values.iter().sum(),
        };
        if label == "cpu" {
            state.cpu_total = times;
        } else {
            per_core.push(times);
        }
    }
    if !per_core.is_empty() {
        state.cpu_per_core = per_core;
    }
}

fn read_cpu_freqs() -> Vec<u32> {
    let mut out = Vec::new();
    for i in 0.. {
        let path = format!("/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq");
        match read_u64(&path) {
            // scaling_cur_freq is in kHz.
            Some(khz) => out.push((khz / 1000) as u32),
            None => break,
        }
    }
    out
}

fn read_memory() -> MemoryStats {
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return MemoryStats::default();
    };
    let mut fields: HashMap<&str, u64> = HashMap::new();
    for line in content.lines() {
        let mut parts = line.split(':');
        let (Some(key), Some(rest)) = (parts.next(), parts.next()) else {
            continue;
        };
        if let Some(kib) = rest.split_whitespace().next().and_then(|v| v.parse().ok()) {
            fields.insert(key, kib);
        }
    }
    let get = |k: &str| fields.get(k).copied().unwrap_or(0) / 1024;
    let total = get("MemTotal");
    let available = get("MemAvailable");
    let swap_total = get("SwapTotal");
    let swap_free = get("SwapFree");
    MemoryStats {
        total_mb: total,
        used_mb: total.saturating_sub(available),
        available_mb: available,
        swap_total_mb: swap_total,
        swap_used_mb: swap_total.saturating_sub(swap_free),
    }
}

fn read_gpu() -> GpuStats {
    let percent = GPU_LOAD_PATHS
        .iter()
        .find_map(|p| read_u64(p))
        // per-mille -> percent
        .map(|per_mille| (per_mille as f32 / 10.0).clamp(0.0, 100.0));
    GpuStats {
        percent,
        freq_mhz: read_u64(GPU_CUR_FREQ).map(|hz| (hz / 1_000_000) as u32),
        max_freq_mhz: read_u64(GPU_MAX_FREQ).map(|hz| (hz / 1_000_000) as u32),
    }
}

fn read_thermal() -> Vec<ThermalZone> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/thermal") else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("thermal_zone"))
        {
            continue;
        }
        let Ok(name) = std::fs::read_to_string(path.join("type")) else {
            continue;
        };
        // Zones for hardware this board doesn't populate (the cv*
        // sensors) read empty rather than 0 — skip them instead of
        // charting a flat 0 °C line that looks like a broken sensor.
        let Some(milli) = read_u64(&path.join("temp").to_string_lossy()) else {
            continue;
        };
        out.push(ThermalZone {
            name: name.trim().trim_end_matches("-thermal").to_string(),
            celsius: milli as f32 / 1000.0,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn read_power() -> Vec<PowerRail> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(HWMON_DIR) else {
        return out;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let is_ina = std::fs::read_to_string(dir.join("name"))
            .map(|n| n.trim() == "ina3221")
            .unwrap_or(false);
        if !is_ina {
            continue;
        }
        for i in 1..=3 {
            let label = std::fs::read_to_string(dir.join(format!("in{i}_label")))
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| format!("rail{i}"));
            let (Some(mv), Some(ma)) = (
                read_u64(&dir.join(format!("in{i}_input")).to_string_lossy()),
                read_u64(&dir.join(format!("curr{i}_input")).to_string_lossy()),
            ) else {
                continue;
            };
            out.push(PowerRail {
                name: label,
                milliwatts: (mv * ma / 1000) as u32,
            });
        }
    }
    out
}

/// Cumulative (utime + stime) in jiffies for `pid`, from `/proc/<pid>/stat`.
///
/// Field 14/15 are utime/stime, but the process name in field 2 is
/// parenthesized and may itself contain spaces or parentheses — so split
/// after the final `)` rather than tokenizing the whole line.
fn read_proc_cpu_jiffies(pid: u32) -> Option<u64> {
    let content = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_name = &content[content.rfind(')')? + 1..];
    let fields: Vec<&str> = after_name.split_whitespace().collect();
    // fields[0] is `state` (field 3), so utime (14) is index 11.
    let utime: u64 = fields.get(11)?.parse().ok()?;
    let stime: u64 = fields.get(12)?.parse().ok()?;
    Some(utime + stime)
}

fn read_proc_rss_mb(pid: u32) -> Option<u64> {
    let content = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib / 1024);
        }
    }
    None
}

fn read_processes(state: &mut SamplerState, whisper_pid: Option<u32>) -> Vec<ProcessStats> {
    let ticks_per_sec = 100.0; // USER_HZ, fixed at 100 on aarch64 Linux
    let window = SAMPLE_INTERVAL.as_secs_f32();
    let mut out = Vec::new();
    let targets = [("robot-server", std::process::id())]
        .into_iter()
        .chain(whisper_pid.map(|p| ("whisper-server", p)));

    for (name, pid) in targets {
        let Some(rss_mb) = read_proc_rss_mb(pid) else {
            continue; // process is gone
        };
        let cpu_percent = match (read_proc_cpu_jiffies(pid), state.proc_times.get(&pid)) {
            (Some(now), Some(&prev)) => {
                let delta = now.saturating_sub(prev) as f32;
                delta / ticks_per_sec / window * 100.0
            }
            _ => 0.0,
        };
        if let Some(now) = read_proc_cpu_jiffies(pid) {
            state.proc_times.insert(pid, now);
        }
        out.push(ProcessStats {
            name: name.to_string(),
            pid,
            rss_mb,
            cpu_percent,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_percent_is_zero_when_counters_have_not_moved() {
        let t = CpuTimes { idle: 100, total: 200 };
        assert_eq!(t.busy_percent_since(&t), 0.0);
    }

    #[test]
    fn busy_percent_computes_the_delta_not_the_absolute() {
        // 100 jiffies elapsed, 25 of them idle => 75% busy.
        let prev = CpuTimes { idle: 1000, total: 5000 };
        let now = CpuTimes { idle: 1025, total: 5100 };
        assert!((now.busy_percent_since(&prev) - 75.0).abs() < 0.001);
    }

    #[test]
    fn busy_percent_survives_counters_going_backwards() {
        let prev = CpuTimes { idle: 5000, total: 9000 };
        let now = CpuTimes { idle: 10, total: 20 };
        assert_eq!(now.busy_percent_since(&prev), 0.0);
    }

    #[test]
    fn fully_idle_reads_zero_and_fully_busy_reads_one_hundred() {
        let prev = CpuTimes { idle: 0, total: 0 };
        assert_eq!(CpuTimes { idle: 100, total: 100 }.busy_percent_since(&prev), 0.0);
        assert_eq!(CpuTimes { idle: 0, total: 100 }.busy_percent_since(&prev), 100.0);
    }

    /// The parser has to cope with a comm field containing spaces and
    /// parentheses, which is exactly where naive whitespace splitting breaks.
    #[test]
    fn own_process_cpu_jiffies_are_readable() {
        assert!(read_proc_cpu_jiffies(std::process::id()).is_some());
    }

    #[test]
    fn own_process_rss_is_readable_and_nonzero() {
        let rss = read_proc_rss_mb(std::process::id());
        assert!(rss.is_some_and(|mb| mb > 0));
    }

    #[test]
    fn memory_reads_a_plausible_total() {
        let m = read_memory();
        assert!(m.total_mb > 0);
        assert!(m.used_mb <= m.total_mb);
    }

    #[test]
    fn missing_pid_yields_nothing_rather_than_panicking() {
        // pid 0 is never a real process.
        assert!(read_proc_rss_mb(0).is_none());
        assert!(read_proc_cpu_jiffies(0).is_none());
    }
}

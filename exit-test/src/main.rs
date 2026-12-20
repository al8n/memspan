//! P3 exit-test harness: compares memspan against memchr, fulmar and fearless_simd.

mod fulmar_loops;
mod opponents;
mod workloads;

use std::hint::black_box;
use std::process::Command;
use std::time::{Duration, Instant};

use memspan::Tier;

use crate::opponents::{
  AskedTier, ContenderId, Runner, check_all_256_nibble_bytes, contenders_for, make_runner,
  tier_kind_name,
};
use crate::workloads::{InputData, Shape, WorkloadId, build_input};

const BATCH: Duration = Duration::from_millis(20);
const MAX_ITERS: u64 = 10_000_000;

struct HostInfo {
  cpu: String,
  family: String,
  model: String,
  hypervisor: String,
  best: String,
}

fn run_cmd_stdout(cmd: &str, args: &[&str]) -> Option<String> {
  let out = Command::new(cmd).args(args).output().ok()?;
  if !out.status.success() {
    return None;
  }
  Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(target_os = "linux")]
fn lscpu_field(text: &str, prefix: &str) -> Option<String> {
  for line in text.lines() {
    let trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix(prefix) {
      let val = rest.trim();
      if !val.is_empty() {
        return Some(val.to_string());
      }
    }
  }
  None
}

fn gather_host_info(best_override: Option<String>) -> HostInfo {
  #[cfg(target_os = "linux")]
  let (cpu, family, model, hypervisor) = {
    let mut cpu = String::from("unknown");
    let mut family = String::from("unknown");
    let mut model = String::from("unknown");
    let mut hypervisor = String::from("none");
    if let Some(out) = run_cmd_stdout("lscpu", &[]) {
      if let Some(v) = lscpu_field(&out, "Model name:") {
        cpu = v;
      }
      if let Some(v) = lscpu_field(&out, "CPU family:") {
        family = v;
      }
      if let Some(v) = lscpu_field(&out, "Model:") {
        model = v;
      }
      if let Some(v) = lscpu_field(&out, "Hypervisor vendor:") {
        hypervisor = v;
      }
    }
    (cpu, family, model, hypervisor)
  };

  #[cfg(target_os = "macos")]
  let (cpu, family, model, hypervisor) = {
    let mut cpu = String::from("unknown");
    let mut model = String::from("unknown");
    if let Some(out) = run_cmd_stdout("sysctl", &["-n", "machdep.cpu.brand_string"]) {
      let val = out.trim();
      if !val.is_empty() {
        cpu = val.to_string();
      }
    }
    if cpu == "unknown"
      && let Some(out) = run_cmd_stdout("sysctl", &["-n", "hw.model"])
    {
      let val = out.trim();
      if !val.is_empty() {
        cpu = val.to_string();
      }
    }
    if let Some(out) = run_cmd_stdout("sysctl", &["-n", "hw.model"]) {
      let val = out.trim();
      if !val.is_empty() {
        model = val.to_string();
      }
    }
    (
      cpu,
      String::from(std::env::consts::ARCH),
      model,
      String::from("Apple"),
    )
  };

  #[cfg(not(any(target_os = "linux", target_os = "macos")))]
  let (cpu, family, model, hypervisor) = {
    let _ = run_cmd_stdout("uname", &["-m"]);
    (
      String::from("unknown"),
      String::from(std::env::consts::ARCH),
      String::from("unknown"),
      String::from("none"),
    )
  };

  let best = best_override.unwrap_or_else(|| tier_kind_name(Tier::current().kind()).to_string());

  HostInfo {
    cpu,
    family,
    model,
    hypervisor,
    best,
  }
}

fn default_tiers() -> Vec<AskedTier> {
  #[cfg(target_arch = "x86_64")]
  {
    vec![AskedTier::Sse2, AskedTier::Avx2, AskedTier::Native]
  }
  #[cfg(target_arch = "aarch64")]
  {
    vec![AskedTier::Neon]
  }
  #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
  {
    vec![AskedTier::Scalar]
  }
}

struct RowSpec {
  workload: WorkloadId,
  shape: Shape,
  size: usize,
  asked: AskedTier,
  contender: ContenderId,
}

impl RowSpec {
  fn label(&self) -> String {
    format!(
      "{}/{}/{}/{}/{}",
      self.workload.name(),
      self.shape.name(),
      self.size,
      self.asked.name(),
      self.contender.name()
    )
  }
}

fn enumerate_rows(tiers: &[AskedTier], workloads: &[WorkloadId]) -> Vec<RowSpec> {
  let mut rows = Vec::new();
  for &workload in workloads {
    for &shape in workload.shapes() {
      for &size in shape.sizes() {
        for &asked in tiers {
          for &contender in contenders_for(workload) {
            rows.push(RowSpec {
              workload,
              shape,
              size,
              asked,
              contender,
            });
          }
        }
      }
    }
  }
  rows
}

fn print_banner(host: &HostInfo) {
  println!("tier: {:?}", Tier::current().kind());
  println!("cpu: {}", host.cpu);
  println!("family: {}", host.family);
  println!("model: {}", host.model);
  println!("hypervisor: {}", host.hypervisor);
}

fn run_check(tiers: &[AskedTier], workloads: &[WorkloadId]) -> Result<(), String> {
  for &asked in tiers {
    let kind = asked.resolve_memspan().kind();
    check_all_256_nibble_bytes(kind)?;
  }

  let mut checked = 0usize;
  for &workload in workloads {
    for &shape in workload.shapes() {
      for &size in shape.sizes() {
        let input: &'static InputData = Box::leak(Box::new(build_input(workload, shape, size)));
        let Runner::Available(mut oracle) = make_runner(
          workload,
          shape,
          AskedTier::Scalar,
          ContenderId::Memspan,
          input,
        ) else {
          return Err(String::from("scalar memspan oracle unavailable"));
        };
        let expected = oracle();

        for &asked in tiers {
          for &contender in contenders_for(workload) {
            let runner = make_runner(workload, shape, asked, contender, input);
            match runner {
              Runner::Unavailable => {}
              Runner::Available(mut f) => {
                let got = f();
                if got != expected {
                  return Err(format!(
                    "disagreement on {}/{}/{}/{}/{}: expected {expected}, got {got}",
                    workload.name(),
                    shape.name(),
                    size,
                    asked.name(),
                    contender.name()
                  ));
                }
                checked += 1;
              }
            }
          }
        }
      }
    }
  }
  if checked == 0 {
    return Err(String::from("no rows checked"));
  }
  println!("checked {checked} rows");
  Ok(())
}

fn calibrate_iters(f: &mut dyn FnMut() -> usize) -> u64 {
  let probe = Instant::now();
  black_box(f());
  let single = probe.elapsed().as_nanos().max(1) as u64;
  (BATCH.as_nanos() as u64 / single).clamp(1, MAX_ITERS)
}

fn time_batch(f: &mut dyn FnMut() -> usize, iters: u64) -> f64 {
  let started = Instant::now();
  for _ in 0..iters {
    black_box(f());
  }
  let elapsed = started.elapsed();
  black_box(&elapsed);
  elapsed.as_nanos() as f64 / iters as f64
}

fn json_escape(s: &str) -> String {
  let mut out = String::with_capacity(s.len() + 2);
  out.push('"');
  for ch in s.chars() {
    match ch {
      '"' => out.push_str("\\\""),
      '\\' => out.push_str("\\\\"),
      '\n' => out.push_str("\\n"),
      '\r' => out.push_str("\\r"),
      '\t' => out.push_str("\\t"),
      c if c.is_control() => {
        use std::fmt::Write;
        let _ = write!(out, "\\u{:04x}", c as u32);
      }
      c => out.push(c),
    }
  }
  out.push('"');
  out
}

struct JsonRow {
  workload: &'static str,
  shape: &'static str,
  size: usize,
  tier: &'static str,
  asked: &'static str,
  contender: &'static str,
  kind: &'static str,
  status: &'static str,
  min_ns: f64,
  rounds: usize,
}

fn run_measure(
  tiers: &[AskedTier],
  workloads: &[WorkloadId],
  rounds: usize,
  json_path: &str,
  host: &HostInfo,
) -> Result<(), String> {
  if rounds == 0 {
    return Err(String::from("--rounds must be >= 1"));
  }
  let mut rows_out: Vec<JsonRow> = Vec::new();

  for &workload in workloads {
    for &shape in workload.shapes() {
      for &size in shape.sizes() {
        let input: &'static InputData = Box::leak(Box::new(build_input(workload, shape, size)));
        let contenders = contenders_for(workload);
        for &asked in tiers {
          let actual_tier = tier_kind_name(asked.resolve_memspan().kind());
          let mut runners: Vec<(ContenderId, Runner, u64, f64)> = contenders
            .iter()
            .map(|&c| {
              let mut r = make_runner(workload, shape, asked, c, input);
              let iters = match &mut r {
                Runner::Available(f) => calibrate_iters(f.as_mut()),
                Runner::Unavailable => 0,
              };
              (c, r, iters, f64::INFINITY)
            })
            .collect();

          let n = runners.len();
          for round in 0..rounds {
            for idx in 0..n {
              let pos = (idx + round) % n;
              let (_, runner, iters, best) = &mut runners[pos];
              if let Runner::Available(f) = runner {
                let ns = time_batch(f.as_mut(), *iters);
                if ns < *best {
                  *best = ns;
                }
              }
            }
          }

          for (c, runner, _, best) in runners {
            let (status, min_ns) = match runner {
              Runner::Available(_) => ("ok", best),
              Runner::Unavailable => ("unavailable", 0.0),
            };
            rows_out.push(JsonRow {
              workload: workload.name(),
              shape: shape.name(),
              size,
              tier: actual_tier,
              asked: asked.name(),
              contender: c.name(),
              kind: c.kind().name(),
              status,
              min_ns,
              rounds,
            });
          }
        }
      }
    }
  }

  let mut json = String::from("[\n");
  for (i, r) in rows_out.iter().enumerate() {
    let comma = if i + 1 < rows_out.len() { "," } else { "" };
    use std::fmt::Write;
    let _ = writeln!(
      json,
      "  {{\"workload\":{},\"shape\":{},\"size\":{},\"tier\":{},\"asked\":{},\"contender\":{},\"kind\":{},\"status\":{},\"min_ns\":{:.6},\"rounds\":{},\"cpu\":{},\"family\":{},\"model\":{},\"hypervisor\":{},\"best\":{}}}{comma}",
      json_escape(r.workload),
      json_escape(r.shape),
      r.size,
      json_escape(r.tier),
      json_escape(r.asked),
      json_escape(r.contender),
      json_escape(r.kind),
      json_escape(r.status),
      r.min_ns,
      r.rounds,
      json_escape(&host.cpu),
      json_escape(&host.family),
      json_escape(&host.model),
      json_escape(&host.hypervisor),
      json_escape(&host.best),
    );
  }
  json.push_str("]\n");
  std::fs::write(json_path, json).map_err(|e| format!("cannot write {json_path}: {e}"))?;
  println!("wrote {} rows to {json_path}", rows_out.len());
  Ok(())
}

fn run_only(row_label: &str, iterations: u64) -> Result<(), String> {
  let parts: Vec<&str> = row_label.split('/').collect();
  if parts.len() != 5 {
    return Err(format!(
      "expected `<workload>/<shape>/<size>/<tier>/<contender>`, got `{row_label}`"
    ));
  }
  let asked = AskedTier::parse(parts[3])?;
  for &workload in &WorkloadId::ALL {
    if workload.name() != parts[0] {
      continue;
    }
    for &shape in workload.shapes() {
      if shape.name() != parts[1] {
        continue;
      }
      for &size in shape.sizes() {
        if size.to_string() != parts[2] {
          continue;
        }
        for &contender in contenders_for(workload) {
          if contender.name() != parts[4] {
            continue;
          }
          let input: &'static InputData = Box::leak(Box::new(build_input(workload, shape, size)));
          let Runner::Available(mut f) = make_runner(workload, shape, asked, contender, input)
          else {
            return Err(format!("contender unavailable for `{row_label}`"));
          };
          for _ in 0..iterations {
            black_box(f());
          }
          println!("{row_label} {iterations}");
          return Ok(());
        }
      }
    }
  }
  Err(format!("unknown row `{row_label}`"))
}

enum Mode {
  List,
  Check,
  Measure { rounds: usize, json: String },
  Only { row: String, iterations: u64 },
}

fn parse_args() -> Result<(Mode, Vec<AskedTier>, Vec<WorkloadId>, Option<String>), String> {
  let args: Vec<String> = std::env::args().skip(1).collect();
  let mut list = false;
  let mut check = false;
  let mut rounds: Option<usize> = None;
  let mut json: Option<String> = None;
  let mut only: Option<String> = None;
  let mut iterations: Option<u64> = None;
  let mut tiers: Option<Vec<AskedTier>> = None;
  let mut workloads: Option<Vec<WorkloadId>> = None;
  let mut best: Option<String> = None;

  let mut i = 0;
  while i < args.len() {
    match args[i].as_str() {
      "--list" => list = true,
      "--check" => check = true,
      "--rounds" => {
        i += 1;
        let v = args.get(i).ok_or("--rounds requires a value")?;
        rounds = Some(
          v.parse()
            .map_err(|e| format!("invalid --rounds `{v}`: {e}"))?,
        );
      }
      "--json" => {
        i += 1;
        json = Some(args.get(i).ok_or("--json requires a value")?.clone());
      }
      "--only" => {
        i += 1;
        only = Some(args.get(i).ok_or("--only requires a value")?.clone());
      }
      "--iterations" => {
        i += 1;
        let v = args.get(i).ok_or("--iterations requires a value")?;
        iterations = Some(
          v.parse()
            .map_err(|e| format!("invalid --iterations `{v}`: {e}"))?,
        );
      }
      "--tiers" => {
        i += 1;
        let v = args.get(i).ok_or("--tiers requires a value")?;
        let mut parsed = Vec::new();
        for item in v.split(',').filter(|s| !s.is_empty()) {
          parsed.push(AskedTier::parse(item)?);
        }
        if parsed.is_empty() {
          return Err(String::from("--tiers cannot be empty"));
        }
        tiers = Some(parsed);
      }
      "--workloads" => {
        i += 1;
        let v = args.get(i).ok_or("--workloads requires a value")?;
        let mut parsed = Vec::new();
        for item in v.split(',').filter(|s| !s.is_empty()) {
          parsed.push(WorkloadId::parse(item)?);
        }
        if parsed.is_empty() {
          return Err(String::from("--workloads cannot be empty"));
        }
        workloads = Some(parsed);
      }
      "--best" => {
        i += 1;
        best = Some(args.get(i).ok_or("--best requires a value")?.clone());
      }
      other => return Err(format!("unknown argument `{other}`")),
    }
    i += 1;
  }

  let tiers = tiers.unwrap_or_else(default_tiers);
  let workloads = workloads.unwrap_or_else(|| WorkloadId::ALL.to_vec());
  let mode = if list {
    Mode::List
  } else if check {
    Mode::Check
  } else if let (Some(row), Some(iters)) = (only, iterations) {
    Mode::Only {
      row,
      iterations: iters,
    }
  } else if let (Some(r), Some(j)) = (rounds, json) {
    Mode::Measure { rounds: r, json: j }
  } else {
    return Err(String::from(
      "usage: exit-test --list | --check | --rounds <R> --json <path> [--tiers ...] [--workloads ...] [--best ...] | --only <row> --iterations <n>",
    ));
  };
  Ok((mode, tiers, workloads, best))
}

fn main() {
  let (mode, tiers, workloads, best) = match parse_args() {
    Ok(v) => v,
    Err(e) => {
      eprintln!("{e}");
      std::process::exit(2);
    }
  };

  let host = gather_host_info(best);
  match mode {
    Mode::List => {
      for row in enumerate_rows(&tiers, &workloads) {
        println!("{}", row.label());
      }
    }
    Mode::Check => {
      print_banner(&host);
      if let Err(e) = run_check(&tiers, &workloads) {
        eprintln!("{e}");
        std::process::exit(1);
      }
    }
    Mode::Measure { rounds, json } => {
      print_banner(&host);
      if let Err(e) = run_measure(&tiers, &workloads, rounds, &json, &host) {
        eprintln!("{e}");
        std::process::exit(1);
      }
    }
    Mode::Only { row, iterations } => {
      if let Err(e) = run_only(&row, iterations) {
        eprintln!("{e}");
        std::process::exit(1);
      }
    }
  }
}

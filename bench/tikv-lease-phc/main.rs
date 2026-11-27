// Measures the extra local work of one PHC read on the lease-valid hot path.
// Scope: Linux x86_64, cached snapshot time, shared read-only device descriptor.
use std::{
    env, fs,
    hint::black_box,
    os::fd::AsRawFd,
    sync::{
        atomic::{AtomicU64, Ordering as AtomicOrdering},
        Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};
include!("upstream.rs");
struct RemoteLease {
    expired_time: AtomicU64,
}
#[derive(PartialEq)]
enum LeaseState {
    Valid,
    Expired,
}
#[repr(C)]
#[derive(Default)]
struct KernelTime {
    sec: i64,
    ns: i64,
}
unsafe extern "C" {
    fn clock_gettime(clock: i32, time: *mut KernelTime) -> i32;
}
fn clock(id: i32) -> KernelTime {
    let mut t = KernelTime::default();
    let ret = unsafe { clock_gettime(id, &mut t) };
    if ret != 0 {
        panic!("clock {id}: {}", std::io::Error::last_os_error());
    }
    t
}
fn thread_cpu_ns() -> i64 {
    let t = clock(3);
    t.sec * 1_000_000_000 + t.ns
}
fn monotonic_raw_now() -> Timespec {
    let t = clock(4);
    Timespec::new(t.sec, t.ns as i32)
}

fn run(workers: u32, target: u32, ptp: bool, id: i32, round: usize) {
    let barrier = Arc::new(Barrier::new(workers as usize));
    let lease = RemoteLease {
        expired_time: AtomicU64::new((monotonic_raw_now().sec as u64 + 3600) << TIMESPEC_SEC_SHIFT),
    };
    let mut samples = vec![];
    let mut wall = Duration::ZERO;
    let mut cpu = 0;
    let mut ops = 0;
    thread::scope(|scope| {
        let mut tasks = vec![];
        for worker in 0..workers {
            let gate = barrier.clone();
            let lease = &lease;
            tasks.push(scope.spawn(move || {
                let snap = monotonic_raw_now();
                // Paced arms issue each worker's share in 1ms groups. Saturation arms have fixed work.
                let groups = if target == 0 { 2000 } else { 3000 };
                let mut elapsed_samples = Vec::with_capacity(16000);
                gate.wait();
                let start = Instant::now();
                let init_cpu = thread_cpu_ns();
                let mut n = 0u32;
                for group in 0..groups {
                    let per_group = if target == 0 {
                        100
                    } else {
                        let share = (target / workers) as u64;
                        (((group + 1) as u64 * share) / 1000 - (group as u64 * share) / 1000) as u32
                    };
                    if target != 0 {
                        let deadline = start
                            + Duration::from_micros(
                                group as u64 * 1000 + worker as u64 * 1000 / workers as u64,
                            );
                        if let Some(delay) = deadline.checked_duration_since(Instant::now()) {
                            thread::sleep(delay);
                        }
                    }
                    for _ in 0..per_group {
                        let sample = (n + worker) % 16 == 0;
                        let begin = sample.then(Instant::now);
                        if ptp {
                            black_box(clock(id));
                        }
                        assert!(
                            black_box(lease.inspect(Some(black_box(snap)))) == LeaseState::Valid
                        );
                        if let Some(begin) = begin {
                            elapsed_samples.push(begin.elapsed().as_nanos() as u64);
                        }
                        n += 1;
                    }
                }
                (
                    start.elapsed(),
                    thread_cpu_ns() - init_cpu,
                    n,
                    elapsed_samples,
                )
            }));
        }
        for task in tasks {
            let (elapsed, used_cpu, count, mut times) = task.join().unwrap();
            wall = wall.max(elapsed);
            cpu += used_cpu;
            ops += count;
            samples.append(&mut times);
        }
    });
    samples.sort_unstable();
    let p = |q: usize| samples[(samples.len() * q).div_ceil(100) - 1];
    println!("ROW target={target} threads={workers} ptp={} round={round} ops={ops} elapsed_ns={} cpu_ns={cpu} p50_ns={} p99_ns={} max_ns={}",u8::from(ptp),wall.as_nanos(),p(50),p(99),samples.last().unwrap());
}
fn main() {
    let mut phc = None;
    for entry in fs::read_dir("/sys/class/ptp").into_iter().flatten() {
        let dev = entry.unwrap();
        let name = fs::read_to_string(dev.path().join("clock_name")).unwrap();
        println!("PTP {:?} {}", dev.file_name(), name.trim());
        if name.trim() == "hyperv" {
            phc = Some(fs::File::open(std::path::Path::new("/dev").join(dev.file_name())).unwrap());
        }
    }
    let Some(file) = phc else {
        println!("NO_HYPERV");
        return;
    };
    let id = (!file.as_raw_fd() << 3) | 3;
    black_box(clock(id));
    println!(
        "READABLE cpus={:?} arch={}",
        thread::available_parallelism(),
        env::consts::ARCH
    );
    for (workers, target) in [
        (1, 10_000),
        (4, 50_000),
        (4, 100_000),
        (8, 100_000),
        (1, 0),
        (4, 0),
        (8, 0),
    ] {
        for (round, on) in [false, true, true, false].into_iter().enumerate() {
            run(workers, target, on, id, round);
        }
    }
}

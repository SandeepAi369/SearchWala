// ============================================================================
// SearchWala — Voice typing: a small worker pool for the speech engine
//
// One 320 ms step is several hundred parallel sections of a few microseconds
// each. Waking sleeping threads costs more than that, so workers spin briefly
// between sections and only go to sleep once the step is over. Measured on a
// Ryzen 9700X: sleeping barriers made four threads slower than one.
// ============================================================================

use std::cell::UnsafeCell;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Spins before a worker sleeps: long enough to bridge the single-threaded
/// gaps inside a step, short enough not to burn a core between steps.
const SPINS: u32 = 20_000;

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    job: UnsafeCell<Option<Job>>,
    /// Bumped once per section; workers watch it for new work.
    epoch: AtomicUsize,
    remaining: AtomicUsize,
    panicked: AtomicBool,
    stop: AtomicBool,
    sleep: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `job` is written only by `run` while every worker is idle
// (`remaining == 0`) and read only after the matching `epoch` release.
unsafe impl Sync for Shared {}
// SAFETY: the raw job pointer is only dereferenced while `run` keeps the
// closure alive on its own stack.
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            job: UnsafeCell::new(None),
            epoch: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        let workers = (1..threads.max(1))
            .filter_map(|id| {
                let s = shared.clone();
                std::thread::Builder::new()
                    .name(format!("voice-{id}"))
                    .spawn(move || worker(&s, id))
                    .ok()
            })
            .collect();
        Self { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Call `f(part)` for every part in `0..threads()`, in parallel, and
    /// return once all have finished. `&mut self` rules out nested or
    /// concurrent sections.
    pub fn run(&mut self, f: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            return f(0);
        }
        let s = &*self.shared;
        // SAFETY: only the lifetime is erased. This function does not return
        // or unwind until `remaining` is zero, so no worker can still be
        // using `f` afterwards.
        let job: Job = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f) };
        // SAFETY: all workers are idle here, see `Sync for Shared`.
        unsafe { *s.job.get() = Some(job) };
        s.remaining.store(self.workers.len(), Ordering::Relaxed);
        {
            // Taking the lock closes the gap between a worker's last check
            // and its going to sleep.
            let _g = s.sleep.lock().unwrap_or_else(|e| e.into_inner());
            s.epoch.fetch_add(1, Ordering::Release);
        }
        s.wake.notify_all();

        let mine = catch_unwind(AssertUnwindSafe(|| f(0)));
        while s.remaining.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        // SAFETY: all workers are idle here (`remaining == 0`), so clearing
        // the erased pointer prevents leaving a dangling reference behind.
        unsafe { *s.job.get() = None };
        let worker_panicked = s.panicked.swap(false, Ordering::Relaxed);
        if let Err(p) = mine {
            resume_unwind(p);
        }
        if worker_panicked {
            panic!("a speech worker panicked");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        {
            let _g = self.shared.sleep.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.epoch.fetch_add(1, Ordering::Release);
        }
        self.shared.wake.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

fn worker(s: &Shared, id: usize) {
    let mut seen = 0;
    loop {
        let mut spins = 0;
        while s.epoch.load(Ordering::Acquire) == seen {
            spins += 1;
            if spins < SPINS {
                std::hint::spin_loop();
                continue;
            }
            let mut g = s.sleep.lock().unwrap_or_else(|e| e.into_inner());
            while s.epoch.load(Ordering::Acquire) == seen {
                g = s.wake.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        seen = seen.wrapping_add(1);
        if s.stop.load(Ordering::Relaxed) {
            return;
        }
        // SAFETY: published before the epoch we just observed, and `run`
        // keeps the closure alive until `remaining` reaches zero below.
        if let Some(job) = unsafe { *s.job.get() } {
            if catch_unwind(AssertUnwindSafe(|| unsafe { (*job)(id) })).is_err() {
                s.panicked.store(true, Ordering::Relaxed);
            }
        }
        s.remaining.fetch_sub(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_part_runs_exactly_once_per_section() {
        let mut pool = Pool::new(4);
        let hits: Vec<AtomicUsize> = (0..pool.threads()).map(|_| AtomicUsize::new(0)).collect();
        for round in 0..500 {
            if round % 100 == 0 {
                // Let the workers fall asleep so waking is covered too.
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            pool.run(&|p| {
                hits[p].fetch_add(1, Ordering::Relaxed);
            });
        }
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 500));
    }

    #[test]
    fn a_worker_panic_reaches_the_caller_and_the_pool_survives() {
        let mut pool = Pool::new(3);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&|p| assert!(p != 2, "boom"));
        }));
        assert!(r.is_err());
        let n = AtomicUsize::new(0);
        pool.run(&|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn simultaneous_main_and_worker_panics_do_not_poison_next_run() {
        let mut pool = Pool::new(3);
        let r = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&|p| {
                if p == 0 || p == 2 {
                    panic!("dual boom {p}");
                }
            });
        }));
        assert!(r.is_err());
        let n = AtomicUsize::new(0);
        pool.run(&|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 3);
    }
}

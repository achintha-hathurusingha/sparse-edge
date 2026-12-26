//! A small pool of worker threads that stay alive between calls.
//!
//! Starting new threads for every block is slow, and the operating system often puts a new thread on the core that
//! started it. Permanent workers settle on their own cores.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

type Job = *const (dyn Fn(usize) + Sync);

struct Inner {
    job: UnsafeCell<Option<Job>>,
    round: AtomicUsize, // goes up by one for each job
    left: AtomicUsize,  // workers still running the current job
    stop: AtomicBool,
}
// SAFETY: `job` is written only in `Pool::run` while no worker is active, and published by the Release on `round`.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

pub struct Pool {
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
    restore: Option<CpuSet>, // what the caller could use before it was pinned
}

/// The set of CPUs a thread may use (Linux only).
#[derive(Clone, Copy)]
struct CpuSet([u64; 16]); // room for 1024 CPUs, the size of the C library's cpu_set_t

#[cfg(target_os = "linux")]
extern "C" {
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
}

impl CpuSet {
    /// The CPUs this thread may use, or `None` where we cannot find out.
    fn current() -> Option<Self> {
        #[cfg(target_os = "linux")]
        {
            let mut m = [0u64; 16];
            // SAFETY: valid pointer and its true size; pid 0 means "this thread". Some systems return a byte count.
            if unsafe { sched_getaffinity(0, 128, m.as_mut_ptr()) } >= 0 {
                return Some(CpuSet(m));
            }
        }
        None
    }

    /// Only the `i`-th CPU of this set, wrapping round if there are more threads than CPUs.
    fn only(&self, i: usize) -> Self {
        let cpus: Vec<usize> = (0..1024).filter(|c| self.0[c / 64] >> (c % 64) & 1 == 1).collect();
        let mut one = [0u64; 16];
        let cpu = cpus[i % cpus.len()];
        one[cpu / 64] = 1 << (cpu % 64);
        CpuSet(one)
    }

    /// Moves the calling thread onto this set.
    fn apply(&self) {
        #[cfg(target_os = "linux")]
        // SAFETY: valid pointer and its true size. A failure is harmless: the thread just stays unpinned.
        unsafe {
            sched_setaffinity(0, 128, self.0.as_ptr());
        }
    }
}

/// If a job panics, the other threads would wait for it forever. Stop the program with a clear message instead.
struct AbortOnPanic;
impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        if thread::panicking() {
            eprintln!("sparse-edge: a worker thread panicked");
            std::process::abort();
        }
    }
}

/// Waits until `done()` is true: busy-waits briefly for speed, then lets other programs use the core.
fn wait_until(done: impl Fn() -> bool) {
    let mut spins = 0u32;
    while !done() {
        spins += 1;
        if spins < 20_000 {
            std::hint::spin_loop()
        } else {
            thread::yield_now()
        }
    }
}

impl Pool {
    /// A pool that runs jobs on `threads` threads: the caller plus `threads - 1` workers.
    pub fn new(threads: usize) -> Self {
        Self::build(threads, false)
    }

    /// Like `new`, but fixes every thread, including the caller, to its own CPU so that two never share one. Use it on
    /// the thread that will call `run`. Dropping the pool lets the caller move freely again.
    pub fn pinned(threads: usize) -> Self {
        Self::build(threads, true)
    }

    fn build(threads: usize, pin: bool) -> Self {
        assert!(threads > 0, "need at least one thread");
        let cpus = if pin { CpuSet::current() } else { None };
        let inner = Arc::new(Inner {
            job: UnsafeCell::new(None),
            round: AtomicUsize::new(0),
            left: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
        });
        let workers = (1..threads)
            .map(|id| {
                let inner = inner.clone();
                thread::spawn(move || {
                    if let Some(set) = cpus {
                        set.only(id).apply();
                    }
                    let mut seen = 0;
                    loop {
                        let mut spins = 0u32;
                        while inner.round.load(Acquire) == seen {
                            spins += 1;
                            if spins < 20_000 {
                                std::hint::spin_loop()
                            } else {
                                thread::park()
                            }
                        }
                        seen += 1;
                        if inner.stop.load(Relaxed) {
                            return;
                        }
                        let _guard = AbortOnPanic;
                        // SAFETY: `run` keeps the job alive until `left` reaches zero.
                        unsafe { (*(*inner.job.get()).unwrap())(id) };
                        inner.left.fetch_sub(1, Release);
                    }
                })
            })
            .collect();
        if let Some(set) = cpus {
            set.only(0).apply();
        }
        Pool { inner, workers, restore: cpus }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Calls `f(0)`, `f(1)`, ... at the same time, one per thread, and returns when all have finished.
    pub fn run(&mut self, f: &(dyn Fn(usize) + Sync)) {
        let _guard = AbortOnPanic;
        // SAFETY: only the lifetime changes. This function does not return until every worker is done with `f`.
        let job = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(f) };
        // SAFETY: `&mut self`, and the last `run` waited for all workers, so nobody is reading `job`.
        unsafe { *self.inner.job.get() = Some(job) };
        self.inner.left.store(self.workers.len(), Relaxed);
        self.wake();
        f(0);
        wait_until(|| self.inner.left.load(Acquire) == 0);
    }

    /// Hands one item to each thread and calls `f(thread, item)`. There must not be more items than threads.
    pub fn run_with<T: Send>(&mut self, items: impl Iterator<Item = T>, f: impl Fn(usize, T) + Sync) {
        let items: Vec<_> = items.map(|i| Mutex::new(Some(i))).collect(); // each lock is taken once, so nobody waits
        assert!(items.len() <= self.threads(), "more work items than threads");
        self.run(&|t| {
            if let Some(item) = items.get(t).and_then(|i| i.lock().unwrap().take()) {
                f(t, item);
            }
        });
    }

    fn wake(&self) {
        self.inner.round.fetch_add(1, Release);
        self.workers.iter().for_each(|w| w.thread().unpark());
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.stop.store(true, Relaxed);
        self.wake();
        self.workers.drain(..).for_each(|w| drop(w.join()));
        if let Some(set) = self.restore {
            set.apply();
        }
    }
}

/// A meeting point: everyone waits until all `n` threads arrive. Returns true for exactly one of them.
pub struct Barrier {
    n: usize,
    arrived: AtomicUsize,
    round: AtomicUsize,
}

impl Barrier {
    pub fn new(n: usize) -> Self {
        Barrier { n, arrived: AtomicUsize::new(0), round: AtomicUsize::new(0) }
    }

    pub fn wait(&self) -> bool {
        let round = self.round.load(Acquire);
        if self.arrived.fetch_add(1, AcqRel) + 1 == self.n {
            self.arrived.store(0, Relaxed);
            self.round.store(round + 1, Release);
            return true;
        }
        wait_until(|| self.round.load(Acquire) != round);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_thread_runs_every_job_once() {
        for mut pool in [Pool::new(1), Pool::new(4), Pool::pinned(3)] {
            let hits: Vec<_> = (0..pool.threads()).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..500 {
                pool.run(&|t| {
                    hits[t].fetch_add(1, Relaxed);
                });
            }
            assert!(hits.iter().all(|h| h.load(Relaxed) == 500));
        }
    }

    #[test]
    fn barrier_picks_one_leader_each_round() {
        let (mut pool, barrier, leaders) = (Pool::new(4), Barrier::new(4), AtomicUsize::new(0));
        pool.run(&|_| {
            for _ in 0..300 {
                leaders.fetch_add(barrier.wait() as usize, Relaxed);
            }
        });
        assert_eq!(leaders.load(Relaxed), 300);
    }

    #[test]
    fn pinning_is_undone_when_the_pool_is_dropped() {
        let before = CpuSet::current().map(|s| s.0);
        drop(Pool::pinned(2));
        assert_eq!(before, CpuSet::current().map(|s| s.0));
    }
}

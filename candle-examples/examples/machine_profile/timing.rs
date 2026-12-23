//! Repeated timing with warm-up, adaptive repetition count and a median headline.

use crate::schema::Sample;
use anyhow::Result;
use candle::Device;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct Timer {
    pub warmup: usize,
    pub min_reps: usize,
    pub max_reps: usize,
    pub target: Duration,
}

impl Timer {
    /// Time `f` on `dev`: each repetition enqueues the work and waits for the device, so the
    /// sample includes launch latency the way a real forward pays it. The result of `f` is
    /// dropped after the clock stops.
    pub fn time<R, F: FnMut() -> Result<R>>(&self, dev: &Device, f: F) -> Result<Sample> {
        self.time_with(f, || Ok(dev.synchronize()?))
    }

    /// Same as [`time`] with an explicit synchronisation.
    pub fn time_with<R, F, S>(&self, mut f: F, mut sync: S) -> Result<Sample>
    where
        F: FnMut() -> Result<R>,
        S: FnMut() -> Result<()>,
    {
        for _ in 0..self.warmup {
            let out = f()?;
            sync()?;
            drop(out);
        }
        let mut times = Vec::with_capacity(self.min_reps);
        let begin = Instant::now();
        while times.len() < self.max_reps
            && (times.len() < self.min_reps || begin.elapsed() < self.target)
        {
            let t0 = Instant::now();
            let out = f()?;
            sync()?;
            times.push(t0.elapsed().as_secs_f64() * 1e6);
            drop(out);
        }
        Ok(summarize(times))
    }

    /// Queue `k` launches per repetition and synchronise once; the sample is per launch.
    /// For kernels too small to time one at a time.
    pub fn time_batched<R, F: FnMut() -> Result<R>>(
        &self,
        dev: &Device,
        k: usize,
        mut f: F,
    ) -> Result<Sample> {
        let mut outs = Vec::with_capacity(k);
        for _ in 0..self.warmup {
            for _ in 0..k {
                outs.push(f()?);
            }
            dev.synchronize()?;
            outs.clear();
        }
        let mut times = Vec::with_capacity(self.min_reps);
        let begin = Instant::now();
        while times.len() < self.max_reps
            && (times.len() < self.min_reps || begin.elapsed() < self.target)
        {
            let t0 = Instant::now();
            for _ in 0..k {
                outs.push(f()?);
            }
            dev.synchronize()?;
            times.push(t0.elapsed().as_secs_f64() * 1e6 / k as f64);
            outs.clear();
        }
        Ok(summarize(times))
    }
}

fn summarize(mut times: Vec<f64>) -> Sample {
    if times.is_empty() {
        return Sample::default();
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = times.len();
    let median = if n % 2 == 1 {
        times[n / 2]
    } else {
        (times[n / 2 - 1] + times[n / 2]) / 2.0
    };
    let mean = times.iter().sum::<f64>() / n as f64;
    let var = times.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / n as f64;
    Sample {
        median_us: median,
        min_us: times[0],
        mean_us: mean,
        stddev_us: var.sqrt(),
        reps: n,
    }
}

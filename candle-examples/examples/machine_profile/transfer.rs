//! Host to device, device to host and device to device copies.

use crate::schema::{gbps, MachineProfile, TransferEntry};
use crate::timing::Timer;
use anyhow::Result;
use candle::{Device, Tensor};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;

pub fn sizes(quick: bool) -> Vec<u64> {
    if quick {
        vec![64 * KIB, 16 * MIB, 256 * MIB]
    } else {
        vec![4 * KIB, 64 * KIB, MIB, 16 * MIB, 256 * MIB, 1024 * MIB]
    }
}

fn push(
    out: &mut MachineProfile,
    direction: &str,
    bytes: u64,
    sample: crate::schema::Sample,
    host_overhead_us: Option<f64>,
) {
    let net_us = sample.median_us - host_overhead_us.unwrap_or(0.0);
    let g = gbps(bytes, net_us.max(0.01));
    eprintln!(
        "transfer {direction:<4} {:>8} KiB {:>10.1} us {:>8.1} GB/s",
        bytes / KIB,
        sample.median_us,
        g
    );
    out.transfer.push(TransferEntry {
        direction: direction.to_string(),
        bytes,
        sample,
        host_overhead_us,
        gbps: g,
    });
}

pub fn run(
    dev: &Device,
    timer: &Timer,
    quick: bool,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    if dev.is_cpu() {
        out.skip("transfer", "all", "cpu device");
        return Ok(());
    }
    let host_dev = Device::Cpu;
    for bytes in sizes(quick) {
        if bytes * 3 > budget {
            out.skip("transfer", format!("{} KiB", bytes / KIB), "budget");
            continue;
        }
        let n = (bytes / 4) as usize;
        let host: Vec<f32> = (0..n).map(|i| i as f32).collect();

        // The clone is part of what from_vec costs the caller; time it alone to split it out.
        let clone = timer.time(&host_dev, || Ok(std::hint::black_box(host.clone())))?;
        let s = timer.time(dev, || Ok(Tensor::from_vec(host.clone(), n, dev)?))?;
        push(out, "h2d", bytes, s, Some(clone.median_us));

        let t = Tensor::from_vec(host, n, dev)?;
        let s = timer.time(dev, || Ok(t.to_vec1::<f32>()?))?;
        push(out, "d2h", bytes, s, None);

        let s = timer.time(dev, || Ok(t.copy()?))?;
        push(out, "d2d", bytes, s, None);
    }
    Ok(())
}

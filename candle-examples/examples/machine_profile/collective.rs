//! NCCL all-reduce bandwidth, the number that decides whether data parallel training can
//! hide its gradient reduction behind the backward pass.
//!
//! Single node: one process drives every visible GPU through `Comm::from_devices`.
//! Several nodes: one process per rank; rank 0 writes the NCCL id to a file on a shared
//! filesystem and the others wait for it. Only rank 0 records results.

use crate::schema::{gbps, Collective, CollectiveEntry, MachineProfile};
use crate::timing::Timer;
use anyhow::{anyhow, Context, Result};
use candle::cuda::cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use candle::cuda::cudarc::nccl::result::{group_end, group_start};
use candle::cuda::cudarc::nccl::safe::{Comm, Id, ReduceOp};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;

pub struct CollectiveArgs<'a> {
    pub world_size: Option<usize>,
    pub rank: usize,
    pub id_file: &'a Path,
    pub quick: bool,
}

fn sizes(quick: bool) -> Vec<u64> {
    if quick {
        vec![MIB, 64 * MIB, 512 * MIB]
    } else {
        vec![
            KIB,
            64 * KIB,
            MIB,
            16 * MIB,
            64 * MIB,
            256 * MIB,
            1024 * MIB,
        ]
    }
}

fn nccl<T>(r: std::result::Result<T, impl std::fmt::Debug>) -> Result<T> {
    r.map_err(|e| anyhow!("nccl: {e:?}"))
}

fn record(
    timer: &Timer,
    world: usize,
    bytes: u64,
    mut step: impl FnMut() -> Result<()>,
    mut sync: impl FnMut() -> Result<()>,
) -> Result<CollectiveEntry> {
    let sample = timer.time_with(&mut step, &mut sync)?;
    let algbw = gbps(bytes, sample.median_us);
    let busbw = algbw * 2.0 * (world as f64 - 1.0) / world as f64;
    eprintln!(
        "all_reduce {:>8} KiB {:>10.1} us algbw {:>7.1} GB/s busbw {:>7.1} GB/s",
        bytes / KIB,
        sample.median_us,
        algbw,
        busbw
    );
    Ok(CollectiveEntry {
        op: "all_reduce".to_string(),
        dtype: "f32".to_string(),
        bytes,
        sample,
        algbw_gbps: algbw,
        busbw_gbps: busbw,
    })
}

fn buffers(stream: &Arc<CudaStream>, count: usize) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
    let src = stream.memcpy_stod(&vec![1f32; count])?;
    let dst = stream.alloc_zeros::<f32>(count)?;
    Ok((src, dst))
}

pub fn run(
    args: &CollectiveArgs,
    timer: &Timer,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    let local = CudaContext::device_count()? as usize;
    let world = args.world_size.unwrap_or(local);
    if world < 2 {
        out.skip(
            "collective",
            "all_reduce",
            "one GPU visible and no --world-size",
        );
        return Ok(());
    }
    if world <= local {
        run_single_process(timer, world, args.quick, budget, out)
    } else {
        run_multi_process(args, timer, world, local, budget, out)
    }
}

fn run_single_process(
    timer: &Timer,
    world: usize,
    quick: bool,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    let streams: Vec<Arc<CudaStream>> = (0..world)
        .map(|i| Ok(CudaContext::new(i)?.default_stream()))
        .collect::<Result<_>>()?;
    let comms = nccl(Comm::from_devices(streams.clone()))?;
    let mut entries = Vec::new();
    for bytes in sizes(quick) {
        if bytes * 2 > budget {
            out.skip("collective", format!("{} KiB", bytes / KIB), "budget");
            continue;
        }
        let count = (bytes / 4) as usize;
        let mut bufs = streams
            .iter()
            .map(|s| buffers(s, count))
            .collect::<Result<Vec<_>>>()?;
        let step = || -> Result<()> {
            nccl(group_start())?;
            for (comm, (src, dst)) in comms.iter().zip(bufs.iter_mut()) {
                nccl(comm.all_reduce(src, dst, &ReduceOp::Sum))?;
            }
            nccl(group_end())?;
            Ok(())
        };
        let sync = || -> Result<()> {
            for s in &streams {
                s.synchronize()?;
            }
            Ok(())
        };
        entries.push(record(timer, world, bytes, step, sync)?);
    }
    out.collective = Some(Collective {
        world_size: world,
        mode: "single_process".to_string(),
        entries,
    });
    Ok(())
}

fn read_id(path: &Path) -> Result<Id> {
    let deadline = Instant::now() + Duration::from_secs(120);
    let bytes = loop {
        match std::fs::read(path) {
            Ok(b) if b.len() == 128 => break b,
            _ if Instant::now() > deadline => {
                anyhow::bail!("timed out waiting for the NCCL id file {}", path.display())
            }
            _ => std::thread::sleep(Duration::from_millis(100)),
        }
    };
    let mut internal = [0 as std::ffi::c_char; 128];
    for (dst, src) in internal.iter_mut().zip(bytes.iter()) {
        *dst = *src as std::ffi::c_char;
    }
    Ok(Id::uninit(internal))
}

fn write_id(path: &Path, id: &Id) -> Result<()> {
    let bytes: Vec<u8> = id.internal().iter().map(|&c| c as u8).collect();
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn run_multi_process(
    args: &CollectiveArgs,
    timer: &Timer,
    world: usize,
    local: usize,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    let rank = args.rank;
    anyhow::ensure!(
        rank < world,
        "--rank {rank} is not below --world-size {world}"
    );
    let stream = CudaContext::new(rank % local.max(1))?.default_stream();
    let id = if rank == 0 {
        let id = nccl(Id::new())?;
        write_id(args.id_file, &id)
            .with_context(|| format!("writing the NCCL id to {}", args.id_file.display()))?;
        id
    } else {
        read_id(args.id_file)?
    };
    // from_rank returns once every rank has joined, so the file has been read by then.
    let comm = nccl(Comm::from_rank(stream.clone(), rank, world, id))?;
    if rank == 0 {
        let _ = std::fs::remove_file(args.id_file);
    }
    let mut entries = Vec::new();
    for bytes in sizes(args.quick) {
        if bytes * 2 > budget {
            out.skip("collective", format!("{} KiB", bytes / KIB), "budget");
            continue;
        }
        let count = (bytes / 4) as usize;
        let (src, mut dst) = buffers(&stream, count)?;
        let step = || -> Result<()> {
            nccl(comm.all_reduce(&src, &mut dst, &ReduceOp::Sum))?;
            Ok(())
        };
        let sync = || -> Result<()> {
            stream.synchronize()?;
            Ok(())
        };
        entries.push(record(timer, world, bytes, step, sync)?);
    }
    if rank == 0 {
        out.collective = Some(Collective {
            world_size: world,
            mode: "multi_process".to_string(),
            entries,
        });
    } else {
        eprintln!("rank {rank} done; only rank 0 writes the profile");
    }
    Ok(())
}

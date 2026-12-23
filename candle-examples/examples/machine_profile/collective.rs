//! NCCL bandwidth: all-reduce, which decides whether data parallel training can hide its
//! gradient reduction behind the backward pass, and all-to-all, which decides whether
//! experts can live on different ranks. Expert parallel dispatch moves
//! `tokens * top_k * d_model` bytes per mixture of experts layer in each direction, so the
//! preset's dispatch message is measured next to the size grid.
//!
//! Single node: one process drives every visible GPU through `Comm::from_devices`.
//! Several nodes: one process per rank; rank 0 writes the NCCL id to a file on a shared
//! filesystem and the others wait for it. Only rank 0 records results.
//!
//! Bus bandwidth follows nccl-tests: `algbw * 2 (n - 1) / n` for all-reduce and
//! `algbw * (n - 1) / n` for all-to-all, where algbw is bytes per rank over time.

use crate::schema::{gbps, Collective, CollectiveEntry, MachineProfile, ModelShape};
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    AllReduce,
    AllToAll,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::AllReduce => "all_reduce",
            Self::AllToAll => "all_to_all",
        }
    }

    fn bus_factor(self, world: usize) -> f64 {
        let n = world as f64;
        match self {
            Self::AllReduce => 2.0 * (n - 1.0) / n,
            Self::AllToAll => (n - 1.0) / n,
        }
    }
}

/// One measurement: the op, the bytes each rank holds, and a label for the MoE message.
struct Case {
    kind: Kind,
    bytes: u64,
    label: &'static str,
}

fn cases(model: &ModelShape, world: usize, quick: bool) -> Vec<Case> {
    let grid: Vec<u64> = if quick {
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
    };
    let mut v = Vec::new();
    for &bytes in &grid {
        v.push(Case {
            kind: Kind::AllReduce,
            bytes,
            label: "",
        });
    }
    let align = 4 * world as u64;
    for &bytes in &grid {
        // Every rank's buffer is split in `world` chunks, so keep chunks whole.
        let bytes = bytes / align * align;
        if bytes > 0 {
            v.push(Case {
                kind: Kind::AllToAll,
                bytes,
                label: "",
            });
        }
    }
    if let Some(top_k) = model.top_k {
        // The dispatch of one MoE layer in bf16: every routed token copy leaves its rank.
        let tokens = model.seq * model.batch;
        let bytes = (tokens * top_k * model.d_model * 2) as u64;
        v.push(Case {
            kind: Kind::AllToAll,
            bytes: bytes.div_ceil(align) * align,
            label: "moe_dispatch",
        });
    }
    v
}

fn nccl<T>(r: std::result::Result<T, impl std::fmt::Debug>) -> Result<T> {
    r.map_err(|e| anyhow!("nccl: {e:?}"))
}

fn record(
    timer: &Timer,
    world: usize,
    case: &Case,
    mut step: impl FnMut() -> Result<()>,
    mut sync: impl FnMut() -> Result<()>,
) -> Result<CollectiveEntry> {
    let sample = timer.time_with(&mut step, &mut sync)?;
    let algbw = gbps(case.bytes, sample.median_us);
    let busbw = algbw * case.kind.bus_factor(world);
    eprintln!(
        "{:<10} {:<13} {:>8} KiB {:>10.1} us algbw {:>7.1} GB/s busbw {:>7.1} GB/s",
        case.kind.name(),
        case.label,
        case.bytes / KIB,
        sample.median_us,
        algbw,
        busbw
    );
    Ok(CollectiveEntry {
        op: case.kind.name().to_string(),
        label: case.label.to_string(),
        dtype: "f32".to_string(),
        bytes: case.bytes,
        sample,
        algbw_gbps: algbw,
        busbw_gbps: busbw,
    })
}

fn buffers(stream: &Arc<CudaStream>, count: usize) -> Result<(CudaSlice<f32>, CudaSlice<f32>)> {
    let src = stream.clone_htod(&vec![1f32; count])?;
    let dst = stream.alloc_zeros::<f32>(count)?;
    Ok((src, dst))
}

/// Chunk `peer` of a buffer split evenly over the ranks.
fn chunk(peer: usize, count: usize, world: usize) -> std::ops::Range<usize> {
    let per = count / world;
    peer * per..(peer + 1) * per
}

/// Enqueues one rank's share of an all-to-all: chunk `p` of `src` goes to peer `p`, chunk
/// `p` of `dst` is filled by peer `p`. Must run inside a NCCL group.
fn all_to_all_rank(
    comm: &Comm,
    src: &CudaSlice<f32>,
    dst: &mut CudaSlice<f32>,
    world: usize,
) -> Result<()> {
    let count = src.len();
    for peer in 0..world {
        let r = chunk(peer, count, world);
        nccl(comm.send(&src.slice(r.clone()), peer as i32))?;
        nccl(comm.recv(&mut dst.slice_mut(r), peer as i32))?;
    }
    Ok(())
}

pub fn run(
    args: &CollectiveArgs,
    timer: &Timer,
    model: &ModelShape,
    budget: u64,
    out: &mut MachineProfile,
) -> Result<()> {
    let local = CudaContext::device_count()? as usize;
    let world = args.world_size.unwrap_or(local);
    if world < 2 {
        out.skip(
            "collective",
            "all_reduce, all_to_all",
            "one GPU visible and no --world-size",
        );
        return Ok(());
    }
    if world <= local {
        run_single_process(timer, model, world, args.quick, budget, out)
    } else {
        run_multi_process(args, timer, model, world, local, budget, out)
    }
}

fn run_single_process(
    timer: &Timer,
    model: &ModelShape,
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
    for case in cases(model, world, quick) {
        if case.bytes * 2 > budget {
            out.skip(
                "collective",
                format!("{} {} KiB", case.kind.name(), case.bytes / KIB),
                "budget",
            );
            continue;
        }
        let count = (case.bytes / 4) as usize;
        let mut bufs = streams
            .iter()
            .map(|s| buffers(s, count))
            .collect::<Result<Vec<_>>>()?;
        let step = || -> Result<()> {
            nccl(group_start())?;
            for (comm, (src, dst)) in comms.iter().zip(bufs.iter_mut()) {
                match case.kind {
                    Kind::AllReduce => {
                        nccl(comm.all_reduce(src, dst, &ReduceOp::Sum))?;
                    }
                    Kind::AllToAll => all_to_all_rank(comm, src, dst, world)?,
                }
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
        entries.push(record(timer, world, &case, step, sync)?);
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
    // c_char is i8 on x86 and u8 on aarch64, so go through the byte representation.
    let mut internal = [0 as std::ffi::c_char; 128];
    for (dst, src) in internal.iter_mut().zip(bytes.iter()) {
        *dst = std::ffi::c_char::from_ne_bytes([*src]);
    }
    Ok(Id::uninit(internal))
}

fn write_id(path: &Path, id: &Id) -> Result<()> {
    let bytes: Vec<u8> = id.internal().iter().map(|c| c.to_ne_bytes()[0]).collect();
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn run_multi_process(
    args: &CollectiveArgs,
    timer: &Timer,
    model: &ModelShape,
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
    for case in cases(model, world, args.quick) {
        if case.bytes * 2 > budget {
            out.skip(
                "collective",
                format!("{} {} KiB", case.kind.name(), case.bytes / KIB),
                "budget",
            );
            continue;
        }
        let count = (case.bytes / 4) as usize;
        let (src, mut dst) = buffers(&stream, count)?;
        let step = || -> Result<()> {
            match case.kind {
                Kind::AllReduce => {
                    nccl(comm.all_reduce(&src, &mut dst, &ReduceOp::Sum))?;
                }
                Kind::AllToAll => {
                    nccl(group_start())?;
                    all_to_all_rank(&comm, &src, &mut dst, world)?;
                    nccl(group_end())?;
                }
            }
            Ok(())
        };
        let sync = || -> Result<()> {
            stream.synchronize()?;
            Ok(())
        };
        entries.push(record(timer, world, &case, step, sync)?);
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

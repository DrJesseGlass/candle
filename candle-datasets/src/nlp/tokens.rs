//! Pre-tokenized text as memory-mapped shards, with deterministic sharded batching.
//!
//! A shard is a small header followed by little-endian `u16` or `u32` token ids:
//!
//! ```text
//! offset  size  field
//! 0       4     magic "CTOK"
//! 4       4     version (1)
//! 8       4     token width in bytes (2 or 4)
//! 12      4     reserved
//! 16      8     token count
//! 24      8     reserved
//! ```
//!
//! Headerless files of `u16` tokens, as written by the llama2.c tools, open with
//! [`TokenFile::open_raw`].
//!
//! [`TokenDataset::batches`] cuts every shard into windows of `seq_len + 1` tokens, walks
//! them in a seeded pseudo-random order that is the same on every process, and gives rank
//! `r` of `w` every `w`-th window. The permutation is a Feistel network over the window
//! index, so no per-window state is kept however large the corpus.

use candle::{Device, Result, Tensor};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 4] = b"CTOK";
pub const HEADER_BYTES: usize = 32;
const VERSION: u32 = 1;

/// One memory-mapped shard.
pub struct TokenFile {
    mmap: memmap2::Mmap,
    width: usize,
    count: usize,
    data_offset: usize,
}

impl TokenFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        if mmap.len() < HEADER_BYTES || &mmap[..4] != MAGIC {
            candle::bail!("{} is not a CTOK token file", path.display())
        }
        let u32_at = |o: usize| u32::from_le_bytes(mmap[o..o + 4].try_into().unwrap());
        let version = u32_at(4);
        if version != VERSION {
            candle::bail!(
                "{}: unsupported token file version {version}",
                path.display()
            )
        }
        let width = u32_at(8) as usize;
        if width != 2 && width != 4 {
            candle::bail!("{}: token width {width} is not 2 or 4", path.display())
        }
        let count = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        if HEADER_BYTES + count * width > mmap.len() {
            candle::bail!(
                "{}: header claims {count} tokens but the file holds {}",
                path.display(),
                (mmap.len() - HEADER_BYTES) / width
            )
        }
        Ok(Self {
            mmap,
            width,
            count,
            data_offset: HEADER_BYTES,
        })
    }

    /// A headerless file of little-endian tokens of `width` bytes.
    pub fn open_raw<P: AsRef<Path>>(path: P, width: usize) -> Result<Self> {
        if width != 2 && width != 4 {
            candle::bail!("token width {width} is not 2 or 4")
        }
        let file = std::fs::File::open(path)?;
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let count = mmap.len() / width;
        Ok(Self {
            mmap,
            width,
            count,
            data_offset: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn width(&self) -> usize {
        self.width
    }

    /// Copies `out.len()` tokens starting at `start`.
    pub fn read_into(&self, start: usize, out: &mut [u32]) {
        let bytes = &self.mmap[self.data_offset + start * self.width..];
        match self.width {
            2 => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as u32;
                }
            }
            _ => {
                for (i, o) in out.iter_mut().enumerate() {
                    *o = u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
                }
            }
        }
    }
}

/// Writes a shard; the count is filled in by [`TokenWriter::finish`].
pub struct TokenWriter {
    file: std::io::BufWriter<std::fs::File>,
    width: usize,
    count: u64,
}

impl TokenWriter {
    pub fn create<P: AsRef<Path>>(path: P, width: usize) -> Result<Self> {
        if width != 2 && width != 4 {
            candle::bail!("token width {width} is not 2 or 4")
        }
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        let mut header = [0u8; HEADER_BYTES];
        header[..4].copy_from_slice(MAGIC);
        header[4..8].copy_from_slice(&VERSION.to_le_bytes());
        header[8..12].copy_from_slice(&(width as u32).to_le_bytes());
        file.write_all(&header)?;
        Ok(Self {
            file,
            width,
            count: 0,
        })
    }

    pub fn write(&mut self, tokens: &[u32]) -> Result<()> {
        match self.width {
            2 => {
                for &t in tokens {
                    if t > u16::MAX as u32 {
                        candle::bail!("token {t} does not fit in two bytes")
                    }
                    self.file.write_all(&(t as u16).to_le_bytes())?;
                }
            }
            _ => {
                for &t in tokens {
                    self.file.write_all(&t.to_le_bytes())?;
                }
            }
        }
        self.count += tokens.len() as u64;
        Ok(())
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    /// Writes the count into the header and returns it.
    pub fn finish(mut self) -> Result<u64> {
        self.file.flush()?;
        let file = self.file.get_mut();
        file.seek(SeekFrom::Start(16))?;
        file.write_all(&self.count.to_le_bytes())?;
        file.flush()?;
        Ok(self.count)
    }
}

/// Reads the header of a shard without mapping it.
pub fn token_count<P: AsRef<Path>>(path: P) -> Result<u64> {
    let mut file = std::fs::File::open(path)?;
    let mut header = [0u8; HEADER_BYTES];
    file.read_exact(&mut header)?;
    if &header[..4] != MAGIC {
        candle::bail!("not a CTOK token file")
    }
    Ok(u64::from_le_bytes(header[16..24].try_into().unwrap()))
}

/// Training and validation shards.
pub struct TokenDataset {
    train: Vec<TokenFile>,
    valid: Vec<TokenFile>,
}

impl TokenDataset {
    pub fn new(train: Vec<TokenFile>, valid: Vec<TokenFile>) -> Self {
        Self { train, valid }
    }

    /// Every `.ctok` file in `dir`; a file whose name contains `val` is validation data.
    pub fn from_dir<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let dir = dir.as_ref();
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "ctok"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            candle::bail!("no .ctok files in {}", dir.display())
        }
        let (mut train, mut valid) = (Vec::new(), Vec::new());
        for p in paths {
            let is_valid = p
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("val"));
            let f = TokenFile::open(&p)?;
            if is_valid {
                valid.push(f)
            } else {
                train.push(f)
            }
        }
        Ok(Self { train, valid })
    }

    pub fn train_tokens(&self) -> usize {
        self.train.iter().map(|f| f.len()).sum()
    }

    pub fn valid_tokens(&self) -> usize {
        self.valid.iter().map(|f| f.len()).sum()
    }

    pub fn train_shards(&self) -> usize {
        self.train.len()
    }

    pub fn valid_shards(&self) -> usize {
        self.valid.len()
    }

    /// Batches from the training or validation split. Training batches never end: when
    /// the windows run out a new epoch starts in a different order. Validation batches
    /// stop after one pass.
    pub fn batches(&self, valid: bool, cfg: BatchConfig) -> Result<Batches<'_>> {
        let files = if valid { &self.valid } else { &self.train };
        Batches::new(files, cfg, !valid)
    }
}

#[derive(Debug, Clone)]
pub struct BatchConfig {
    pub batch_size: usize,
    pub seq_len: usize,
    pub rank: usize,
    pub world_size: usize,
    pub seed: u64,
    pub device: Device,
}

impl BatchConfig {
    pub fn new(batch_size: usize, seq_len: usize, device: Device) -> Self {
        Self {
            batch_size,
            seq_len,
            rank: 0,
            world_size: 1,
            seed: 0,
            device,
        }
    }
}

/// Position of the first window of each shard in the global window index.
struct WindowIndex {
    starts: Vec<usize>,
    total: usize,
}

impl WindowIndex {
    fn new(files: &[TokenFile], seq_len: usize) -> Self {
        let mut starts = Vec::with_capacity(files.len());
        let mut total = 0;
        for f in files {
            starts.push(total);
            total += f.len().saturating_sub(1) / seq_len;
        }
        Self { starts, total }
    }

    /// Shard and token offset of global window `w`.
    fn locate(&self, w: usize, seq_len: usize) -> (usize, usize) {
        let shard = match self.starts.binary_search(&w) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        (shard, (w - self.starts[shard]) * seq_len)
    }
}

fn mix(mut x: u64) -> u64 {
    // splitmix64 finaliser
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// A keyed permutation of `0..n`: a four round Feistel network over the smallest even
/// bit width that holds `n`, cycle-walked back into range.
struct Permutation {
    n: usize,
    half_bits: u32,
    keys: [u64; 4],
}

impl Permutation {
    fn new(n: usize, seed: u64) -> Self {
        let bits = (usize::BITS - n.max(2).saturating_sub(1).leading_zeros()).max(2);
        let half_bits = bits.div_ceil(2);
        let keys = [
            mix(seed),
            mix(seed.wrapping_add(1)),
            mix(seed.wrapping_add(2)),
            mix(seed.wrapping_add(3)),
        ];
        Self { n, half_bits, keys }
    }

    fn round(&self, x: u64) -> u64 {
        let mask = (1u64 << self.half_bits) - 1;
        let (mut l, mut r) = (x >> self.half_bits, x & mask);
        for k in self.keys {
            let f = mix(r ^ k) & mask;
            let nl = r;
            r = l ^ f;
            l = nl;
        }
        (l << self.half_bits) | r
    }

    fn apply(&self, i: usize) -> usize {
        let mut x = i as u64;
        loop {
            x = self.round(x);
            if (x as usize) < self.n {
                return x as usize;
            }
        }
    }
}

/// Iterator over `(input, target)` batches of shape `(batch_size, seq_len)` in `u32`.
pub struct Batches<'a> {
    files: &'a [TokenFile],
    index: WindowIndex,
    cfg: BatchConfig,
    endless: bool,
    epoch: u64,
    perm: Permutation,
    /// Next position of this rank within the epoch.
    cursor: usize,
    buf: Vec<u32>,
}

impl<'a> Batches<'a> {
    fn new(files: &'a [TokenFile], cfg: BatchConfig, endless: bool) -> Result<Self> {
        if cfg.world_size == 0 || cfg.rank >= cfg.world_size {
            candle::bail!(
                "rank {} out of range for world size {}",
                cfg.rank,
                cfg.world_size
            )
        }
        if cfg.seq_len == 0 || cfg.batch_size == 0 {
            candle::bail!("seq_len and batch_size must be positive")
        }
        let index = WindowIndex::new(files, cfg.seq_len);
        if index.total < cfg.world_size {
            candle::bail!(
                "{} windows of {} tokens cannot feed {} ranks",
                index.total,
                cfg.seq_len,
                cfg.world_size
            )
        }
        let perm = Permutation::new(index.total, cfg.seed);
        let buf = vec![0u32; cfg.batch_size * (cfg.seq_len + 1)];
        Ok(Self {
            files,
            index,
            cursor: cfg.rank,
            cfg,
            endless,
            epoch: 0,
            perm,
            buf,
        })
    }

    pub fn windows_per_epoch(&self) -> usize {
        self.index.total
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Fills one window, or returns false when the split is exhausted.
    fn next_window(&mut self, out_start: usize) -> bool {
        if self.cursor >= self.index.total {
            if !self.endless {
                return false;
            }
            self.epoch += 1;
            self.perm = Permutation::new(self.index.total, self.cfg.seed ^ mix(self.epoch));
            self.cursor = self.cfg.rank;
        }
        let w = self.perm.apply(self.cursor);
        self.cursor += self.cfg.world_size;
        let (shard, offset) = self.index.locate(w, self.cfg.seq_len);
        let n = self.cfg.seq_len + 1;
        self.files[shard].read_into(offset, &mut self.buf[out_start..out_start + n]);
        true
    }
}

impl Iterator for Batches<'_> {
    type Item = Result<(Tensor, Tensor)>;

    fn next(&mut self) -> Option<Self::Item> {
        let (b, l) = (self.cfg.batch_size, self.cfg.seq_len);
        for i in 0..b {
            if !self.next_window(i * (l + 1)) {
                return None;
            }
        }
        let mut inputs = Vec::with_capacity(b * l);
        let mut targets = Vec::with_capacity(b * l);
        for i in 0..b {
            let w = &self.buf[i * (l + 1)..(i + 1) * (l + 1)];
            inputs.extend_from_slice(&w[..l]);
            targets.extend_from_slice(&w[1..]);
        }
        let inputs = Tensor::from_vec(inputs, (b, l), &self.cfg.device);
        let targets = Tensor::from_vec(targets, (b, l), &self.cfg.device);
        Some(candle::error::zip(inputs, targets))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ctok-{}-{name}", std::process::id()))
    }

    fn shard(name: &str, width: usize, tokens: std::ops::Range<u32>) -> Result<PathBuf> {
        let p = tmp(name);
        let mut w = TokenWriter::create(&p, width)?;
        let v: Vec<u32> = tokens.collect();
        w.write(&v[..v.len() / 2])?;
        w.write(&v[v.len() / 2..])?;
        assert_eq!(w.finish()?, v.len() as u64);
        Ok(p)
    }

    #[test]
    fn roundtrip_header_and_tokens() -> Result<()> {
        let p = shard("rt.ctok", 4, 0..1000)?;
        assert_eq!(token_count(&p)?, 1000);
        let f = TokenFile::open(&p)?;
        assert_eq!(f.len(), 1000);
        let mut out = [0u32; 3];
        f.read_into(997, &mut out);
        assert_eq!(out, [997, 998, 999]);
        let p16 = shard("rt16.ctok", 2, 0..300)?;
        let f16 = TokenFile::open(&p16)?;
        f16.read_into(100, &mut out);
        assert_eq!(out, [100, 101, 102]);
        assert!(TokenWriter::create(tmp("x"), 2)?.write(&[70000]).is_err());
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(p16);
        Ok(())
    }

    #[test]
    fn permutation_is_a_bijection() {
        for n in [1usize, 2, 3, 17, 64, 1000, 4097] {
            let perm = Permutation::new(n, 7);
            let seen: HashSet<usize> = (0..n).map(|i| perm.apply(i)).collect();
            assert_eq!(seen.len(), n, "n = {n}");
            assert!(seen.iter().all(|&x| x < n));
        }
        let a: Vec<usize> = (0..50).map(|i| Permutation::new(50, 1).apply(i)).collect();
        let b: Vec<usize> = (0..50).map(|i| Permutation::new(50, 2).apply(i)).collect();
        assert_ne!(a, b);
    }

    #[test]
    fn ranks_partition_an_epoch() -> Result<()> {
        // Two shards with 1000 and 500 tokens, windows of 10 tokens plus the target.
        let p1 = shard("a.ctok", 4, 0..1000)?;
        let p2 = shard("b.ctok", 4, 1000..1500)?;
        let ds = TokenDataset::new(vec![TokenFile::open(&p1)?, TokenFile::open(&p2)?], vec![]);
        let seq = 10;
        let mut firsts = Vec::new();
        for rank in 0..3 {
            let mut cfg = BatchConfig::new(4, seq, Device::Cpu);
            cfg.rank = rank;
            cfg.world_size = 3;
            cfg.seed = 5;
            let mut it = ds.batches(false, cfg)?;
            assert_eq!(it.windows_per_epoch(), 99 + 49);
            let per_rank = it.windows_per_epoch() / 3;
            let mut n = 0;
            while n + 4 <= per_rank {
                let (x, y) = it.next().unwrap()?;
                assert_eq!(x.dims(), &[4, seq]);
                let x = x.to_vec2::<u32>()?;
                let y = y.to_vec2::<u32>()?;
                for (xi, yi) in x.iter().zip(y.iter()) {
                    // Targets are the inputs shifted by one and never cross a shard.
                    for j in 0..seq - 1 {
                        assert_eq!(xi[j + 1], yi[j]);
                        assert_eq!(xi[j] + 1, xi[j + 1]);
                    }
                    assert_eq!(yi[seq - 1], xi[seq - 1] + 1);
                    firsts.push(xi[0]);
                }
                n += 4;
            }
            assert_eq!(it.epoch(), 0);
        }
        // Every window start seen once across the ranks.
        let set: HashSet<u32> = firsts.iter().copied().collect();
        assert_eq!(set.len(), firsts.len());
        let _ = std::fs::remove_file(p1);
        let _ = std::fs::remove_file(p2);
        Ok(())
    }

    #[test]
    fn training_batches_roll_into_a_new_epoch_and_validation_stops() -> Result<()> {
        let p = shard("c.ctok", 2, 0..101)?;
        let ds = TokenDataset::new(vec![TokenFile::open(&p)?], vec![TokenFile::open(&p)?]);
        let cfg = BatchConfig::new(3, 10, Device::Cpu);
        let mut train = ds.batches(false, cfg.clone())?;
        // Ten windows per epoch; the fourth batch of three needs the next epoch.
        for _ in 0..4 {
            train.next().unwrap()?;
        }
        assert_eq!(train.epoch(), 1);
        let valid = ds.batches(true, cfg)?;
        assert_eq!(valid.count(), 3);
        let _ = std::fs::remove_file(p);
        Ok(())
    }

    #[test]
    fn from_dir_splits_on_name() -> Result<()> {
        let dir = tmp("dir");
        std::fs::create_dir_all(&dir)?;
        for (name, range) in [("train-000.ctok", 0..100), ("val.ctok", 0..50)] {
            let mut w = TokenWriter::create(dir.join(name), 2)?;
            w.write(&range.collect::<Vec<_>>())?;
            w.finish()?;
        }
        let ds = TokenDataset::from_dir(&dir)?;
        assert_eq!((ds.train_tokens(), ds.valid_tokens()), (100, 50));
        let _ = std::fs::remove_dir_all(dir);
        Ok(())
    }
}

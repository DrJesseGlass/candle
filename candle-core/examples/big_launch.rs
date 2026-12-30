//! Reproduction for huggingface/candle#3604: launches sized with `el as u32`.
use candle_core::{DType, Device, Result, Tensor};

fn tail(t: &Tensor, n: usize) -> Result<Vec<f32>> {
    t.flatten_all()?
        .narrow(0, n - 4, 4)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()
}

fn head(t: &Tensor) -> Result<Vec<f32>> {
    t.flatten_all()?
        .narrow(0, 0, 4)?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()
}

fn try_case(dev: &Device, dims: &[usize], label: &str) -> Result<()> {
    let n: usize = dims.iter().product();
    println!(
        "{label}: {} elements = 2^32 {:+} ({:.2} GiB f32), el as u32 = {}",
        n,
        n as i64 - (1i64 << 32),
        n as f64 * 4.0 / (1u64 << 30) as f64,
        n as u32
    );
    // zeros is a memset, so it does not go through a sized launch.
    let x = Tensor::zeros(dims, DType::F32, dev)?;
    match x.to_dtype(DType::BF16) {
        Ok(y) => {
            dev.synchronize()?;
            println!(
                "  to_dtype bf16: ok, head {:?} tail {:?}",
                head(&y)?,
                tail(&y, n)?
            );
        }
        Err(e) => println!("  to_dtype bf16: error {e}"),
    }
    // affine(0, 1) writes a 1 into every element it visits.
    match x.affine(0.0, 1.0) {
        Ok(y) => {
            dev.synchronize()?;
            println!(
                "  affine -> 1: ok, head {:?} tail {:?} (a wrapped count leaves the tail at 0)",
                head(&y)?,
                tail(&y, n)?
            );
        }
        Err(e) => println!("  affine -> 1: error {e}"),
    }
    Ok(())
}

fn main() -> Result<()> {
    let dev = Device::new_cuda(0)?;
    try_case(&dev, &[128, 8192, 32, 128], "2^32 exactly")?;
    try_case(&dev, &[128, 8192, 32, 129], "2^32 + 2^25")?;
    Ok(())
}

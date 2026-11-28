use super::CpuScalar;
use makedrt_backend::{
    compute_backend::config::MatmulConfig, errors::BackendError, tensor::Tensor,
};

pub fn matmul_typed<T: CpuScalar>(
    a: &Tensor,
    b: &Tensor,
    cfg: &MatmulConfig,
    out: &mut Tensor,
) -> Result<(), BackendError> {
    let a_st = a.storage().as_cpu()?;
    let b_st = b.storage().as_cpu()?;
    let out_st = out.storage().as_cpu()?;

    let bias = cfg.bias.as_ref();
    let bias_st = match bias {
        Some(bias) => Some(bias.storage().as_cpu()?),
        None => None,
    };

    if std::ptr::eq(a_st, b_st) || std::ptr::eq(a_st, out_st) || std::ptr::eq(b_st, out_st) {
        return Err(BackendError::AliasingNotSupported);
    }

    if let Some(bias_st) = bias_st
        && (std::ptr::eq(bias_st, a_st)
        || std::ptr::eq(bias_st, b_st)
        || std::ptr::eq(bias_st, out_st)
    )    {
        return Err(BackendError::AliasingNotSupported);
    }
    

    let a_buf = a_st.read();
    let b_buf = b_st.read();
    let bias_buf = bias_st.map(|st| st.read());
    let mut out_buf = out_st.write();

    let a_data: &[T] = bytemuck::cast_slice(&a_buf[..]);
    let b_data: &[T] = bytemuck::cast_slice(&b_buf[..]);
    let out_data: &mut [T] = bytemuck::cast_slice_mut(&mut out_buf[..]);

    let bias_data: Option<&[T]> = bias_buf.as_ref().map(|buf| bytemuck::cast_slice(&buf[..]));

    let m = a.shape()[0];
    let k = a.shape()[1];
    let n = out.shape()[1];

    let a_offset = a.offset();
    let b_offset = b.offset();
    let out_offset = out.offset();
    let bias_offset = bias.map_or(0, Tensor::offset);

    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;

            for inner in 0..k {
                let a_idx = a_offset + row * k + inner;

                let b_idx = if cfg.trans_b {
                    // b[N, K]: элемент b[col, inner]
                    b_offset + col * k + inner
                } else {
                    // b[K, N]: элемент b[inner, col]
                    b_offset + inner * n + col
                };

                acc += a_data[a_idx].to_f32() * b_data[b_idx].to_f32();
            }

            if let Some(bias_data) = bias_data {
                acc += bias_data[bias_offset + col].to_f32();
            }

            out_data[out_offset + row * n + col] = T::from_f32(acc);
        }
    }

    Ok(())
}

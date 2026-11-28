use super::CpuScalar;
use makedrt_backend::{
    compute_backend::config::SoftmaxConfig, errors::BackendError, tensor::Tensor,
};

pub fn softmax_typed<T: CpuScalar>(
    x: &Tensor,
    cfg: &SoftmaxConfig,
    out: &mut Tensor,
) -> Result<(), BackendError> {
    let x_st = x.storage().as_cpu()?;
    let out_st = out.storage().as_cpu()?;

    if std::ptr::eq(x_st, out_st) {
        return Err(BackendError::AliasingNotSupported);
    }

    let x_buf = x_st.read();
    let mut out_buf = out_st.write();

    let x_data: &[T] = bytemuck::cast_slice(&x_buf[..]);
    let out_data: &mut [T] = bytemuck::cast_slice_mut(&mut out_buf[..]);

    let q_len = x.shape()[0];
    let kv_len = x.shape()[1];

    let x_offset = x.offset();
    let out_offset = out.offset();

    let causal_offset = if cfg.causal { kv_len - q_len } else { 0 };

    let mut exp_row = vec![0.0f32; kv_len];

    for query_idx in 0..q_len {
        let x_row_start = x_offset + query_idx * kv_len;
        let out_row_start = out_offset + query_idx * kv_len;

        let causal_limit = query_idx + causal_offset;

        let mut max_value = f32::NEG_INFINITY;

        for key_idx in 0..kv_len {
            let masked = cfg.causal && key_idx > causal_limit;

            if masked {
                continue;
            }

            let value = x_data[x_row_start + key_idx].to_f32() * cfg.scale;

            max_value = max_value.max(value);
        }

        let mut sum = 0.0f32;

        for key_idx in 0..kv_len {
            let masked = cfg.causal && key_idx > causal_limit;

            if masked {
                exp_row[key_idx] = 0.0;
                continue;
            }

            let value = x_data[x_row_start + key_idx].to_f32() * cfg.scale;

            let exp_value = (value - max_value).exp();
            exp_row[key_idx] = exp_value;
            sum += exp_value;
        }

        for key_idx in 0..kv_len {
            let masked = cfg.causal && key_idx > causal_limit;

            let value = if masked { 0.0 } else { exp_row[key_idx] / sum };

            out_data[out_row_start + key_idx] = T::from_f32(value);
        }
    }

    Ok(())
}

use super::CpuScalar;
use makedrt_backend::{errors::BackendError, tensor::Tensor};

pub fn rms_norm_typed<T: CpuScalar>(
    x: &Tensor,
    weight: &Tensor,
    eps: f32,
    out: &mut Tensor,
) -> Result<(), BackendError> {
    let x_st = x.storage().as_cpu()?;
    let weight_st = weight.storage().as_cpu()?;
    let out_st = out.storage().as_cpu()?;

    if std::ptr::eq(x_st, weight_st)
        || std::ptr::eq(x_st, out_st)
        || std::ptr::eq(weight_st, out_st)
    {
        return Err(BackendError::AliasingNotSupported);
    }

    let x_buf = x_st.read();
    let weight_buf = weight_st.read();
    let mut out_buf = out_st.write();

    let x_data: &[T] = bytemuck::cast_slice(&x_buf[..]);
    let weight_data: &[T] = bytemuck::cast_slice(&weight_buf[..]);
    let out_data: &mut [T] = bytemuck::cast_slice_mut(&mut out_buf[..]);

    let hidden = x.shape()[x.ndim() - 1];
    let rows = x.numel() / hidden;

    let x_offset = x.offset();
    let weight_offset = weight.offset();
    let out_offset = out.offset();

    for row in 0..rows {
        let x_row_start = x_offset + row * hidden;
        let out_row_start = out_offset + row * hidden;

        let mut sum_squares = 0.0f32;

        for col in 0..hidden {
            let value = x_data[x_row_start + col].to_f32();
            sum_squares += value * value;
        }

        let mean_square = sum_squares / hidden as f32;
        let inv_rms = 1.0f32 / (mean_square + eps).sqrt();

        for col in 0..hidden {
            let value = x_data[x_row_start + col].to_f32();
            let scale = weight_data[weight_offset + col].to_f32();

            out_data[out_row_start + col] = T::from_f32(value * inv_rms * scale);
        }
    }

    Ok(())
}

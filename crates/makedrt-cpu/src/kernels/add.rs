use super::CpuScalar;
use makedrt_backend::{errors::BackendError, tensor::Tensor};

pub fn add_typed<T: CpuScalar>(
    a: &Tensor,
    b: &Tensor,
    out: &mut Tensor,
) -> Result<(), BackendError> {
    let a_st = a.storage().as_cpu()?;
    let b_st = b.storage().as_cpu()?;
    let out_st = out.storage().as_cpu()?;

    if std::ptr::eq(a_st, b_st) || std::ptr::eq(a_st, out_st) || std::ptr::eq(b_st, out_st) {
        return Err(BackendError::AliasingNotSupported);
    }

    let a_buf = a_st.read();
    let b_buf = b_st.read();
    let mut out_buf = out_st.write();

    let a_data: &[T] = bytemuck::cast_slice(&a_buf[..]);
    let b_data: &[T] = bytemuck::cast_slice(&b_buf[..]);
    let out_data: &mut [T] = bytemuck::cast_slice_mut(&mut out_buf[..]);

    let a_offset = a.offset();
    let b_offset = b.offset();
    let out_offset = out.offset();

    for i in 0..a.numel() {
        let value = a_data[a_offset + i].to_f32() + b_data[b_offset + i].to_f32();

        out_data[out_offset + i] = T::from_f32(value);
    }

    Ok(())
}

use super::CpuScalar;
use makedrt_backend::{errors::BackendError, tensor::Tensor};

pub fn silu_mul_typed<T: CpuScalar>(
    gate: &Tensor,
    up: &Tensor,
    out: &mut Tensor,
) -> Result<(), BackendError> {
    let gate_st = gate.storage().as_cpu()?;
    let up_st = up.storage().as_cpu()?;
    let out_st = out.storage().as_cpu()?;

    if std::ptr::eq(gate_st, up_st) || std::ptr::eq(gate_st, out_st) || std::ptr::eq(up_st, out_st)
    {
        return Err(BackendError::AliasingNotSupported);
    }

    let gate_buf = gate_st.read();
    let up_buf = up_st.read();
    let mut out_buf = out_st.write();

    let gate_data: &[T] = bytemuck::cast_slice(&gate_buf[..]);
    let up_data: &[T] = bytemuck::cast_slice(&up_buf[..]);
    let out_data: &mut [T] = bytemuck::cast_slice_mut(&mut out_buf[..]);

    let gate_offset = gate.offset();
    let up_offset = up.offset();
    let out_offset = out.offset();

    for i in 0..gate.numel() {
        let gate_value = gate_data[gate_offset + i].to_f32();
        let up_value = up_data[up_offset + i].to_f32();

        let silu = gate_value / (1.0f32 + (-gate_value).exp());

        out_data[out_offset + i] = T::from_f32(silu * up_value);
    }

    Ok(())
}

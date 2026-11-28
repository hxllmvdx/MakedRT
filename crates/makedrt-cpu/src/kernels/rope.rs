use super::CpuScalar;
use makedrt_backend::{errors::BackendError, tensor::Tensor};

pub fn rope_typed<T: CpuScalar>(
    x: &mut Tensor,
    sin_cos: &[(f32, f32)],
) -> Result<(), BackendError> {
    let st = x.storage().as_cpu()?;
    let mut buf = st.write();

    let data: &mut [T] = bytemuck::cast_slice_mut(&mut buf[..]);

    let seq = x.shape()[0];
    let heads = x.shape()[1];
    let head_dim = x.shape()[2];
    let half_dim = head_dim / 2;
    let offset = x.offset();

    for seq_idx in 0..seq {
        for head in 0..heads {
            let head_start = offset + (seq_idx * heads + head) * head_dim;

            for pair in 0..half_dim {
                let first = head_start + pair;
                let second = first + half_dim;

                let x0 = data[first].to_f32();
                let x1 = data[second].to_f32();

                let (sin, cos) = sin_cos[seq_idx * half_dim + pair];

                data[first] = T::from_f32(x0 * cos - x1 * sin);
                data[second] = T::from_f32(x0 * sin + x1 * cos);
            }
        }
    }

    Ok(())
}

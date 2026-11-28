pub mod kernels;

use makedrt_backend::{
    compute_backend::config::*,
    compute_backend::ComputeBackend,
    errors::BackendError,
    storage::{cpu_storage::CpuStorage, Storage},
    tensor::DType,
    tensor::Tensor,
};
use kernels::{matmul::matmul_typed, add::add_typed, rms_norm::rms_norm_typed, rope::rope_typed, softmax::softmax_typed, silu_mul::silu_mul_typed};

pub struct CpuBackend;

impl ComputeBackend for CpuBackend {
    fn alloc(&self, shape: &[usize], dtype: DType) -> Result<Tensor, BackendError> {
        let cpu_storage = CpuStorage::new(shape.iter().product::<usize>() * dtype.size());
        let storage = Storage::Cpu(cpu_storage);
        Tensor::from_storage(storage, shape, dtype)
    }

    fn copy(&self, src: &Tensor, dst: &mut Tensor) -> Result<(), BackendError> {
        if src.numel() != dst.numel() {
            return Err(BackendError::NumelMismatch {
                expected: dst.numel(),
                got: src.numel(),
            });
        }
        if src.dtype() != dst.dtype() {
            return Err(BackendError::DTypeMismatch {
                expected: dst.dtype().to_string(),
                got: src.dtype().to_string(),
            });
        }
        if !src.is_contiguous() || !dst.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }

        let elem = src.dtype().size();
        let src_st = src.storage().as_cpu()?;
        let dst_st = dst.storage().as_cpu()?;

        let src_range = src.offset() * elem..(src.offset() + src.numel()) * elem;
        let dst_range = dst.offset() * elem..(dst.offset() + dst.numel()) * elem;

        if std::ptr::eq(src_st, dst_st) {
            let mut buf = dst_st.write();
            buf.copy_within(src_range, dst_range.start);
            return Ok(());
        }

        let src_buf = src_st.read();
        let mut dst_buf = dst_st.write();

        dst_buf[dst_range].copy_from_slice(&src_buf[src_range]);
        Ok(())
    }

    fn embedding(
        &self,
        table: &Tensor,
        ids: &[u32],
        out: &mut Tensor,
    ) -> Result<(), BackendError> {
            if table.dtype() != out.dtype() {
            return Err(BackendError::DTypeMismatch {
                expected: table.dtype().to_string(),
                got: out.dtype().to_string(),
            });
        }

        if table.ndim() != 2 || out.ndim() != 2 {
            return Err(BackendError::InvalidShape {
                expected: "rank-2 table and rank-2 output".to_string(),
                got: format!("table={:?}, out={:?}", table.shape(), out.shape()),
            });
        }

        if !table.is_contiguous() || !out.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }

        let vocab_size = table.shape()[0];
        let hidden_size = table.shape()[1];
        let expected_out_shape = [ids.len(), hidden_size];

        if out.shape() != expected_out_shape.as_slice() {
            return Err(BackendError::InvalidShape {
                expected: format!("{:?}", expected_out_shape),
                got: format!("{:?}", out.shape()),
            });
        }

        for &id in ids {
            let id = id as usize;

            if id >= vocab_size {
                return Err(BackendError::TokenIdOutOfRange {
                    id,
                    vocab_size,
                });
            }
        }

        let table_st = table.storage().as_cpu()?;
        let out_st = out.storage().as_cpu()?;

        if std::ptr::eq(table_st, out_st) {
            return Err(BackendError::AliasingNotSupported);
        }

        let table_buf = table_st.read();
        let mut out_buf = out_st.write();

        let table_bytes: &[u8] = &table_buf[..];
        let out_bytes: &mut [u8] = &mut out_buf[..];

        let elem_size = table.dtype().size();
        let row_nbytes = hidden_size * elem_size;

        for (row, &id) in ids.iter().enumerate() {
            let id = id as usize;

            let src_start = (table.offset() + id * hidden_size) * elem_size;
            let dst_start = (out.offset() + row * hidden_size) * elem_size;

            let src = &table_bytes[src_start..src_start + row_nbytes];
            let dst = &mut out_bytes[dst_start..dst_start + row_nbytes];

            dst.copy_from_slice(src);
        }

        Ok(())
    }

    fn matmul(
        &self,
        a: &Tensor,
        b: &Tensor,
        cfg: &MatmulConfig,
        out: &mut Tensor,
    ) -> Result<(), BackendError> {
        let dtype = a.dtype();

        if b.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: b.dtype().to_string(),
            });
        }

        if out.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: out.dtype().to_string(),
            });
        }

        if let Some(bias) = cfg.bias.as_ref() && bias.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: bias.dtype().to_string(),
            });
        }
        
        if a.ndim() != 2 || b.ndim() != 2 || out.ndim() != 2 {
            return Err(BackendError::InvalidShape {
                expected: "rank-2 a, b and out".to_string(),
                got: format!(
                    "a={:?}, b={:?}, out={:?}",
                    a.shape(),
                    b.shape(),
                    out.shape()
                ),
            });
        }
    
        if !a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }

        if let Some(bias) = cfg.bias.as_ref() && !bias.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }
    
        let m = a.shape()[0];
        let k = a.shape()[1];

        let (b_k, n) = if cfg.trans_b {
            // b[N, K]
            (b.shape()[1], b.shape()[0])
        } else {
            // b[K, N]
            (b.shape()[0], b.shape()[1])
        };        

        if b_k != k {
            return Err(BackendError::InvalidShape {
                expected: format!("b compatible with a[{m}, {k}]"),
                got: format!("b={:?}, trans_b={}", b.shape(), cfg.trans_b),
            });
        }

        let expected_out_shape = [m, n];
        if out.shape() != expected_out_shape.as_slice() {
            return Err(BackendError::InvalidShape {
                expected: format!("{expected_out_shape:?}"),
                got: format!("{:?}", out.shape()),
            });
        }

        if let Some(bias) = cfg.bias.as_ref() && bias.shape() != [n].as_slice() {
            return Err(BackendError::InvalidShape {
                expected: format!("bias=[{n}]"),
                got: format!("{:?}", bias.shape()),
            });
        }
        
        match dtype {
            DType::F32 => matmul_typed::<f32>(a, b, cfg, out),
            DType::F16 => matmul_typed::<half::f16>(a, b, cfg, out),
            DType::BF16 => matmul_typed::<half::bf16>(a, b, cfg, out), 
        }
    }

    fn add(
        &self,
        a: &Tensor,
        b: &Tensor,
        out: &mut Tensor,
    ) -> Result<(), BackendError> {
        let dtype = a.dtype();

        if b.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: b.dtype().to_string(),
            });
        }

        if out.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: out.dtype().to_string(),
            });
        }

        if a.shape() != b.shape() {
            return Err(BackendError::InvalidShape {
                expected: format!("{:?}", a.shape()),
                got: format!("{:?}", b.shape()),
            });
        }

        if out.shape() != a.shape() {
            return Err(BackendError::InvalidShape {
                expected: format!("{:?}", a.shape()),
                got: format!("{:?}", out.shape()),
            });
        }

        if !a.is_contiguous() || !b.is_contiguous() || !out.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }

        match dtype {
            DType::F32 => add_typed::<f32>(a, b, out),
            DType::F16 => add_typed::<half::f16>(a, b, out),
            DType::BF16 => add_typed::<half::bf16>(a, b, out),
        }
    }

    fn rms_norm(
        &self,
        x: &Tensor,
        weight: &Tensor,
        eps: f32,
        out: &mut Tensor,
    ) -> Result<(), BackendError> {
        let dtype = x.dtype();

        if weight.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: weight.dtype().to_string(),
            });
        }

        if out.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: out.dtype().to_string(),
            });
        }

        if x.ndim() == 0 || weight.ndim() != 1 {
            return Err(BackendError::InvalidShape {
                expected: "x=[..., hidden], weight=[hidden]".to_string(),
                got: format!(
                    "x={:?}, weight={:?}",
                    x.shape(),
                    weight.shape()
                ),
            });
        }

        let hidden = x.shape()[x.ndim() - 1];

        if hidden == 0 || weight.shape()[0] != hidden {
            return Err(BackendError::InvalidShape {
                expected: format!("weight=[{hidden}] with non-zero hidden"),
                got: format!("{:?}", weight.shape()),
            });
        }

        if out.shape() != x.shape() {
            return Err(BackendError::InvalidShape {
                expected: format!("{:?}", x.shape()),
                got: format!("{:?}", out.shape()),
            });
        }

        if !x.is_contiguous()
            || !weight.is_contiguous()
            || !out.is_contiguous()
        {
            return Err(BackendError::NonContiguous);
        }

        if !eps.is_finite() || eps <= 0.0 {
            return Err(BackendError::InvalidConfig(
                "RMSNorm eps must be finite and greater than zero".to_string(),
            ));
        }

        match dtype {
            DType::F32 => rms_norm_typed::<f32>(x, weight, eps, out),
            DType::F16 => rms_norm_typed::<half::f16>(x, weight, eps, out),
            DType::BF16 => rms_norm_typed::<half::bf16>(x, weight, eps, out),
        }
    }

    fn rope(
        &self,
        q: &mut Tensor,
        k: &mut Tensor,
        cfg: &RopeConfig,
    ) -> Result<(), BackendError> {
        let dtype = q.dtype();

        if k.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: k.dtype().to_string(),
            });
        }

        if q.ndim() != 3 || k.ndim() != 3 {
            return Err(BackendError::InvalidShape {
                expected: "q=[seq, q_heads, head_dim], k=[seq, k_heads, head_dim]"
                    .to_string(),
                got: format!("q={:?}, k={:?}", q.shape(), k.shape()),
            });
        }

        if !q.is_contiguous() || !k.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }

        let seq = q.shape()[0];
        let q_head_dim = q.shape()[2];
        let k_head_dim = k.shape()[2];

        if k.shape()[0] != seq || q_head_dim != k_head_dim {
            return Err(BackendError::InvalidShape {
                expected: "equal seq and head_dim for q and k".to_string(),
                got: format!("q={:?}, k={:?}", q.shape(), k.shape()),
            });
        }

        let head_dim = q_head_dim;

        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(BackendError::InvalidShape {
                expected: "non-zero even head_dim".to_string(),
                got: format!("head_dim={head_dim}"),
            });
        }

        if cfg.positions.len() != seq {
            return Err(BackendError::InvalidShape {
                expected: format!("positions.len() == {seq}"),
                got: format!("positions.len() == {}", cfg.positions.len()),
            });
        }

        if !cfg.theta.is_finite() || cfg.theta <= 0.0 {
            return Err(BackendError::InvalidConfig(
                "RoPE theta must be finite and greater than zero".to_string(),
            ));
        }

        q.storage().as_cpu()?;
        k.storage().as_cpu()?;

        let half_dim = head_dim / 2;
        let mut sin_cos = vec![(0.0f32, 0.0f32); seq * half_dim];

        for seq_idx in 0..seq {
            let position = cfg.positions[seq_idx] as f32;

            for pair in 0..half_dim {
                let exponent = (2 * pair) as f32 / head_dim as f32;
                let inv_freq = 1.0f32 / cfg.theta.powf(exponent);
                let angle = position * inv_freq;

                sin_cos[seq_idx * half_dim + pair] =
                    (angle.sin(), angle.cos());
            }
        }

        match dtype {
            DType::F32 => {
                rope_typed::<f32>(q, &sin_cos)?;
                rope_typed::<f32>(k, &sin_cos)?;
            }
            DType::F16 => {
                rope_typed::<half::f16>(q, &sin_cos)?;
                rope_typed::<half::f16>(k, &sin_cos)?;
            }
            DType::BF16 => {
                rope_typed::<half::bf16>(q, &sin_cos)?;
                rope_typed::<half::bf16>(k, &sin_cos)?;
            }
        }

        Ok(())
    }

    fn softmax(
        &self,
        x: &Tensor,
        cfg: &SoftmaxConfig,
        out: &mut Tensor,
    ) -> Result<(), BackendError> {
        let dtype = x.dtype();

        if out.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: out.dtype().to_string(),
            });
        }

        if x.ndim() != 2 {
            return Err(BackendError::InvalidShape {
                expected: "x=[q_len, kv_len]".to_string(),
                got: format!("{:?}", x.shape()),
            });
        }

        if out.shape() != x.shape() {
            return Err(BackendError::InvalidShape {
                expected: format!("{:?}", x.shape()),
                got: format!("{:?}", out.shape()),
            });
        }

        if !x.is_contiguous() || !out.is_contiguous() {
            return Err(BackendError::NonContiguous);
        }

        if !cfg.scale.is_finite() {
            return Err(BackendError::InvalidConfig(
                "softmax scale must be finite".to_string(),
            ));
        }

        let q_len = x.shape()[0];
        let kv_len = x.shape()[1];

        if kv_len == 0 {
            return Err(BackendError::InvalidShape {
                expected: "kv_len > 0".to_string(),
                got: format!("{:?}", x.shape()),
            });
        }

        if cfg.causal && kv_len < q_len {
            return Err(BackendError::InvalidShape {
                expected: "kv_len >= q_len for causal softmax".to_string(),
                got: format!("q_len={q_len}, kv_len={kv_len}"),
            });
        }

        match dtype {
            DType::F32 => softmax_typed::<f32>(x, cfg, out),
            DType::F16 => softmax_typed::<half::f16>(x, cfg, out),
            DType::BF16 => softmax_typed::<half::bf16>(x, cfg, out),
        }
    }

    fn silu_mul(
        &self,
        gate: &Tensor,
        up: &Tensor,
        out: &mut Tensor,
    ) -> Result<(), BackendError> {
        let dtype = gate.dtype();

        if up.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: up.dtype().to_string(),
            });
        }

        if out.dtype() != dtype {
            return Err(BackendError::DTypeMismatch {
                expected: dtype.to_string(),
                got: out.dtype().to_string(),
            });
        }

        if gate.shape() != up.shape() {
            return Err(BackendError::InvalidShape {
                expected: format!("{:?}", gate.shape()),
                got: format!("{:?}", up.shape()),
            });
        }

        if out.shape() != gate.shape() {
            return Err(BackendError::InvalidShape {
                expected: format!("{:?}", gate.shape()),
                got: format!("{:?}", out.shape()),
            });
        }

        if !gate.is_contiguous()
            || !up.is_contiguous()
            || !out.is_contiguous()
        {
            return Err(BackendError::NonContiguous);
        }

        match dtype {
            DType::F32 => silu_mul_typed::<f32>(gate, up, out),
            DType::F16 => silu_mul_typed::<half::f16>(gate, up, out),
            DType::BF16 => silu_mul_typed::<half::bf16>(gate, up, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(data: &[f32], shape: &[usize], dtype: DType) -> Tensor {
        let bytes = match dtype {
            DType::F32 => bytemuck::cast_slice(data).to_vec(),
            DType::F16 => {
                let values: Vec<half::f16> = data
                    .iter()
                    .copied()
                    .map(half::f16::from_f32)
                    .collect();

                bytemuck::cast_slice(&values).to_vec()
            }
            DType::BF16 => {
                let values: Vec<half::bf16> = data
                    .iter()
                    .copied()
                    .map(half::bf16::from_f32)
                    .collect();

                bytemuck::cast_slice(&values).to_vec()
            }
        };

        Tensor::from_storage(
            Storage::Cpu(CpuStorage::from_bytes(bytes)),
            shape,
            dtype,
        )
        .unwrap()
    }

    fn read_tensor(t: &Tensor) -> Vec<f32> {
        let Storage::Cpu(st) = t.storage() else {
            panic!("expected CPU tensor");
        };

        let buf = st.read();
        let bytes = &buf[..];

        let start = t.offset();
        let end = start + t.numel();

        match t.dtype() {
            DType::F32 => {
                bytemuck::cast_slice::<u8, f32>(bytes)[start..end].to_vec()
            }
            DType::F16 => {
                bytemuck::cast_slice::<u8, half::f16>(bytes)[start..end]
                    .iter()
                    .copied()
                    .map(half::f16::to_f32)
                    .collect()
            }
            DType::BF16 => {
                bytemuck::cast_slice::<u8, half::bf16>(bytes)[start..end]
                    .iter()
                    .copied()
                    .map(half::bf16::to_f32)
                    .collect()
            }
        }
    }

    fn tolerance(dtype: DType) -> f32 {
        match dtype {
            DType::F32 => 1e-5,
            DType::F16 => 2e-2,
            DType::BF16 => 1e-1,
        }
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());

        for (i, (&actual, &expected)) in
            actual.iter().zip(expected.iter()).enumerate()
        {
            assert!(
                (actual - expected).abs() <= tol,
                "index {i}: actual={actual}, expected={expected}, tol={tol}"
            );
        }
    }

    fn softmax_reference(
        row: &[f32],
        scale: f32,
        allowed: usize,
    ) -> Vec<f32> {
        assert!(allowed > 0 && allowed <= row.len());

        let max = row[..allowed]
            .iter()
            .map(|&x| x * scale)
            .fold(f32::NEG_INFINITY, f32::max);

        let mut out = vec![0.0; row.len()];
        let mut sum = 0.0;

        for i in 0..allowed {
            let value = (row[i] * scale - max).exp();
            out[i] = value;
            sum += value;
        }

        for value in &mut out[..allowed] {
            *value /= sum;
        }

        out
    }

    fn rope_reference(
        data: &[f32],
        heads: usize,
        head_dim: usize,
        position: u32,
        theta: f32,
    ) -> Vec<f32> {
        let mut out = data.to_vec();
        let half_dim = head_dim / 2;

        for head in 0..heads {
            let head_start = head * head_dim;

            for pair in 0..half_dim {
                let exponent = (2 * pair) as f32 / head_dim as f32;
                let inv_freq = 1.0 / theta.powf(exponent);
                let angle = position as f32 * inv_freq;

                let sin = angle.sin();
                let cos = angle.cos();

                let first = head_start + pair;
                let second = first + half_dim;

                let x0 = data[first];
                let x1 = data[second];

                out[first] = x0 * cos - x1 * sin;
                out[second] = x0 * sin + x1 * cos;
            }
        }

        out
    }

    #[test]
    fn alloc_returns_zeroed_tensor() {
        let backend = CpuBackend;

        let t = backend.alloc(&[2, 3], DType::F16).unwrap();

        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.dtype(), DType::F16);
        assert_eq!(t.numel(), 6);
        assert_eq!(t.nbytes(), 12);
        assert!(t.is_contiguous());
        assert_eq!(read_tensor(&t), vec![0.0; 6]);
    }

    #[test]
    fn copy_works_for_every_dtype() {
        let backend = CpuBackend;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let src = tensor(
                &[1.0, -2.0, 3.5, 4.0],
                &[2, 2],
                dtype,
            );
            let mut dst = backend.alloc(&[2, 2], dtype).unwrap();

            backend.copy(&src, &mut dst).unwrap();

            assert_close(
                &read_tensor(&dst),
                &[1.0, -2.0, 3.5, 4.0],
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn copy_supports_overlapping_views() {
        let backend = CpuBackend;

        let t = tensor(
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            &[6],
            DType::F32,
        );

        let src = t.narrow(0, 0, 5).unwrap();
        let mut dst = t.narrow(0, 1, 5).unwrap();

        backend.copy(&src, &mut dst).unwrap();

        assert_eq!(
            read_tensor(&t),
            vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn embedding_selects_rows_for_every_dtype() {
        let backend = CpuBackend;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let table = tensor(
                &[
                    0.0, 1.0,
                    2.0, 3.0,
                    4.0, 5.0,
                ],
                &[3, 2],
                dtype,
            );

            let ids = [2, 0, 2];
            let mut out = backend.alloc(&[3, 2], dtype).unwrap();

            backend.embedding(&table, &ids, &mut out).unwrap();

            assert_close(
                &read_tensor(&out),
                &[
                    4.0, 5.0,
                    0.0, 1.0,
                    4.0, 5.0,
                ],
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn matmul_with_bias_works_for_every_dtype() {
        let backend = CpuBackend;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let a = tensor(
                &[
                    1.0, 2.0, 3.0,
                    4.0, 5.0, 6.0,
                ],
                &[2, 3],
                dtype,
            );

            let b = tensor(
                &[
                    1.0, 2.0,
                    3.0, 4.0,
                    5.0, 6.0,
                ],
                &[3, 2],
                dtype,
            );

            let bias = tensor(&[0.5, -0.5], &[2], dtype);
            let mut out = backend.alloc(&[2, 2], dtype).unwrap();

            let cfg = MatmulConfig {
                trans_b: false,
                bias: Some(bias),
            };

            backend.matmul(&a, &b, &cfg, &mut out).unwrap();

            assert_close(
                &read_tensor(&out),
                &[
                    22.5, 27.5,
                    49.5, 63.5,
                ],
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn matmul_trans_b_works_for_every_dtype() {
        let backend = CpuBackend;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let a = tensor(
                &[
                    1.0, 2.0, 3.0,
                    4.0, 5.0, 6.0,
                ],
                &[2, 3],
                dtype,
            );

            // b[N, K] = b[2, 3].
            let b = tensor(
                &[
                    1.0, 2.0, 3.0,
                    4.0, 5.0, 6.0,
                ],
                &[2, 3],
                dtype,
            );

            let mut out = backend.alloc(&[2, 2], dtype).unwrap();

            let cfg = MatmulConfig {
                trans_b: true,
                bias: None,
            };

            backend.matmul(&a, &b, &cfg, &mut out).unwrap();

            assert_close(
                &read_tensor(&out),
                &[
                    14.0, 32.0,
                    32.0, 77.0,
                ],
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn add_works_for_every_dtype() {
        let backend = CpuBackend;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let a = tensor(&[1.0, -2.0, 3.0, 4.5], &[2, 2], dtype);
            let b = tensor(&[0.5, 2.0, -4.0, 1.5], &[2, 2], dtype);
            let mut out = backend.alloc(&[2, 2], dtype).unwrap();

            backend.add(&a, &b, &mut out).unwrap();

            assert_close(
                &read_tensor(&out),
                &[1.5, 0.0, -1.0, 6.0],
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn rms_norm_works_for_every_dtype() {
        let backend = CpuBackend;
        let eps = 1e-6;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let x = tensor(
                &[
                    1.0, 2.0,
                    3.0, 4.0,
                ],
                &[2, 2],
                dtype,
            );

            let weight = tensor(&[0.5, 2.0], &[2], dtype);
            let mut out = backend.alloc(&[2, 2], dtype).unwrap();

            backend
                .rms_norm(&x, &weight, eps, &mut out)
                .unwrap();

            let inv0 = 1.0 / (2.5f32 + eps).sqrt();
            let inv1 = 1.0 / (12.5f32 + eps).sqrt();

            assert_close(
                &read_tensor(&out),
                &[
                    0.5 * inv0,
                    4.0 * inv0,
                    1.5 * inv1,
                    8.0 * inv1,
                ],
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn rope_works_for_every_dtype_and_gqa() {
        let backend = CpuBackend;

        let q_data = [1.0, 2.0, 3.0, 4.0];
        let k_data = [
            0.0, 1.0, 2.0, 3.0,
            5.0, 6.0, 7.0, 8.0,
        ];

        let theta = 10_000.0;
        let position = 2;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let mut q = tensor(&q_data, &[1, 1, 4], dtype);
            let mut k = tensor(&k_data, &[1, 2, 4], dtype);

            let cfg = RopeConfig {
                theta,
                positions: vec![position],
            };

            backend.rope(&mut q, &mut k, &cfg).unwrap();

            let expected_q =
                rope_reference(&q_data, 1, 4, position, theta);
            let expected_k =
                rope_reference(&k_data, 2, 4, position, theta);

            assert_close(
                &read_tensor(&q),
                &expected_q,
                tolerance(dtype),
            );
            assert_close(
                &read_tensor(&k),
                &expected_k,
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn softmax_works_for_every_dtype() {
        let backend = CpuBackend;
        let scale = 0.5;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let x = tensor(
                &[
                    1.0, 2.0, 3.0,
                    -1.0, 0.0, 1.0,
                ],
                &[2, 3],
                dtype,
            );

            let mut out = backend.alloc(&[2, 3], dtype).unwrap();

            let cfg = SoftmaxConfig {
                scale,
                causal: false,
            };

            backend.softmax(&x, &cfg, &mut out).unwrap();

            let row0 = softmax_reference(&[1.0, 2.0, 3.0], scale, 3);
            let row1 = softmax_reference(&[-1.0, 0.0, 1.0], scale, 3);

            let expected: Vec<f32> =
                row0.into_iter().chain(row1).collect();

            assert_close(
                &read_tensor(&out),
                &expected,
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn causal_softmax_respects_kv_cache_offset() {
        let backend = CpuBackend;

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let x = tensor(
                &[
                    1.0, 2.0, 3.0, 4.0,
                    4.0, 3.0, 2.0, 1.0,
                ],
                &[2, 4],
                dtype,
            );

            let mut out = backend.alloc(&[2, 4], dtype).unwrap();

            let cfg = SoftmaxConfig {
                scale: 1.0,
                causal: true,
            };

            backend.softmax(&x, &cfg, &mut out).unwrap();

            // q_len=2, kv_len=4:
            // query 0 видит ключи 0..=2, query 1 — все четыре.
            let row0 =
                softmax_reference(&[1.0, 2.0, 3.0, 4.0], 1.0, 3);
            let row1 =
                softmax_reference(&[4.0, 3.0, 2.0, 1.0], 1.0, 4);

            let expected: Vec<f32> =
                row0.into_iter().chain(row1).collect();

            assert_close(
                &read_tensor(&out),
                &expected,
                tolerance(dtype),
            );
        }
    }

    #[test]
    fn silu_mul_works_for_every_dtype() {
        let backend = CpuBackend;

        let gate_data = [-2.0, -0.5, 0.5, 2.0];
        let up_data = [1.0, 2.0, 3.0, 4.0];

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let gate = tensor(&gate_data, &[2, 2], dtype);
            let up = tensor(&up_data, &[2, 2], dtype);
            let mut out = backend.alloc(&[2, 2], dtype).unwrap();

            backend.silu_mul(&gate, &up, &mut out).unwrap();

            let expected: Vec<f32> = gate_data
                .iter()
                .zip(up_data.iter())
                .map(|(&gate, &up)| {
                    let silu = gate / (1.0 + (-gate).exp());
                    silu * up
                })
                .collect();

            assert_close(
                &read_tensor(&out),
                &expected,
                tolerance(dtype),
            );
        }
    }
}

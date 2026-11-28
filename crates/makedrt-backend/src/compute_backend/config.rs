use crate::tensor::Tensor;

pub struct MatmulConfig {
    pub trans_b: bool,
    pub bias: Option<Tensor>,
}

pub struct RopeConfig {
    pub theta: f32,
    pub positions: Vec<u32>,
}

pub struct SoftmaxConfig {
    pub scale: f32,
    pub causal: bool,
}

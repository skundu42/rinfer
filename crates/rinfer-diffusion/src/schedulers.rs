use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SchedulerKind {
    FlowMatchEuler,
    EulerDiscrete,
    Ddim,
    DpmSolverMultistep,
}

/// FLUX.1 Rectified Flow-Matching Euler Scheduler (`x_{t-1} = x_t + (sigma_next - sigma) * v`).
#[derive(Debug, Clone)]
pub struct FlowMatchEulerDiscreteScheduler {
    pub shift: f32,
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
}

impl FlowMatchEulerDiscreteScheduler {
    pub fn new(num_inference_steps: usize, shift: f32) -> Self {
        let n = num_inference_steps.max(1);
        let mut sigmas = Vec::with_capacity(n + 1);
        let mut timesteps = Vec::with_capacity(n);
        for i in 0..n {
            let t_lin = 1.0f32 - (i as f32) / (n as f32);
            let s = if (shift - 1.0).abs() > 1e-5 {
                (shift * t_lin) / (1.0 + (shift - 1.0) * t_lin)
            } else {
                t_lin
            };
            sigmas.push(s);
            timesteps.push(s * 1000.0);
        }
        sigmas.push(0.0);
        Self {
            shift,
            sigmas,
            timesteps,
        }
    }

    pub fn step(&self, model_output: &[f32], step_idx: usize, sample: &mut [f32]) {
        let dt = self.sigmas[step_idx + 1] - self.sigmas[step_idx];
        for (x, &v) in sample.iter_mut().zip(model_output.iter()) {
            *x += dt * v;
        }
    }
}

/// Standard SD1.5 / SDXL scaled-linear beta schedule helper.
fn build_alphas_cumprod(num_train_timesteps: usize, beta_start: f32, beta_end: f32) -> Vec<f32> {
    let sb0 = beta_start.sqrt();
    let sb1 = beta_end.sqrt();
    let mut alphas_cp = Vec::with_capacity(num_train_timesteps);
    let mut prod = 1.0f32;
    for i in 0..num_train_timesteps {
        let frac = i as f32 / (num_train_timesteps - 1) as f32;
        let sb = sb0 + frac * (sb1 - sb0);
        let beta = sb * sb;
        prod *= 1.0 - beta;
        alphas_cp.push(prod);
    }
    alphas_cp
}

/// Euler Discrete Scheduler (SDXL / SD 1.5).
#[derive(Debug, Clone)]
pub struct EulerDiscreteScheduler {
    pub timesteps: Vec<f32>,
    pub sigmas: Vec<f32>,
}

impl EulerDiscreteScheduler {
    pub fn new(num_inference_steps: usize) -> Self {
        let n = num_inference_steps.max(1);
        let alphas_cp = build_alphas_cumprod(1000, 0.00085, 0.012);
        let mut timesteps = Vec::with_capacity(n);
        let mut sigmas = Vec::with_capacity(n + 1);
        for i in 0..n {
            let t = 999.0 * (1.0 - i as f32 / (n as f32));
            let ti = (t.round() as usize).min(999);
            let acp = alphas_cp[ti];
            let sigma = ((1.0 - acp) / acp).sqrt();
            timesteps.push(t);
            sigmas.push(sigma);
        }
        sigmas.push(0.0);
        Self { timesteps, sigmas }
    }

    pub fn init_noise_sigma(&self) -> f32 {
        self.sigmas[0]
    }

    pub fn scale_model_input(&self, sample: &[f32], step_idx: usize) -> Vec<f32> {
        let s = self.sigmas[step_idx];
        let denom = (s * s + 1.0).sqrt();
        sample.iter().map(|&v| v / denom).collect()
    }

    pub fn step(&self, model_output: &[f32], step_idx: usize, sample: &mut [f32]) {
        let sigma = self.sigmas[step_idx];
        let sigma_next = self.sigmas[step_idx + 1];
        let dt = sigma_next - sigma;
        for (x, &eps) in sample.iter_mut().zip(model_output.iter()) {
            let pred_x0 = *x - sigma * eps;
            let deriv = (*x - pred_x0) / sigma.max(1e-6);
            *x += deriv * dt;
        }
    }
}

/// DDIM Scheduler (deterministic eta=0.0).
#[derive(Debug, Clone)]
pub struct DdimScheduler {
    pub timesteps: Vec<usize>,
    alphas_cp: Vec<f32>,
}

impl DdimScheduler {
    pub fn new(num_inference_steps: usize) -> Self {
        let n = num_inference_steps.max(1);
        let alphas_cp = build_alphas_cumprod(1000, 0.00085, 0.012);
        let step = 1000 / n;
        let timesteps: Vec<usize> = (0..n).map(|i| (n - 1 - i) * step).collect();
        Self {
            timesteps,
            alphas_cp,
        }
    }

    pub fn step(&self, model_output: &[f32], step_idx: usize, sample: &mut [f32]) {
        let t = self.timesteps[step_idx];
        let prev_t = self.timesteps.get(step_idx + 1).copied();
        let alpha_t = self.alphas_cp[t];
        let alpha_prev = prev_t.map(|pt| self.alphas_cp[pt]).unwrap_or(1.0);
        let sqrt_alpha_t = alpha_t.sqrt();
        let sqrt_one_minus_t = (1.0 - alpha_t).sqrt();
        let sqrt_alpha_prev = alpha_prev.sqrt();
        let sqrt_one_minus_prev = (1.0 - alpha_prev).sqrt();

        for (x, &eps) in sample.iter_mut().zip(model_output.iter()) {
            let x0 = (*x - sqrt_one_minus_t * eps) / sqrt_alpha_t.max(1e-6);
            *x = sqrt_alpha_prev * x0 + sqrt_one_minus_prev * eps;
        }
    }
}

/// DPM-Solver++ (2M) Multistep Scheduler for fast 15-25 step SD1.5/SDXL sampling.
#[derive(Debug, Clone)]
pub struct DpmSolverMultistepScheduler {
    pub timesteps: Vec<usize>,
    alphas_cp: Vec<f32>,
    prev_x0: Option<Vec<f32>>,
}

impl DpmSolverMultistepScheduler {
    pub fn new(num_inference_steps: usize) -> Self {
        let n = num_inference_steps.max(1);
        let alphas_cp = build_alphas_cumprod(1000, 0.00085, 0.012);
        let step = 1000 / n;
        let timesteps: Vec<usize> = (0..n).map(|i| (n - 1 - i) * step).collect();
        Self {
            timesteps,
            alphas_cp,
            prev_x0: None,
        }
    }

    pub fn step(&mut self, model_output: &[f32], step_idx: usize, sample: &mut [f32]) {
        let t = self.timesteps[step_idx];
        let alpha_t = self.alphas_cp[t];
        let sigma_t = (1.0 - alpha_t).sqrt();
        let alpha_s = self
            .timesteps
            .get(step_idx + 1)
            .map(|&nt| self.alphas_cp[nt])
            .unwrap_or(1.0);
        let sigma_s = (1.0 - alpha_s).sqrt();

        let lambda_t = (alpha_t.sqrt() / sigma_t.max(1e-6)).ln();
        let lambda_s = (alpha_s.sqrt() / sigma_s.max(1e-6)).ln();
        let h = lambda_s - lambda_t;

        let x0: Vec<f32> = sample
            .iter()
            .zip(model_output.iter())
            .map(|(&x, &eps)| (x - sigma_t * eps) / alpha_t.sqrt().max(1e-6))
            .collect();

        if let Some(prev) = &self.prev_x0 {
            let r = 1.0f32;
            for i in 0..sample.len() {
                let d1 = (1.0 + 0.5 / r) * x0[i] - (0.5 / r) * prev[i];
                sample[i] = (sigma_s / sigma_t.max(1e-6)) * sample[i]
                    - alpha_s.sqrt() * ((-h).exp() - 1.0) * d1;
            }
        } else {
            for i in 0..sample.len() {
                sample[i] = (sigma_s / sigma_t.max(1e-6)) * sample[i]
                    - alpha_s.sqrt() * ((-h).exp() - 1.0) * x0[i];
            }
        }
        self.prev_x0 = Some(x0);
    }
}

//! `studio.ferrous.matrix` — an 8×8 audio routing matrix.
//!
//! Eight mono inputs are supplied by the host through
//! [`MatrixProcessor::set_input`]. Each of the eight outputs is a weighted sum
//! of all inputs; output 0 and output 1 are also mixed onto the plugin's stereo
//! bus. The 64 gain parameters are addressed as `input * 8 + output`.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    MAX_BLOCK, PARAM_AUTOMATABLE, PARAM_SMOOTH,
};

/// Number of matrix inputs.
pub const MATRIX_INPUTS: usize = 8;
/// Number of matrix outputs.
pub const MATRIX_OUTPUTS: usize = 8;

/// Plugin descriptor for `studio.ferrous.matrix`.
pub struct MatrixPlugin {
    info: PluginInfo,
}

impl Default for MatrixPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl MatrixPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        let mut params = Vec::with_capacity(MATRIX_INPUTS * MATRIX_OUTPUTS);
        for input in 0..MATRIX_INPUTS {
            for output in 0..MATRIX_OUTPUTS {
                let default = if input == output { 1.0 } else { 0.0 };
                params.push(ParamInfo {
                    id: (input * MATRIX_OUTPUTS + output) as u32,
                    name: format!("In {} to Out {}", input + 1, output + 1),
                    unit: String::new(),
                    min: 0.0,
                    max: 1.0,
                    default,
                    flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                    steps: 0,
                });
            }
        }
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.matrix"),
                name: String::from("Matrix"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Eight-by-eight routing matrix with 64 gain cells; outputs 1 and 2 feed the stereo bus.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for MatrixPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(MatrixProcessor::new())
    }
}

/// Live matrix instance.
pub struct MatrixProcessor {
    gains: [f32; MATRIX_INPUTS * MATRIX_OUTPUTS],
    inputs: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
}

impl Default for MatrixProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl MatrixProcessor {
    /// Creates a matrix with identity diagonal routing.
    pub fn new() -> Self {
        let mut gains = [0.0; MATRIX_INPUTS * MATRIX_OUTPUTS];
        for index in 0..MATRIX_INPUTS.min(MATRIX_OUTPUTS) {
            gains[index * MATRIX_OUTPUTS + index] = 1.0;
        }
        Self {
            gains,
            inputs: (0..MATRIX_INPUTS).map(|_| vec![0.0; MAX_BLOCK]).collect(),
            outputs: (0..MATRIX_OUTPUTS).map(|_| vec![0.0; MAX_BLOCK]).collect(),
        }
    }

    /// Copies one mono input channel into the matrix. Extra samples beyond the
    /// internal block size are ignored.
    pub fn set_input(&mut self, index: usize, data: &[f32]) {
        if let Some(buffer) = self.inputs.get_mut(index) {
            let count = data.len().min(MAX_BLOCK);
            buffer[..count].copy_from_slice(&data[..count]);
        }
    }

    /// One matrix output. Only the first `ProcessContext::frames` samples are
    /// valid after a process call.
    pub fn output(&self, index: usize) -> &[f32] {
        &self.outputs[index.min(MATRIX_OUTPUTS - 1)]
    }
}

impl Processor for MatrixProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {
        for buffer in &mut self.inputs {
            buffer.fill(0.0);
        }
        for buffer in &mut self.outputs {
            buffer.fill(0.0);
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames().min(MAX_BLOCK).min(ctx.frames);
        for output in 0..MATRIX_OUTPUTS {
            self.outputs[output][..frames].fill(0.0);
            for input in 0..MATRIX_INPUTS {
                let gain = self.gains[input * MATRIX_OUTPUTS + output];
                if gain == 0.0 {
                    continue;
                }
                let source = &self.inputs[input];
                for i in 0..frames {
                    self.outputs[output][i] += source[i] * gain;
                }
            }
        }
        buffer.left[..frames].copy_from_slice(&self.outputs[0][..frames]);
        buffer.right[..frames].copy_from_slice(&self.outputs[1][..frames]);
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if let Some(cell) = self.gains.get_mut(id as usize) {
            *cell = value.clamp(0.0, 1.0);
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        self.gains.get(id as usize).copied().unwrap_or(0.0)
    }

    fn reset(&mut self) {
        for buffer in &mut self.inputs {
            buffer.fill(0.0);
        }
        for buffer in &mut self.outputs {
            buffer.fill(0.0);
        }
    }
}

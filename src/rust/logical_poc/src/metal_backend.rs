use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::sync::{Arc, Mutex, OnceLock};

use metal::{
    Buffer, CommandBuffer, CommandQueue, CompileOptions, ComputePipelineState, Device,
    MTLCommandBufferStatus, MTLResourceOptions, MTLSize,
};
use num_complex::Complex64;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::{prelude::*, ThreadPool, ThreadPoolBuilder};

use super::{
    detection_event_index, logical_pauli_support, project_patch, rotate_resource_patch, splitmix64,
    Counts, DestructiveBellCounts, PauliBasis, PauliCounts, PauliFrame, PauliTrialConfig,
    RepeatedBellCounts, TrialConfig, ANCILLA_LOCAL, AS_POSITIONS, BP_POSITIONS, DATA_QUBITS,
    PATCH_QUBITS, PATCH_STATE_SIZE, TOTAL_STATE_SIZE,
};

const THREADGROUP_SIZE: u64 = 256;
type RecycledBufferPool = HashMap<usize, Vec<(Buffer, Buffer)>>;

static SHARED_CONTEXT: OnceLock<Result<Arc<MetalContext>, String>> = OnceLock::new();
static THREAD_POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();

const METAL_SOURCE: &str = r#"
#include <metal_stdlib>

using namespace metal;

kernel void tensor_patches(
    device const float2 *control [[buffer(0)]],
    device const float2 *target [[buffer(1)]],
    device float2 *state [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint control_index = gid & 1023u;
    uint target_index = gid >> 10u;
    float2 left = control[control_index];
    float2 right = target[target_index];
    state[gid] = float2(
        left.x * right.x - left.y * right.y,
        left.x * right.y + left.y * right.x
    );
}

kernel void apply_x(
    device float2 *state [[buffer(0)]],
    constant uint &qubit [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint mask = 1u << qubit;
    uint lower = gid & (mask - 1u);
    uint upper = gid >> qubit;
    uint zero_index = (upper << (qubit + 1u)) | lower;
    uint one_index = zero_index | mask;
    float2 temporary = state[zero_index];
    state[zero_index] = state[one_index];
    state[one_index] = temporary;
}

kernel void apply_y(
    device float2 *state [[buffer(0)]],
    constant uint &qubit [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint mask = 1u << qubit;
    uint lower = gid & (mask - 1u);
    uint upper = gid >> qubit;
    uint zero_index = (upper << (qubit + 1u)) | lower;
    uint one_index = zero_index | mask;
    float2 zero = state[zero_index];
    float2 one = state[one_index];
    state[zero_index] = float2(one.y, -one.x);
    state[one_index] = float2(-zero.y, zero.x);
}

kernel void apply_z(
    device float2 *state [[buffer(0)]],
    constant uint &qubit [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint mask = 1u << qubit;
    if ((gid & mask) != 0u) {
        state[gid] = -state[gid];
    }
}

kernel void apply_sdag(
    device float2 *state [[buffer(0)]],
    constant uint &qubit [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint mask = 1u << qubit;
    if ((gid & mask) != 0u) {
        float2 amplitude = state[gid];
        state[gid] = float2(amplitude.y, -amplitude.x);
    }
}

kernel void apply_h(
    device float2 *state [[buffer(0)]],
    constant uint &qubit [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    uint mask = 1u << qubit;
    uint lower = gid & (mask - 1u);
    uint upper = gid >> qubit;
    uint zero_index = (upper << (qubit + 1u)) | lower;
    uint one_index = zero_index | mask;
    float2 zero = state[zero_index];
    float2 one = state[one_index];
    constexpr float scale = 0.7071067811865475244f;
    state[zero_index] = (zero + one) * scale;
    state[one_index] = (zero - one) * scale;
}

kernel void apply_rz(
    device float2 *state [[buffer(0)]],
    constant uint &qubit [[buffer(1)]],
    constant float &angle [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    float half_angle = 0.5f * angle;
    float phase_sign = ((gid & (1u << qubit)) == 0u) ? 1.0f : -1.0f;
    float2 phase = float2(cos(half_angle), phase_sign * sin(half_angle));
    float2 amplitude = state[gid];
    state[gid] = float2(
        amplitude.x * phase.x - amplitude.y * phase.y,
        amplitude.x * phase.y + amplitude.y * phase.x
    );
}

kernel void apply_cnot(
    device float2 *state [[buffer(0)]],
    constant uint &control [[buffer(1)]],
    constant uint &target [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint control_mask = 1u << control;
    uint target_mask = 1u << target;
    if ((gid & control_mask) != 0u && (gid & target_mask) == 0u) {
        uint other = gid | target_mask;
        float2 temporary = state[gid];
        state[gid] = state[other];
        state[other] = temporary;
    }
}

kernel void probability_one_partials(
    device const float2 *state [[buffer(0)]],
    device float *partials [[buffer(1)]],
    constant uint &qubit [[buffer(2)]],
    constant uint &length [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint local_id [[thread_index_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]]) {
    threadgroup float local_sum[256];
    float value = 0.0f;
    if (gid < length && (gid & (1u << qubit)) != 0u) {
        float2 amplitude = state[gid];
        value = dot(amplitude, amplitude);
    }
    local_sum[local_id] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (local_id < stride) {
            local_sum[local_id] += local_sum[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (local_id == 0u) {
        partials[group_id] = local_sum[0];
    }
}

kernel void collapse_measurement(
    device float2 *state [[buffer(0)]],
    constant uint &qubit [[buffer(1)]],
    constant uint &outcome [[buffer(2)]],
    constant float &scale [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint bit = (gid >> qubit) & 1u;
    state[gid] = (bit == outcome) ? state[gid] * scale : float2(0.0f);
}

struct MeasurementRecord {
    uint outcome;
    uint reported_outcome;
    float selected_probability;
};

uint hash_counter(uint value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

float counter_random(uint seed_low, uint seed_high, uint counter) {
    uint bits = hash_counter(seed_low ^ hash_counter(seed_high + counter));
    return float(bits >> 8) * (1.0f / 16777216.0f);
}

kernel void finalize_measurement(
    device const float *partials [[buffer(0)]],
    device MeasurementRecord *records [[buffer(1)]],
    constant uint &partial_count [[buffer(2)]],
    constant uint &record_index [[buffer(3)]],
    constant float &random_value [[buffer(4)]],
    uint local_id [[thread_index_in_threadgroup]]) {
    threadgroup float local_sum[256];
    float value = 0.0f;
    for (uint index = local_id; index < partial_count; index += 256u) {
        value += partials[index];
    }
    local_sum[local_id] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (local_id < stride) {
            local_sum[local_id] += local_sum[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (local_id == 0u) {
        float probability_one = clamp(local_sum[0], 0.0f, 1.0f);
        uint outcome = random_value < probability_one ? 1u : 0u;
        records[record_index].outcome = outcome;
        records[record_index].reported_outcome = outcome;
        records[record_index].selected_probability =
            outcome == 1u ? probability_one : 1.0f - probability_one;
    }
}

kernel void finalize_measurement_with_rng(
    device const float *partials [[buffer(0)]],
    device MeasurementRecord *records [[buffer(1)]],
    constant uint &partial_count [[buffer(2)]],
    constant uint &record_index [[buffer(3)]],
    constant uint &random_seed_low [[buffer(4)]],
    constant uint &random_seed_high [[buffer(5)]],
    constant uint &measurement_counter [[buffer(6)]],
    constant uint &readout_counter [[buffer(7)]],
    constant float &readout_error_rate [[buffer(8)]],
    uint local_id [[thread_index_in_threadgroup]]) {
    threadgroup float local_sum[256];
    float value = 0.0f;
    for (uint index = local_id; index < partial_count; index += 256u) {
        value += partials[index];
    }
    local_sum[local_id] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (local_id < stride) {
            local_sum[local_id] += local_sum[local_id + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (local_id == 0u) {
        float probability_one = clamp(local_sum[0], 0.0f, 1.0f);
        uint outcome = counter_random(
            random_seed_low,
            random_seed_high,
            measurement_counter
        ) < probability_one ? 1u : 0u;
        bool readout_flipped = readout_error_rate > 0.0f
            && counter_random(random_seed_low, random_seed_high, readout_counter)
                < readout_error_rate;
        records[record_index].outcome = outcome;
        records[record_index].reported_outcome = readout_flipped ? outcome ^ 1u : outcome;
        records[record_index].selected_probability =
            outcome == 1u ? probability_one : 1.0f - probability_one;
    }
}

kernel void collapse_recorded_measurement(
    device float2 *state [[buffer(0)]],
    device const MeasurementRecord *records [[buffer(1)]],
    constant uint &qubit [[buffer(2)]],
    constant uint &record_index [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    MeasurementRecord record = records[record_index];
    uint bit = (gid >> qubit) & 1u;
    float scale = record.selected_probability > 1.0e-15f
        ? rsqrt(record.selected_probability)
        : 0.0f;
    state[gid] = bit == record.outcome ? state[gid] * scale : float2(0.0f);
}

kernel void reset_recorded_one(
    device float2 *state [[buffer(0)]],
    device const MeasurementRecord *records [[buffer(1)]],
    constant uint &qubit [[buffer(2)]],
    constant uint &record_index [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (records[record_index].outcome == 0u) {
        return;
    }
    uint mask = 1u << qubit;
    uint lower = gid & (mask - 1u);
    uint upper = gid >> qubit;
    uint zero_index = (upper << (qubit + 1u)) | lower;
    uint one_index = zero_index | mask;
    float2 temporary = state[zero_index];
    state[zero_index] = state[one_index];
    state[one_index] = temporary;
}

kernel void apply_z_stabilizer(
    device float2 *state [[buffer(0)]],
    constant uint &ancilla [[buffer(1)]],
    constant uint &data_mask [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint ancilla_mask = 1u << ancilla;
    uint lower = gid & (ancilla_mask - 1u);
    uint upper = gid >> ancilla;
    uint zero_index = (upper << (ancilla + 1u)) | lower;
    if ((popcount(zero_index & data_mask) & 1u) != 0u) {
        uint one_index = zero_index | ancilla_mask;
        float2 temporary = state[zero_index];
        state[zero_index] = state[one_index];
        state[one_index] = temporary;
    }
}

kernel void apply_x_stabilizer(
    device float2 *state [[buffer(0)]],
    constant uint &ancilla [[buffer(1)]],
    constant uint &data_mask [[buffer(2)]],
    constant uint &pivot_mask [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint ancilla_mask = 1u << ancilla;
    uint lower = gid & (ancilla_mask - 1u);
    uint upper = gid >> ancilla;
    uint zero_index = (upper << (ancilla + 1u)) | lower;
    if ((zero_index & pivot_mask) != 0u) {
        return;
    }
    uint paired_zero_index = zero_index ^ data_mask;
    uint one_index = zero_index | ancilla_mask;
    uint paired_one_index = paired_zero_index | ancilla_mask;
    constexpr float scale = 0.7071067811865475244f;
    float2 first_zero = (state[zero_index] + state[one_index]) * scale;
    float2 first_one = (state[zero_index] - state[one_index]) * scale;
    float2 paired_first_zero =
        (state[paired_zero_index] + state[paired_one_index]) * scale;
    float2 paired_first_one =
        (state[paired_zero_index] - state[paired_one_index]) * scale;
    state[zero_index] = (first_zero + paired_first_one) * scale;
    state[one_index] = (first_zero - paired_first_one) * scale;
    state[paired_zero_index] = (paired_first_zero + first_one) * scale;
    state[paired_one_index] = (paired_first_zero - first_one) * scale;
}

"#;

#[derive(Clone, Copy)]
#[repr(C)]
struct Complex32 {
    real: f32,
    imaginary: f32,
}

impl From<Complex64> for Complex32 {
    fn from(value: Complex64) -> Self {
        Self {
            real: value.re as f32,
            imaginary: value.im as f32,
        }
    }
}

impl From<Complex32> for Complex64 {
    fn from(value: Complex32) -> Self {
        Self::new(value.real as f64, value.imaginary as f64)
    }
}

enum GateOperation {
    X(usize),
    Y(usize),
    Z(usize),
    H(usize),
    Sdag(usize),
    Rz(usize, f64),
    Cnot(usize, usize),
    XStabilizer(usize, u32),
    ZStabilizer(usize, u32),
}

#[derive(Clone, Copy)]
struct PendingMeasurement {
    qubit: usize,
    outcome: u8,
    probability: f64,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct MeasurementRecord {
    outcome: u32,
    reported_outcome: u32,
    selected_probability: f32,
}

struct MetalContext {
    device: Device,
    queue: CommandQueue,
    tensor_pipeline: ComputePipelineState,
    x_pipeline: ComputePipelineState,
    y_pipeline: ComputePipelineState,
    z_pipeline: ComputePipelineState,
    h_pipeline: ComputePipelineState,
    sdag_pipeline: ComputePipelineState,
    rz_pipeline: ComputePipelineState,
    cnot_pipeline: ComputePipelineState,
    probability_pipeline: ComputePipelineState,
    collapse_pipeline: ComputePipelineState,
    finalize_measurement_pipeline: ComputePipelineState,
    finalize_measurement_rng_pipeline: ComputePipelineState,
    collapse_recorded_pipeline: ComputePipelineState,
    reset_recorded_pipeline: ComputePipelineState,
    x_stabilizer_pipeline: ComputePipelineState,
    z_stabilizer_pipeline: ComputePipelineState,
    recycled_buffers: Mutex<RecycledBufferPool>,
}

impl MetalContext {
    fn new() -> Result<Self, String> {
        let device =
            Device::system_default().ok_or_else(|| "No Metal device is available".to_owned())?;
        let library = device
            .new_library_with_source(METAL_SOURCE, &CompileOptions::new())
            .map_err(|error| format!("Failed to compile Metal kernels: {error}"))?;
        let pipeline = |name: &str| -> Result<ComputePipelineState, String> {
            let function = library
                .get_function(name, None)
                .map_err(|error| format!("Metal function {name} is unavailable: {error}"))?;
            device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|error| format!("Failed to build Metal pipeline {name}: {error}"))
        };
        Ok(Self {
            queue: device.new_command_queue(),
            tensor_pipeline: pipeline("tensor_patches")?,
            x_pipeline: pipeline("apply_x")?,
            y_pipeline: pipeline("apply_y")?,
            z_pipeline: pipeline("apply_z")?,
            h_pipeline: pipeline("apply_h")?,
            sdag_pipeline: pipeline("apply_sdag")?,
            rz_pipeline: pipeline("apply_rz")?,
            cnot_pipeline: pipeline("apply_cnot")?,
            probability_pipeline: pipeline("probability_one_partials")?,
            collapse_pipeline: pipeline("collapse_measurement")?,
            finalize_measurement_pipeline: pipeline("finalize_measurement")?,
            finalize_measurement_rng_pipeline: pipeline("finalize_measurement_with_rng")?,
            collapse_recorded_pipeline: pipeline("collapse_recorded_measurement")?,
            reset_recorded_pipeline: pipeline("reset_recorded_one")?,
            x_stabilizer_pipeline: pipeline("apply_x_stabilizer")?,
            z_stabilizer_pipeline: pipeline("apply_z_stabilizer")?,
            recycled_buffers: Mutex::new(HashMap::new()),
            device,
        })
    }

    fn pipeline_for(&self, operation: &GateOperation) -> &ComputePipelineState {
        match operation {
            GateOperation::X(_) => &self.x_pipeline,
            GateOperation::Y(_) => &self.y_pipeline,
            GateOperation::Z(_) => &self.z_pipeline,
            GateOperation::H(_) => &self.h_pipeline,
            GateOperation::Sdag(_) => &self.sdag_pipeline,
            GateOperation::Rz(_, _) => &self.rz_pipeline,
            GateOperation::Cnot(_, _) => &self.cnot_pipeline,
            GateOperation::XStabilizer(_, _) => &self.x_stabilizer_pipeline,
            GateOperation::ZStabilizer(_, _) => &self.z_stabilizer_pipeline,
        }
    }

    fn take_buffers(&self, length: usize) -> Result<(Buffer, Buffer), String> {
        if let Some(buffers) = self
            .recycled_buffers
            .lock()
            .map_err(|error| error.to_string())?
            .get_mut(&length)
            .and_then(Vec::pop)
        {
            return Ok(buffers);
        }
        let partial_count = length.div_ceil(THREADGROUP_SIZE as usize);
        Ok((
            self.device.new_buffer(
                (length * size_of::<Complex32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            self.device.new_buffer(
                (partial_count * size_of::<f32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            ),
        ))
    }

    fn return_buffers(&self, length: usize, state: Buffer, partials: Buffer) {
        if let Ok(mut buffers) = self.recycled_buffers.lock() {
            buffers.entry(length).or_default().push((state, partials));
        }
    }
}

struct MetalState {
    context: Arc<MetalContext>,
    state: Buffer,
    partials: Buffer,
    length: usize,
    partial_count: usize,
    measurement_records: Buffer,
}

impl MetalState {
    fn from_complex(context: Arc<MetalContext>, state: &[Complex64]) -> Result<Self, String> {
        if !state.len().is_power_of_two() {
            return Err("Metal state length must be a power of two".to_owned());
        }
        let converted: Vec<Complex32> = state.iter().copied().map(Complex32::from).collect();
        let metal_state = Self::empty(context, state.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                converted.as_ptr(),
                metal_state.state.contents().cast::<Complex32>(),
                converted.len(),
            );
        }
        Ok(metal_state)
    }

    fn tensor_patches(
        context: Arc<MetalContext>,
        control: &[Complex64],
        target: &[Complex64],
    ) -> Result<Self, String> {
        let command_buffer = context.queue.new_command_buffer();
        let (state, control_buffer, target_buffer) =
            Self::encode_tensor_patches(Arc::clone(&context), control, target, command_buffer)?;
        complete(command_buffer)?;
        drop((control_buffer, target_buffer));
        Ok(state)
    }

    fn encode_tensor_patches(
        context: Arc<MetalContext>,
        control: &[Complex64],
        target: &[Complex64],
        command_buffer: &metal::CommandBufferRef,
    ) -> Result<(Self, Buffer, Buffer), String> {
        Self::encode_tensor_patches_with_measurement_capacity(
            context,
            control,
            target,
            command_buffer,
            DATA_QUBITS,
        )
    }

    fn encode_tensor_patches_with_measurement_capacity(
        context: Arc<MetalContext>,
        control: &[Complex64],
        target: &[Complex64],
        command_buffer: &metal::CommandBufferRef,
        measurement_capacity: usize,
    ) -> Result<(Self, Buffer, Buffer), String> {
        if control.len() != PATCH_STATE_SIZE || target.len() != PATCH_STATE_SIZE {
            return Err(format!(
                "Metal tensor input patches must contain {PATCH_STATE_SIZE} amplitudes"
            ));
        }
        let control_data: Vec<Complex32> = control.iter().copied().map(Complex32::from).collect();
        let target_data: Vec<Complex32> = target.iter().copied().map(Complex32::from).collect();
        let control_buffer = context.device.new_buffer_with_data(
            control_data.as_ptr().cast::<c_void>(),
            size_of_val(control_data.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let target_buffer = context.device.new_buffer_with_data(
            target_data.as_ptr().cast::<c_void>(),
            size_of_val(target_data.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let state = Self::empty_with_measurement_capacity(
            Arc::clone(&context),
            TOTAL_STATE_SIZE,
            measurement_capacity,
        )?;
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&context.tensor_pipeline);
        encoder.set_buffer(0, Some(&control_buffer), 0);
        encoder.set_buffer(1, Some(&target_buffer), 0);
        encoder.set_buffer(2, Some(&state.state), 0);
        encoder.dispatch_threads(
            grid_size(TOTAL_STATE_SIZE),
            threadgroup_size(&context.tensor_pipeline),
        );
        encoder.end_encoding();
        Ok((state, control_buffer, target_buffer))
    }

    fn empty(context: Arc<MetalContext>, length: usize) -> Result<Self, String> {
        Self::empty_with_measurement_capacity(context, length, DATA_QUBITS)
    }

    fn empty_with_measurement_capacity(
        context: Arc<MetalContext>,
        length: usize,
        measurement_capacity: usize,
    ) -> Result<Self, String> {
        if measurement_capacity == 0 {
            return Err("measurement_capacity must be positive".to_owned());
        }
        let partial_count = length.div_ceil(THREADGROUP_SIZE as usize);
        let (state, partials) = context.take_buffers(length)?;
        Ok(Self {
            measurement_records: context.device.new_buffer(
                (measurement_capacity * size_of::<MeasurementRecord>()) as u64,
                MTLResourceOptions::StorageModeShared,
            ),
            context,
            state,
            partials,
            length,
            partial_count,
        })
    }

    fn run_operations(&self, operations: &[GateOperation]) -> Result<(), String> {
        if operations.is_empty() {
            return Ok(());
        }
        let command_buffer = self.context.queue.new_command_buffer();
        self.encode_operations(command_buffer, operations);
        complete(command_buffer)
    }

    fn encode_operations(
        &self,
        command_buffer: &metal::CommandBufferRef,
        operations: &[GateOperation],
    ) {
        for operation in operations {
            let encoder = command_buffer.new_compute_command_encoder();
            let pipeline = self.context.pipeline_for(operation);
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(0, Some(&self.state), 0);
            let thread_count = match operation {
                GateOperation::X(qubit)
                | GateOperation::Y(qubit)
                | GateOperation::Z(qubit)
                | GateOperation::H(qubit)
                | GateOperation::Sdag(qubit) => {
                    set_value(encoder, 1, &(*qubit as u32));
                    if matches!(
                        operation,
                        GateOperation::X(_) | GateOperation::Y(_) | GateOperation::H(_)
                    ) {
                        self.length / 2
                    } else {
                        self.length
                    }
                }
                GateOperation::Rz(qubit, angle) => {
                    set_value(encoder, 1, &(*qubit as u32));
                    set_value(encoder, 2, &(*angle as f32));
                    self.length
                }
                GateOperation::Cnot(control, target) => {
                    set_value(encoder, 1, &(*control as u32));
                    set_value(encoder, 2, &(*target as u32));
                    self.length
                }
                GateOperation::XStabilizer(ancilla, data_mask) => {
                    let pivot_mask = data_mask & data_mask.wrapping_neg();
                    set_value(encoder, 1, &(*ancilla as u32));
                    set_value(encoder, 2, data_mask);
                    set_value(encoder, 3, &pivot_mask);
                    self.length / 2
                }
                GateOperation::ZStabilizer(ancilla, data_mask) => {
                    set_value(encoder, 1, &(*ancilla as u32));
                    set_value(encoder, 2, data_mask);
                    self.length / 2
                }
            };
            encoder.dispatch_threads(grid_size(thread_count), threadgroup_size(pipeline));
            encoder.end_encoding();
        }
    }

    fn probability_one(&self, qubit: usize) -> Result<f64, String> {
        let command_buffer = self.context.queue.new_command_buffer();
        self.encode_probability(command_buffer, qubit);
        complete(command_buffer)?;
        Ok(self.read_probability())
    }

    fn probability_after_transition(
        &self,
        previous: Option<PendingMeasurement>,
        operations: &[GateOperation],
        qubit: usize,
    ) -> Result<f64, String> {
        let command_buffer = self.context.queue.new_command_buffer();
        if let Some(measurement) = previous {
            self.encode_collapse(command_buffer, measurement);
        }
        self.encode_operations(command_buffer, operations);
        self.encode_probability(command_buffer, qubit);
        complete(command_buffer)?;
        Ok(self.read_probability())
    }

    fn encode_probability(&self, command_buffer: &metal::CommandBufferRef, qubit: usize) {
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.context.probability_pipeline);
        encoder.set_buffer(0, Some(&self.state), 0);
        encoder.set_buffer(1, Some(&self.partials), 0);
        set_value(encoder, 2, &(qubit as u32));
        set_value(encoder, 3, &(self.length as u32));
        encoder.dispatch_thread_groups(
            MTLSize {
                width: self.partial_count as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: THREADGROUP_SIZE,
                height: 1,
                depth: 1,
            },
        );
        encoder.end_encoding();
    }

    fn encode_recorded_measurement(
        &self,
        command_buffer: &metal::CommandBufferRef,
        qubit: usize,
        record_index: usize,
        random_value: f32,
    ) {
        self.encode_probability(command_buffer, qubit);

        let finalize = command_buffer.new_compute_command_encoder();
        finalize.set_compute_pipeline_state(&self.context.finalize_measurement_pipeline);
        finalize.set_buffer(0, Some(&self.partials), 0);
        finalize.set_buffer(1, Some(&self.measurement_records), 0);
        set_value(finalize, 2, &(self.partial_count as u32));
        set_value(finalize, 3, &(record_index as u32));
        set_value(finalize, 4, &random_value);
        finalize.dispatch_threads(
            MTLSize {
                width: THREADGROUP_SIZE,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: THREADGROUP_SIZE,
                height: 1,
                depth: 1,
            },
        );
        finalize.end_encoding();

        let collapse = command_buffer.new_compute_command_encoder();
        collapse.set_compute_pipeline_state(&self.context.collapse_recorded_pipeline);
        collapse.set_buffer(0, Some(&self.state), 0);
        collapse.set_buffer(1, Some(&self.measurement_records), 0);
        set_value(collapse, 2, &(qubit as u32));
        set_value(collapse, 3, &(record_index as u32));
        collapse.dispatch_threads(
            grid_size(self.length),
            threadgroup_size(&self.context.collapse_recorded_pipeline),
        );
        collapse.end_encoding();
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_recorded_measurement_with_rng(
        &self,
        command_buffer: &metal::CommandBufferRef,
        qubit: usize,
        record_index: usize,
        random_seed: u64,
        measurement_counter: u32,
        readout_counter: u32,
        readout_error_rate: f64,
    ) {
        self.encode_probability(command_buffer, qubit);

        let finalize = command_buffer.new_compute_command_encoder();
        finalize.set_compute_pipeline_state(&self.context.finalize_measurement_rng_pipeline);
        finalize.set_buffer(0, Some(&self.partials), 0);
        finalize.set_buffer(1, Some(&self.measurement_records), 0);
        set_value(finalize, 2, &(self.partial_count as u32));
        set_value(finalize, 3, &(record_index as u32));
        set_value(finalize, 4, &(random_seed as u32));
        set_value(finalize, 5, &((random_seed >> 32) as u32));
        set_value(finalize, 6, &measurement_counter);
        set_value(finalize, 7, &readout_counter);
        set_value(finalize, 8, &(readout_error_rate as f32));
        finalize.dispatch_threads(
            MTLSize {
                width: THREADGROUP_SIZE,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: THREADGROUP_SIZE,
                height: 1,
                depth: 1,
            },
        );
        finalize.end_encoding();

        let collapse = command_buffer.new_compute_command_encoder();
        collapse.set_compute_pipeline_state(&self.context.collapse_recorded_pipeline);
        collapse.set_buffer(0, Some(&self.state), 0);
        collapse.set_buffer(1, Some(&self.measurement_records), 0);
        set_value(collapse, 2, &(qubit as u32));
        set_value(collapse, 3, &(record_index as u32));
        collapse.dispatch_threads(
            grid_size(self.length),
            threadgroup_size(&self.context.collapse_recorded_pipeline),
        );
        collapse.end_encoding();
    }

    fn encode_recorded_reset(
        &self,
        command_buffer: &metal::CommandBufferRef,
        qubit: usize,
        record_index: usize,
    ) {
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.context.reset_recorded_pipeline);
        encoder.set_buffer(0, Some(&self.state), 0);
        encoder.set_buffer(1, Some(&self.measurement_records), 0);
        set_value(encoder, 2, &(qubit as u32));
        set_value(encoder, 3, &(record_index as u32));
        encoder.dispatch_threads(
            grid_size(self.length / 2),
            threadgroup_size(&self.context.reset_recorded_pipeline),
        );
        encoder.end_encoding();
    }

    fn recorded_outcomes(&self, count: usize) -> Vec<u8> {
        self.recorded_outcomes_from(0, count)
    }

    fn recorded_outcomes_from(&self, start: usize, count: usize) -> Vec<u8> {
        let records = unsafe {
            std::slice::from_raw_parts(
                self.measurement_records
                    .contents()
                    .cast::<MeasurementRecord>()
                    .add(start),
                count,
            )
        };
        records.iter().map(|record| record.outcome as u8).collect()
    }

    fn recorded_reported_outcomes_from(&self, start: usize, count: usize) -> Vec<u8> {
        let records = unsafe {
            std::slice::from_raw_parts(
                self.measurement_records
                    .contents()
                    .cast::<MeasurementRecord>()
                    .add(start),
                count,
            )
        };
        records
            .iter()
            .map(|record| record.reported_outcome as u8)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_stabilizer_measurements(
        &self,
        command_buffer: &metal::CommandBufferRef,
        positions: &[&[usize]],
        x_type: bool,
        qubit_offset: usize,
        ancilla: usize,
        operation_batches: Option<&[Vec<GateOperation>]>,
        random_values: &[f32],
    ) {
        self.encode_stabilizer_measurements_at(
            command_buffer,
            positions,
            x_type,
            qubit_offset,
            ancilla,
            operation_batches,
            random_values,
            0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_stabilizer_measurements_at(
        &self,
        command_buffer: &metal::CommandBufferRef,
        positions: &[&[usize]],
        x_type: bool,
        qubit_offset: usize,
        ancilla: usize,
        operation_batches: Option<&[Vec<GateOperation>]>,
        random_values: &[f32],
        record_offset: usize,
    ) {
        for (local_record_index, stabilizer) in positions.iter().enumerate() {
            let record_index = record_offset + local_record_index;
            if local_record_index > 0 {
                self.encode_recorded_reset(command_buffer, ancilla, record_index - 1);
            }
            if let Some(batches) = operation_batches {
                self.encode_operations(command_buffer, &batches[local_record_index]);
            } else {
                let data_mask = stabilizer.iter().fold(0u32, |mask, &local_qubit| {
                    mask | (1u32 << (qubit_offset + local_qubit))
                });
                self.encode_operations(
                    command_buffer,
                    &[if x_type {
                        GateOperation::XStabilizer(ancilla, data_mask)
                    } else {
                        GateOperation::ZStabilizer(ancilla, data_mask)
                    }],
                );
            }
            self.encode_recorded_measurement(
                command_buffer,
                ancilla,
                record_index,
                random_values[local_record_index],
            );
        }
        self.encode_recorded_reset(command_buffer, ancilla, record_offset + positions.len() - 1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_stabilizer_measurements_with_rng_at(
        &self,
        command_buffer: &metal::CommandBufferRef,
        positions: &[&[usize]],
        x_type: bool,
        qubit_offset: usize,
        ancilla: usize,
        operation_batches: Option<&[Vec<GateOperation>]>,
        random_seed: u64,
        random_counter: &mut u32,
        readout_error_rate: f64,
        record_offset: usize,
    ) {
        for (local_record_index, stabilizer) in positions.iter().enumerate() {
            let record_index = record_offset + local_record_index;
            if local_record_index > 0 {
                self.encode_recorded_reset(command_buffer, ancilla, record_index - 1);
            }
            if let Some(batches) = operation_batches {
                self.encode_operations(command_buffer, &batches[local_record_index]);
            } else {
                let data_mask = stabilizer.iter().fold(0u32, |mask, &local_qubit| {
                    mask | (1u32 << (qubit_offset + local_qubit))
                });
                self.encode_operations(
                    command_buffer,
                    &[if x_type {
                        GateOperation::XStabilizer(ancilla, data_mask)
                    } else {
                        GateOperation::ZStabilizer(ancilla, data_mask)
                    }],
                );
            }
            self.encode_recorded_measurement_with_rng(
                command_buffer,
                ancilla,
                record_index,
                random_seed,
                *random_counter,
                random_counter.wrapping_add(1),
                readout_error_rate,
            );
            *random_counter = random_counter.wrapping_add(2);
        }
        self.encode_recorded_reset(command_buffer, ancilla, record_offset + positions.len() - 1);
    }

    fn encode_data_measurements(
        &self,
        command_buffer: &metal::CommandBufferRef,
        qubit_offset: usize,
        x_basis: bool,
        random_values: &[f32],
    ) {
        for (record_index, &random_value) in random_values.iter().enumerate() {
            let qubit = qubit_offset + record_index;
            if x_basis {
                self.encode_operations(command_buffer, &[GateOperation::H(qubit)]);
            }
            self.encode_recorded_measurement(command_buffer, qubit, record_index, random_value);
        }
    }

    fn encode_pauli_measurements(
        &self,
        command_buffer: &metal::CommandBufferRef,
        support: &[(usize, u8)],
        random_values: &[f32],
    ) {
        for (record_index, (&(qubit, pauli), &random_value)) in
            support.iter().zip(random_values).enumerate()
        {
            let mut operations = Vec::with_capacity(2);
            rotate_to_measurement_basis_operations(&mut operations, qubit, pauli);
            self.encode_operations(command_buffer, &operations);
            self.encode_recorded_measurement(command_buffer, qubit, record_index, random_value);
        }
    }

    fn read_probability(&self) -> f64 {
        let partials = unsafe {
            std::slice::from_raw_parts(self.partials.contents().cast::<f32>(), self.partial_count)
        };
        partials
            .iter()
            .map(|&value| value as f64)
            .sum::<f64>()
            .clamp(0.0, 1.0)
    }

    fn finish_transition(
        &self,
        previous: Option<PendingMeasurement>,
        operations: &[GateOperation],
    ) -> Result<(), String> {
        if previous.is_none() && operations.is_empty() {
            return Ok(());
        }
        let command_buffer = self.context.queue.new_command_buffer();
        if let Some(measurement) = previous {
            self.encode_collapse(command_buffer, measurement);
        }
        self.encode_operations(command_buffer, operations);
        complete(command_buffer)
    }

    fn encode_collapse(
        &self,
        command_buffer: &metal::CommandBufferRef,
        measurement: PendingMeasurement,
    ) {
        if measurement.probability <= 1.0e-15 {
            return;
        }
        let scale = measurement.probability.sqrt().recip() as f32;
        let encoder = command_buffer.new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&self.context.collapse_pipeline);
        encoder.set_buffer(0, Some(&self.state), 0);
        set_value(encoder, 1, &(measurement.qubit as u32));
        set_value(encoder, 2, &(measurement.outcome as u32));
        set_value(encoder, 3, &scale);
        encoder.dispatch_threads(
            grid_size(self.length),
            threadgroup_size(&self.context.collapse_pipeline),
        );
        encoder.end_encoding();
    }

    fn to_complex64(&self) -> Vec<Complex64> {
        let values = unsafe {
            std::slice::from_raw_parts(self.state.contents().cast::<Complex32>(), self.length)
        };
        values.iter().copied().map(Complex64::from).collect()
    }
}

impl Drop for MetalState {
    fn drop(&mut self) {
        self.context
            .return_buffers(self.length, self.state.to_owned(), self.partials.to_owned());
    }
}

fn grid_size(length: usize) -> MTLSize {
    MTLSize {
        width: length as u64,
        height: 1,
        depth: 1,
    }
}

fn threadgroup_size(pipeline: &ComputePipelineState) -> MTLSize {
    MTLSize {
        width: pipeline.thread_execution_width().min(THREADGROUP_SIZE),
        height: 1,
        depth: 1,
    }
}

fn set_value<T>(encoder: &metal::ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        size_of::<T>() as u64,
        std::ptr::from_ref(value).cast::<c_void>(),
    );
}

fn complete(command_buffer: &metal::CommandBufferRef) -> Result<(), String> {
    command_buffer.commit();
    wait_for_completion(command_buffer)
}

fn wait_for_completion(command_buffer: &metal::CommandBufferRef) -> Result<(), String> {
    command_buffer.wait_until_completed();
    check_completion_status(command_buffer)
}

fn check_completion_status(command_buffer: &metal::CommandBufferRef) -> Result<(), String> {
    if command_buffer.status() == MTLCommandBufferStatus::Error {
        return Err("Metal command buffer execution failed".to_owned());
    }
    Ok(())
}

fn wait_for_batch_completion(command_buffers: &[CommandBuffer]) -> Result<(), String> {
    if let Some(last_command_buffer) = command_buffers.last() {
        last_command_buffer.wait_until_completed();
    }
    for command_buffer in command_buffers {
        check_completion_status(command_buffer)?;
    }
    Ok(())
}

fn shared_context() -> Result<Arc<MetalContext>, String> {
    SHARED_CONTEXT
        .get_or_init(|| MetalContext::new().map(Arc::new))
        .clone()
}

fn thread_pool(threads: usize) -> Result<Arc<ThreadPool>, String> {
    let pools = THREAD_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut pools = pools.lock().map_err(|error| error.to_string())?;
    if let Some(pool) = pools.get(&threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| error.to_string())?,
    );
    pools.insert(threads, Arc::clone(&pool));
    Ok(pool)
}

fn push_pauli(operations: &mut Vec<GateOperation>, qubit: usize, pauli: usize) {
    match pauli {
        0 => {}
        1 => operations.push(GateOperation::X(qubit)),
        2 => operations.push(GateOperation::Y(qubit)),
        3 => operations.push(GateOperation::Z(qubit)),
        _ => unreachable!("Pauli index must be in 0..=3"),
    }
}

fn push_two_qubit_depolarizing<R: Rng + ?Sized>(
    operations: &mut Vec<GateOperation>,
    qubit0: usize,
    qubit1: usize,
    error_rate: f64,
    rng: &mut R,
) {
    if error_rate <= 0.0 || rng.gen::<f64>() >= error_rate {
        return;
    }
    let error_index = rng.gen_range(1usize..16usize);
    push_pauli(operations, qubit0, error_index & 0b11);
    push_pauli(operations, qubit1, (error_index >> 2) & 0b11);
}

fn noisy_readout_bit<R: Rng + ?Sized>(outcome: u8, readout_error_rate: f64, rng: &mut R) -> u8 {
    if readout_error_rate > 0.0 && rng.gen::<f64>() < readout_error_rate {
        outcome ^ 1
    } else {
        outcome
    }
}

fn noisy_readout_bit_from_random(outcome: u8, readout_error_rate: f64, random_value: f64) -> u8 {
    if readout_error_rate > 0.0 && random_value < readout_error_rate {
        outcome ^ 1
    } else {
        outcome
    }
}

fn noisy_stabilizer_operations<R: Rng + ?Sized>(
    positions: &[&[usize]],
    x_type: bool,
    qubit_offset: usize,
    ancilla: usize,
    operation_error_rate: f64,
    rng: &mut R,
) -> (Vec<Vec<GateOperation>>, Vec<f32>) {
    let mut batches = Vec::with_capacity(positions.len());
    let mut random_values = Vec::with_capacity(positions.len());
    for stabilizer in positions {
        let mut operations = Vec::with_capacity((2 * stabilizer.len()) + 2);
        if x_type {
            operations.push(GateOperation::H(ancilla));
        }
        for &local_qubit in *stabilizer {
            let data_qubit = qubit_offset + local_qubit;
            if x_type {
                operations.push(GateOperation::Cnot(ancilla, data_qubit));
            } else {
                operations.push(GateOperation::Cnot(data_qubit, ancilla));
            }
            push_two_qubit_depolarizing(
                &mut operations,
                ancilla,
                data_qubit,
                operation_error_rate,
                rng,
            );
        }
        if x_type {
            operations.push(GateOperation::H(ancilla));
        }
        batches.push(operations);
        random_values.push(rng.gen::<f64>() as f32);
    }
    (batches, random_values)
}

fn noisy_stabilizer_operation_batches<R: Rng + ?Sized>(
    positions: &[&[usize]],
    x_type: bool,
    qubit_offset: usize,
    ancilla: usize,
    operation_error_rate: f64,
    rng: &mut R,
) -> Vec<Vec<GateOperation>> {
    let mut batches = Vec::with_capacity(positions.len());
    for stabilizer in positions {
        let mut operations = Vec::with_capacity((2 * stabilizer.len()) + 2);
        if x_type {
            operations.push(GateOperation::H(ancilla));
        }
        for &local_qubit in *stabilizer {
            let data_qubit = qubit_offset + local_qubit;
            if x_type {
                operations.push(GateOperation::Cnot(ancilla, data_qubit));
            } else {
                operations.push(GateOperation::Cnot(data_qubit, ancilla));
            }
            push_two_qubit_depolarizing(
                &mut operations,
                ancilla,
                data_qubit,
                operation_error_rate,
                rng,
            );
        }
        if x_type {
            operations.push(GateOperation::H(ancilla));
        }
        batches.push(operations);
    }
    batches
}

fn sample_measurement<R: Rng + ?Sized>(
    qubit: usize,
    probability_one: f64,
    rng: &mut R,
) -> PendingMeasurement {
    let outcome = u8::from(rng.gen::<f64>() < probability_one);
    PendingMeasurement {
        qubit,
        outcome,
        probability: if outcome == 1 {
            probability_one
        } else {
            1.0 - probability_one
        },
    }
}

fn apply_transversal_cnot<R: Rng + ?Sized>(
    state: &MetalState,
    operation_error_rate: f64,
    rng: &mut R,
) -> Result<(), String> {
    state.run_operations(&transversal_cnot_operations(operation_error_rate, rng))
}

fn transversal_cnot_operations<R: Rng + ?Sized>(
    operation_error_rate: f64,
    rng: &mut R,
) -> Vec<GateOperation> {
    let mut operations = Vec::with_capacity(DATA_QUBITS * 3);
    for local_qubit in 0..DATA_QUBITS {
        let control = local_qubit;
        let target = PATCH_QUBITS + local_qubit;
        operations.push(GateOperation::Cnot(control, target));
        push_two_qubit_depolarizing(&mut operations, control, target, operation_error_rate, rng);
    }
    operations
}

fn measure_stabilizers_legacy<R: Rng + ?Sized>(
    state: &MetalState,
    positions: &[&[usize]],
    x_type: bool,
    qubit_offset: usize,
    ancilla: usize,
    operation_error_rate: f64,
    rng: &mut R,
) -> Result<Vec<u8>, String> {
    let mut syndrome = Vec::with_capacity(positions.len());
    let mut previous = None;
    for stabilizer in positions {
        let mut operations = Vec::with_capacity(2);
        if previous.is_some_and(|measurement: PendingMeasurement| measurement.outcome == 1) {
            operations.push(GateOperation::X(ancilla));
        }
        if operation_error_rate > 0.0 {
            if x_type {
                operations.push(GateOperation::H(ancilla));
            }
            for &local_qubit in *stabilizer {
                let data_qubit = qubit_offset + local_qubit;
                operations.push(if x_type {
                    GateOperation::Cnot(ancilla, data_qubit)
                } else {
                    GateOperation::Cnot(data_qubit, ancilla)
                });
                push_two_qubit_depolarizing(
                    &mut operations,
                    ancilla,
                    data_qubit,
                    operation_error_rate,
                    rng,
                );
            }
            if x_type {
                operations.push(GateOperation::H(ancilla));
            }
        } else {
            let data_mask = stabilizer.iter().fold(0u32, |mask, &local_qubit| {
                mask | (1u32 << (qubit_offset + local_qubit))
            });
            operations.push(if x_type {
                GateOperation::XStabilizer(ancilla, data_mask)
            } else {
                GateOperation::ZStabilizer(ancilla, data_mask)
            });
        }
        let probability_one = state.probability_after_transition(previous, &operations, ancilla)?;
        let measurement = sample_measurement(ancilla, probability_one, rng);
        syndrome.push(measurement.outcome);
        previous = Some(measurement);
    }
    let reset = if previous.is_some_and(|measurement| measurement.outcome == 1) {
        vec![GateOperation::X(ancilla)]
    } else {
        Vec::new()
    };
    state.finish_transition(previous, &reset)?;
    Ok(syndrome)
}

fn measure_stabilizers<R: Rng + ?Sized>(
    state: &MetalState,
    positions: &[&[usize]],
    x_type: bool,
    qubit_offset: usize,
    ancilla: usize,
    operation_error_rate: f64,
    rng: &mut R,
) -> Result<Vec<u8>, String> {
    let (operation_batches, random_values) = if operation_error_rate > 0.0 {
        let (batches, values) = noisy_stabilizer_operations(
            positions,
            x_type,
            qubit_offset,
            ancilla,
            operation_error_rate,
            rng,
        );
        (Some(batches), values)
    } else {
        (
            None,
            positions.iter().map(|_| rng.gen::<f64>() as f32).collect(),
        )
    };
    let command_buffer = state.context.queue.new_command_buffer();
    state.encode_stabilizer_measurements(
        command_buffer,
        positions,
        x_type,
        qubit_offset,
        ancilla,
        operation_batches.as_deref(),
        &random_values,
    );
    complete(command_buffer)?;
    Ok(state.recorded_outcomes(positions.len()))
}

fn syndrome_index(syndrome: &[u8]) -> usize {
    syndrome
        .iter()
        .enumerate()
        .fold(0usize, |index, (bit_index, &bit)| {
            index | ((bit as usize) << bit_index)
        })
}

fn error_correct_patch_legacy<R: Rng + ?Sized>(
    state: &MetalState,
    qubit_offset: usize,
    ancilla: usize,
    x_recovery_table: &[Vec<usize>],
    z_recovery_table: &[Vec<usize>],
    operation_error_rate: f64,
    rng: &mut R,
) -> Result<(), String> {
    let as_syndrome = measure_stabilizers_legacy(
        state,
        &AS_POSITIONS,
        false,
        qubit_offset,
        ancilla,
        operation_error_rate,
        rng,
    )?;
    if as_syndrome.iter().any(|&bit| bit != 0) {
        let operations: Vec<GateOperation> = x_recovery_table[syndrome_index(&as_syndrome)]
            .iter()
            .map(|&local_qubit| GateOperation::X(qubit_offset + local_qubit))
            .collect();
        state.run_operations(&operations)?;
    }

    let bp_syndrome = measure_stabilizers_legacy(
        state,
        &BP_POSITIONS,
        true,
        qubit_offset,
        ancilla,
        operation_error_rate,
        rng,
    )?;
    if bp_syndrome.iter().any(|&bit| bit != 0) {
        let operations: Vec<GateOperation> = z_recovery_table[syndrome_index(&bp_syndrome)]
            .iter()
            .map(|&local_qubit| GateOperation::Z(qubit_offset + local_qubit))
            .collect();
        state.run_operations(&operations)?;
    }
    Ok(())
}

fn error_correct_patch<R: Rng + ?Sized>(
    state: &MetalState,
    qubit_offset: usize,
    ancilla: usize,
    x_recovery_table: &[Vec<usize>],
    z_recovery_table: &[Vec<usize>],
    operation_error_rate: f64,
    rng: &mut R,
) -> Result<(), String> {
    let as_syndrome = measure_stabilizers(
        state,
        &AS_POSITIONS,
        false,
        qubit_offset,
        ancilla,
        operation_error_rate,
        rng,
    )?;
    if as_syndrome.iter().any(|&bit| bit != 0) {
        let operations: Vec<GateOperation> = x_recovery_table[syndrome_index(&as_syndrome)]
            .iter()
            .map(|&local_qubit| GateOperation::X(qubit_offset + local_qubit))
            .collect();
        state.run_operations(&operations)?;
    }

    let bp_syndrome = measure_stabilizers(
        state,
        &BP_POSITIONS,
        true,
        qubit_offset,
        ancilla,
        operation_error_rate,
        rng,
    )?;
    if bp_syndrome.iter().any(|&bit| bit != 0) {
        let operations: Vec<GateOperation> = z_recovery_table[syndrome_index(&bp_syndrome)]
            .iter()
            .map(|&local_qubit| GateOperation::Z(qubit_offset + local_qubit))
            .collect();
        state.run_operations(&operations)?;
    }
    Ok(())
}

fn measure_data_qubits<R: Rng + ?Sized>(
    state: &MetalState,
    qubit_offset: usize,
    x_basis: bool,
    rng: &mut R,
) -> Result<[u8; DATA_QUBITS], String> {
    let random_values: Vec<f32> = (0..DATA_QUBITS).map(|_| rng.gen::<f64>() as f32).collect();
    let command_buffer = state.context.queue.new_command_buffer();
    state.encode_data_measurements(command_buffer, qubit_offset, x_basis, &random_values);
    complete(command_buffer)?;
    let outcomes = state.recorded_outcomes(DATA_QUBITS);
    Ok(std::array::from_fn(|index| outcomes[index]))
}

fn measure_logical_z_destructive_decoded<R: Rng + ?Sized>(
    state: &MetalState,
    qubit_offset: usize,
    readout_error_rate: f64,
    x_recovery_table: &[Vec<usize>],
    rng: &mut R,
) -> Result<u8, String> {
    let mut outcomes = measure_data_qubits(state, qubit_offset, false, rng)?;
    for outcome in &mut outcomes {
        *outcome = noisy_readout_bit(*outcome, readout_error_rate, rng);
    }
    Ok(decoded_destructive_z_bit(&outcomes, x_recovery_table))
}

fn measure_logical_x_destructive_decoded<R: Rng + ?Sized>(
    state: &MetalState,
    qubit_offset: usize,
    readout_error_rate: f64,
    z_recovery_table: &[Vec<usize>],
    rng: &mut R,
) -> Result<u8, String> {
    let mut outcomes = measure_data_qubits(state, qubit_offset, true, rng)?;
    for outcome in &mut outcomes {
        *outcome = noisy_readout_bit(*outcome, readout_error_rate, rng);
    }
    Ok(decoded_destructive_x_bit(&outcomes, z_recovery_table))
}

fn rotate_to_measurement_basis_operations(
    operations: &mut Vec<GateOperation>,
    qubit: usize,
    pauli: u8,
) {
    match pauli {
        1 => operations.push(GateOperation::H(qubit)),
        2 => {
            operations.push(GateOperation::Sdag(qubit));
            operations.push(GateOperation::H(qubit));
        }
        3 => {}
        _ => unreachable!("pauli code must be 1 (X), 2 (Y), or 3 (Z)"),
    }
}

fn measure_logical_pauli_parity<R: Rng + ?Sized>(
    state: &MetalState,
    basis: PauliBasis,
    readout_error_rate: f64,
    rng: &mut R,
) -> Result<u8, String> {
    let support = logical_pauli_support(basis);
    let mut measurement_random_values = Vec::with_capacity(support.len());
    let mut readout_random_values = Vec::with_capacity(support.len());
    for _ in support {
        measurement_random_values.push(rng.gen::<f64>() as f32);
        if readout_error_rate > 0.0 {
            readout_random_values.push(rng.gen::<f64>());
        }
    }
    let command_buffer = state.context.queue.new_command_buffer();
    state.encode_pauli_measurements(command_buffer, support, &measurement_random_values);
    complete(command_buffer)?;
    Ok(state
        .recorded_outcomes(support.len())
        .into_iter()
        .enumerate()
        .fold(0u8, |parity, (index, bit)| {
            let noisy_bit = if readout_error_rate > 0.0 {
                noisy_readout_bit_from_random(bit, readout_error_rate, readout_random_values[index])
            } else {
                bit
            };
            parity ^ noisy_bit
        }))
}

fn two_patch_xx_parity_operations<R: Rng + ?Sized>(
    operation_error_rate: f64,
    rng: &mut R,
) -> Vec<GateOperation> {
    let ancilla = ANCILLA_LOCAL;
    let mut operations = Vec::with_capacity(14);
    operations.push(GateOperation::H(ancilla));
    for patch_offset in [0usize, PATCH_QUBITS] {
        for local_qubit in [0usize, 3, 6] {
            let data_qubit = patch_offset + local_qubit;
            operations.push(GateOperation::Cnot(ancilla, data_qubit));
            push_two_qubit_depolarizing(
                &mut operations,
                ancilla,
                data_qubit,
                operation_error_rate,
                rng,
            );
        }
    }
    operations.push(GateOperation::H(ancilla));
    operations
}

fn two_patch_zz_parity_operations<R: Rng + ?Sized>(
    operation_error_rate: f64,
    rng: &mut R,
) -> Vec<GateOperation> {
    let ancilla = ANCILLA_LOCAL;
    let mut operations = Vec::with_capacity(12);
    for patch_offset in [0usize, PATCH_QUBITS] {
        for local_qubit in [0usize, 1, 2] {
            let data_qubit = patch_offset + local_qubit;
            operations.push(GateOperation::Cnot(data_qubit, ancilla));
            push_two_qubit_depolarizing(
                &mut operations,
                data_qubit,
                ancilla,
                operation_error_rate,
                rng,
            );
        }
    }
    operations
}

fn consistent_repeated_bit(bits: &[u8]) -> Option<u8> {
    let (&first, rest) = bits.split_first()?;
    rest.iter().all(|&bit| bit == first).then_some(first)
}

fn run_trial_pauli(
    context: Arc<MetalContext>,
    config: &PauliTrialConfig<'_>,
    seed: u64,
    basis: PauliBasis,
) -> Result<PauliCounts, String> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut patch = config.prepared_patch.to_vec();
    rotate_resource_patch(
        &mut patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return Ok(PauliCounts::default());
    }

    let state = MetalState::from_complex(context, &patch)?;
    let minus_bit = match basis {
        PauliBasis::X => measure_logical_x_destructive_decoded(
            &state,
            0,
            config.readout_error_rate,
            config.z_recovery_table,
            &mut rng,
        )?,
        PauliBasis::Z => measure_logical_z_destructive_decoded(
            &state,
            0,
            config.readout_error_rate,
            config.x_recovery_table,
            &mut rng,
        )?,
        PauliBasis::Y => {
            measure_logical_pauli_parity(&state, basis, config.readout_error_rate, &mut rng)?
        }
    };
    Ok(PauliCounts {
        projection_accepted: 1,
        minus_count: minus_bit as u64,
    })
}

pub(crate) fn run_chunk_pauli(
    config: &PauliTrialConfig<'_>,
    shots: usize,
    seed: u64,
    threads: usize,
    basis: PauliBasis,
) -> Result<PauliCounts, String> {
    let context = shared_context()?;
    let pool = thread_pool(threads)?;
    let results: Result<Vec<PauliCounts>, String> = pool.install(|| {
        (0..shots)
            .into_par_iter()
            .map(|shot| {
                run_trial_pauli(
                    Arc::clone(&context),
                    config,
                    splitmix64(seed ^ shot as u64),
                    basis,
                )
            })
            .collect()
    });
    Ok(results?
        .into_iter()
        .fold(PauliCounts::default(), PauliCounts::add))
}

fn run_trial(
    context: Arc<MetalContext>,
    config: &TrialConfig<'_>,
    seed: u64,
) -> Result<Counts, String> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut control_patch = config.prepared_patch.to_vec();
    let mut target_patch = config.prepared_patch.to_vec();

    rotate_resource_patch(
        &mut control_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    rotate_resource_patch(
        &mut target_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut control_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) || !project_patch(
        &mut target_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return Ok(Counts::default());
    }

    let mut counts = Counts {
        projection_accepted: 1,
        ..Counts::default()
    };
    let state = MetalState::tensor_patches(context, &control_patch, &target_patch)?;
    apply_transversal_cnot(&state, config.operation_error_rate, &mut rng)?;

    let target_z = measure_logical_z_destructive_decoded(
        &state,
        PATCH_QUBITS,
        config.readout_error_rate,
        config.x_recovery_table,
        &mut rng,
    )?;
    if target_z != 1 {
        return Ok(counts);
    }
    counts.target_postselected = 1;
    if measure_logical_x_destructive_decoded(
        &state,
        0,
        config.readout_error_rate,
        config.z_recovery_table,
        &mut rng,
    )? == 1
    {
        counts.x_minus = 1;
    }
    Ok(counts)
}

fn run_trial_legacy(
    context: Arc<MetalContext>,
    config: &TrialConfig<'_>,
    seed: u64,
) -> Result<Counts, String> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut control_patch = config.prepared_patch.to_vec();
    let mut target_patch = config.prepared_patch.to_vec();

    rotate_resource_patch(
        &mut control_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    rotate_resource_patch(
        &mut target_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut control_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) || !project_patch(
        &mut target_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return Ok(Counts::default());
    }

    let mut counts = Counts {
        projection_accepted: 1,
        ..Counts::default()
    };
    let state = MetalState::tensor_patches(context, &control_patch, &target_patch)?;
    apply_transversal_cnot(&state, config.operation_error_rate, &mut rng)?;

    let target_z = measure_logical_z_destructive_decoded(
        &state,
        PATCH_QUBITS,
        config.readout_error_rate,
        config.x_recovery_table,
        &mut rng,
    )?;
    if target_z != 1 {
        return Ok(counts);
    }
    counts.target_postselected = 1;
    if measure_logical_x_destructive_decoded(
        &state,
        0,
        config.readout_error_rate,
        config.z_recovery_table,
        &mut rng,
    )? == 1
    {
        counts.x_minus = 1;
    }
    Ok(counts)
}

struct PreparedTrial {
    control_patch: Vec<Complex64>,
    target_patch: Vec<Complex64>,
    rng: ChaCha8Rng,
    measurement_seed: u64,
    measurement_counter: u32,
}

fn prepare_trial(config: &TrialConfig<'_>, seed: u64) -> Option<PreparedTrial> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut control_patch = config.prepared_patch.to_vec();
    let mut target_patch = config.prepared_patch.to_vec();
    rotate_resource_patch(
        &mut control_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    rotate_resource_patch(
        &mut target_patch,
        config.alpha,
        config.resource_error_rate,
        &mut rng,
    );
    if !project_patch(
        &mut control_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) || !project_patch(
        &mut target_patch,
        config.projection_error_rate,
        &mut rng,
        config.projection_schedule,
        config.projection_rounds,
    ) {
        return None;
    }
    Some(PreparedTrial {
        control_patch,
        target_patch,
        rng,
        measurement_seed: splitmix64(seed ^ 0xd1b5_4a32_d192_ed03),
        measurement_counter: 0,
    })
}

fn repeated_bell_round_measurement_count(qec_cycles_per_parity: usize) -> usize {
    qec_cycles_per_parity * 2 * (AS_POSITIONS.len() + BP_POSITIONS.len()) + 1
}

#[allow(clippy::too_many_arguments)]
fn encode_stabilizer_group_for_repeated_bell(
    state: &MetalState,
    command_buffer: &metal::CommandBufferRef,
    trial: &mut PreparedTrial,
    positions: &[&[usize]],
    x_type: bool,
    qubit_offset: usize,
    ancilla: usize,
    operation_error_rate: f64,
    record_offset: usize,
) {
    let operation_batches = if operation_error_rate > 0.0 {
        Some(noisy_stabilizer_operation_batches(
            positions,
            x_type,
            qubit_offset,
            ancilla,
            operation_error_rate,
            &mut trial.rng,
        ))
    } else {
        None
    };
    state.encode_stabilizer_measurements_with_rng_at(
        command_buffer,
        positions,
        x_type,
        qubit_offset,
        ancilla,
        operation_batches.as_deref(),
        trial.measurement_seed,
        &mut trial.measurement_counter,
        operation_error_rate,
        record_offset,
    );
}

fn encode_repeated_bell_round(
    state: &MetalState,
    command_buffer: &metal::CommandBufferRef,
    trial: &mut PreparedTrial,
    operation_error_rate: f64,
    qec_cycles_per_parity: usize,
    x_basis: bool,
) {
    let record_count = repeated_bell_round_measurement_count(qec_cycles_per_parity);
    let mut record_offset = 0usize;

    for _ in 0..qec_cycles_per_parity {
        for patch_index in 0..2 {
            let qubit_offset = patch_index * PATCH_QUBITS;
            let ancilla = qubit_offset + ANCILLA_LOCAL;
            encode_stabilizer_group_for_repeated_bell(
                state,
                command_buffer,
                trial,
                &AS_POSITIONS,
                false,
                qubit_offset,
                ancilla,
                operation_error_rate,
                record_offset,
            );
            record_offset += AS_POSITIONS.len();
            encode_stabilizer_group_for_repeated_bell(
                state,
                command_buffer,
                trial,
                &BP_POSITIONS,
                true,
                qubit_offset,
                ancilla,
                operation_error_rate,
                record_offset,
            );
            record_offset += BP_POSITIONS.len();
        }
    }

    let operations = if x_basis {
        two_patch_xx_parity_operations(operation_error_rate, &mut trial.rng)
    } else {
        two_patch_zz_parity_operations(operation_error_rate, &mut trial.rng)
    };
    state.encode_operations(command_buffer, &operations);
    state.encode_recorded_measurement_with_rng(
        command_buffer,
        ANCILLA_LOCAL,
        record_offset,
        trial.measurement_seed,
        trial.measurement_counter,
        trial.measurement_counter.wrapping_add(1),
        operation_error_rate,
    );
    trial.measurement_counter = trial.measurement_counter.wrapping_add(2);
    state.encode_recorded_reset(command_buffer, ANCILLA_LOCAL, record_offset);
    debug_assert_eq!(record_offset + 1, record_count);
}

#[allow(clippy::too_many_arguments)]
fn decode_repeated_bell_round(
    state: &MetalState,
    frame: &mut PauliFrame,
    qec_cycles_per_parity: usize,
    x_basis: bool,
    x_recovery_table: &[Vec<usize>],
    z_recovery_table: &[Vec<usize>],
) -> u8 {
    let mut record_offset = 0usize;
    if qec_cycles_per_parity > 0 {
        let mut as_histories = [
            Vec::with_capacity(qec_cycles_per_parity),
            Vec::with_capacity(qec_cycles_per_parity),
        ];
        let mut bp_histories = [
            Vec::with_capacity(qec_cycles_per_parity),
            Vec::with_capacity(qec_cycles_per_parity),
        ];
        let frame_as = [
            frame.syndrome(0, true, &AS_POSITIONS),
            frame.syndrome(1, true, &AS_POSITIONS),
        ];
        let frame_bp = [
            frame.syndrome(0, false, &BP_POSITIONS),
            frame.syndrome(1, false, &BP_POSITIONS),
        ];

        for _ in 0..qec_cycles_per_parity {
            for patch_index in 0..2 {
                let mut as_syndrome =
                    state.recorded_reported_outcomes_from(record_offset, AS_POSITIONS.len());
                for (bit, &tracked) in as_syndrome.iter_mut().zip(&frame_as[patch_index]) {
                    *bit ^= tracked;
                }
                as_histories[patch_index].push(as_syndrome);
                record_offset += AS_POSITIONS.len();

                let mut bp_syndrome =
                    state.recorded_reported_outcomes_from(record_offset, BP_POSITIONS.len());
                for (bit, &tracked) in bp_syndrome.iter_mut().zip(&frame_bp[patch_index]) {
                    *bit ^= tracked;
                }
                bp_histories[patch_index].push(bp_syndrome);
                record_offset += BP_POSITIONS.len();
            }
        }

        for patch_index in 0..2 {
            let x_index = detection_event_index(&as_histories[patch_index]);
            let z_index = detection_event_index(&bp_histories[patch_index]);
            frame.compose_recovery(patch_index, true, &x_recovery_table[x_index]);
            frame.compose_recovery(patch_index, false, &z_recovery_table[z_index]);
        }
    }

    let measured = state.recorded_reported_outcomes_from(record_offset, 1)[0];
    measured ^ frame.two_patch_parity_flip(x_basis)
}

#[allow(clippy::too_many_arguments)]
fn run_repeated_bell_round_batch(
    context: &MetalContext,
    config: &TrialConfig<'_>,
    states: &[MetalState],
    trials: &mut [PreparedTrial],
    frames: &mut [PauliFrame],
    active_indices: &[usize],
    qec_cycles_per_parity: usize,
    x_basis: bool,
) -> Result<Vec<u8>, String> {
    let mut command_buffers: Vec<CommandBuffer> = Vec::with_capacity(active_indices.len());
    for &trial_index in active_indices {
        let command_buffer = context.queue.new_command_buffer().to_owned();
        encode_repeated_bell_round(
            &states[trial_index],
            &command_buffer,
            &mut trials[trial_index],
            config.operation_error_rate,
            qec_cycles_per_parity,
            x_basis,
        );
        command_buffer.commit();
        command_buffers.push(command_buffer);
    }
    wait_for_batch_completion(&command_buffers)?;

    Ok(active_indices
        .iter()
        .map(|&trial_index| {
            decode_repeated_bell_round(
                &states[trial_index],
                &mut frames[trial_index],
                qec_cycles_per_parity,
                x_basis,
                config.x_recovery_table,
                config.z_recovery_table,
            )
        })
        .collect())
}

fn run_prepared_repeated_bell_batch(
    context: Arc<MetalContext>,
    config: &TrialConfig<'_>,
    trials: &mut [PreparedTrial],
    parity_rounds: usize,
    qec_cycles_per_parity: usize,
) -> Result<RepeatedBellCounts, String> {
    let measurement_capacity = repeated_bell_round_measurement_count(qec_cycles_per_parity);
    let mut states = Vec::with_capacity(trials.len());
    let mut tensor_inputs = Vec::with_capacity(trials.len());
    let mut tensor_commands: Vec<CommandBuffer> = Vec::with_capacity(trials.len());
    for trial in trials.iter() {
        let tensor_command = context.queue.new_command_buffer().to_owned();
        let (state, control_buffer, target_buffer) =
            MetalState::encode_tensor_patches_with_measurement_capacity(
                Arc::clone(&context),
                &trial.control_patch,
                &trial.target_patch,
                &tensor_command,
                measurement_capacity,
            )?;
        tensor_command.commit();
        states.push(state);
        tensor_inputs.push((control_buffer, target_buffer));
        tensor_commands.push(tensor_command);
    }
    wait_for_batch_completion(&tensor_commands)?;
    drop(tensor_inputs);

    let all_indices: Vec<usize> = (0..trials.len()).collect();
    let mut frames = vec![PauliFrame::default(); trials.len()];
    let mut xx_histories = vec![Vec::with_capacity(parity_rounds); trials.len()];
    for _ in 0..parity_rounds {
        let outcomes = run_repeated_bell_round_batch(
            &context,
            config,
            &states,
            trials,
            &mut frames,
            &all_indices,
            qec_cycles_per_parity,
            true,
        )?;
        for (history, outcome) in xx_histories.iter_mut().zip(outcomes) {
            history.push(outcome);
        }
    }

    let xx_bits: Vec<Option<u8>> = xx_histories
        .iter()
        .map(|history| consistent_repeated_bit(history))
        .collect();
    let active_indices: Vec<usize> = xx_bits
        .iter()
        .enumerate()
        .filter_map(|(index, bit)| bit.map(|_| index))
        .collect();
    let mut zz_histories = vec![Vec::with_capacity(parity_rounds); trials.len()];
    for _ in 0..parity_rounds {
        if active_indices.is_empty() {
            break;
        }
        let outcomes = run_repeated_bell_round_batch(
            &context,
            config,
            &states,
            trials,
            &mut frames,
            &active_indices,
            qec_cycles_per_parity,
            false,
        )?;
        for (&trial_index, outcome) in active_indices.iter().zip(outcomes) {
            zz_histories[trial_index].push(outcome);
        }
    }

    let mut counts = RepeatedBellCounts {
        projection_accepted: trials.len() as u64,
        ..RepeatedBellCounts::default()
    };
    for trial_index in active_indices {
        let Some(zz_bit) = consistent_repeated_bit(&zz_histories[trial_index]) else {
            continue;
        };
        counts.bell_measurement_accepted += 1;
        if xx_bits[trial_index] == Some(1) && zz_bit == 1 {
            counts.singlet_count += 1;
        }
    }
    Ok(counts)
}

fn decoded_destructive_z_bit(outcomes: &[u8], x_recovery_table: &[Vec<usize>]) -> u8 {
    let syndrome: Vec<u8> = AS_POSITIONS
        .iter()
        .map(|support| {
            support
                .iter()
                .fold(0u8, |parity, &local_qubit| parity ^ outcomes[local_qubit])
        })
        .collect();
    let raw_parity = [0usize, 1, 2]
        .into_iter()
        .fold(0u8, |parity, local_qubit| parity ^ outcomes[local_qubit]);
    let recovery_parity = x_recovery_table[syndrome_index(&syndrome)]
        .iter()
        .fold(0u8, |parity, &local_qubit| {
            parity ^ u8::from([0usize, 1, 2].contains(&local_qubit))
        });
    raw_parity ^ recovery_parity
}

fn decoded_destructive_x_bit(outcomes: &[u8], z_recovery_table: &[Vec<usize>]) -> u8 {
    let syndrome: Vec<u8> = BP_POSITIONS
        .iter()
        .map(|support| {
            support
                .iter()
                .fold(0u8, |parity, &local_qubit| parity ^ outcomes[local_qubit])
        })
        .collect();
    let raw_parity = [0usize, 3, 6]
        .into_iter()
        .fold(0u8, |parity, local_qubit| parity ^ outcomes[local_qubit]);
    let recovery_parity = z_recovery_table[syndrome_index(&syndrome)]
        .iter()
        .fold(0u8, |parity, &local_qubit| {
            parity ^ u8::from([0usize, 3, 6].contains(&local_qubit))
        });
    raw_parity ^ recovery_parity
}

fn run_prepared_destructive_bell_batch(
    context: Arc<MetalContext>,
    config: &TrialConfig<'_>,
    trials: &mut [PreparedTrial],
) -> Result<DestructiveBellCounts, String> {
    const MEASUREMENT_COUNT: usize = 1 + (2 * DATA_QUBITS);
    let mut states = Vec::with_capacity(trials.len());
    let mut tensor_inputs = Vec::with_capacity(trials.len());
    let mut zz_command_buffers: Vec<CommandBuffer> = Vec::with_capacity(trials.len());

    for trial in trials.iter_mut() {
        let command_buffer = context.queue.new_command_buffer().to_owned();
        let (state, control_buffer, target_buffer) =
            MetalState::encode_tensor_patches_with_measurement_capacity(
                Arc::clone(&context),
                &trial.control_patch,
                &trial.target_patch,
                &command_buffer,
                MEASUREMENT_COUNT,
            )?;
        let zz_operations =
            two_patch_zz_parity_operations(config.operation_error_rate, &mut trial.rng);
        state.encode_operations(&command_buffer, &zz_operations);
        state.encode_recorded_measurement_with_rng(
            &command_buffer,
            ANCILLA_LOCAL,
            0,
            trial.measurement_seed,
            trial.measurement_counter,
            trial.measurement_counter.wrapping_add(1),
            config.operation_error_rate,
        );
        trial.measurement_counter = trial.measurement_counter.wrapping_add(2);
        command_buffer.commit();
        states.push(state);
        tensor_inputs.push((control_buffer, target_buffer));
        zz_command_buffers.push(command_buffer);
    }
    wait_for_batch_completion(&zz_command_buffers)?;

    let active_indices: Vec<usize> = states
        .iter()
        .enumerate()
        .filter_map(|(index, state)| {
            (state.recorded_reported_outcomes_from(0, 1)[0] == 1).then_some(index)
        })
        .collect();

    if active_indices.is_empty() {
        return Ok(DestructiveBellCounts {
            projection_accepted: trials.len() as u64,
            singlet_count: 0,
        });
    }

    let x_command_buffer = context.queue.new_command_buffer().to_owned();
    let x_basis_operations: Vec<GateOperation> = [0usize, PATCH_QUBITS]
        .into_iter()
        .flat_map(|patch_offset| {
            (0..DATA_QUBITS).map(move |local_qubit| GateOperation::H(patch_offset + local_qubit))
        })
        .collect();
    for &trial_index in &active_indices {
        let state = &states[trial_index];
        let trial = &mut trials[trial_index];
        state.encode_operations(&x_command_buffer, &x_basis_operations);
        let mut record_index = 1usize;
        for patch_offset in [0usize, PATCH_QUBITS] {
            for local_qubit in 0..DATA_QUBITS {
                state.encode_recorded_measurement_with_rng(
                    &x_command_buffer,
                    patch_offset + local_qubit,
                    record_index,
                    trial.measurement_seed,
                    trial.measurement_counter,
                    trial.measurement_counter.wrapping_add(1),
                    config.operation_error_rate,
                );
                trial.measurement_counter = trial.measurement_counter.wrapping_add(2);
                record_index += 1;
            }
        }
        debug_assert_eq!(record_index, MEASUREMENT_COUNT);
    }
    x_command_buffer.commit();
    wait_for_batch_completion(std::slice::from_ref(&x_command_buffer))?;
    drop(tensor_inputs);

    let singlet_count = active_indices
        .iter()
        .filter(|&&trial_index| {
            let state = &states[trial_index];
            let control_outcomes = state.recorded_reported_outcomes_from(1, DATA_QUBITS);
            let target_outcomes =
                state.recorded_reported_outcomes_from(1 + DATA_QUBITS, DATA_QUBITS);
            let xx_bit = decoded_destructive_x_bit(&control_outcomes, config.z_recovery_table)
                ^ decoded_destructive_x_bit(&target_outcomes, config.z_recovery_table);
            xx_bit == 1
        })
        .count() as u64;

    Ok(DestructiveBellCounts {
        projection_accepted: trials.len() as u64,
        singlet_count,
    })
}

#[allow(clippy::too_many_arguments)]
fn batched_stabilizer_measurements(
    context: &MetalContext,
    states: &[MetalState],
    trials: &mut [PreparedTrial],
    positions: &[&[usize]],
    x_type: bool,
    qubit_offset: usize,
    ancilla: usize,
    operation_error_rate: f64,
) -> Result<Vec<Vec<u8>>, String> {
    let command_buffer = context.queue.new_command_buffer();
    for (state, trial) in states.iter().zip(trials.iter_mut()) {
        let (operation_batches, random_values) = if operation_error_rate > 0.0 {
            let (batches, values) = noisy_stabilizer_operations(
                positions,
                x_type,
                qubit_offset,
                ancilla,
                operation_error_rate,
                &mut trial.rng,
            );
            (Some(batches), values)
        } else {
            (
                None,
                positions
                    .iter()
                    .map(|_| trial.rng.gen::<f64>() as f32)
                    .collect(),
            )
        };
        state.encode_stabilizer_measurements(
            command_buffer,
            positions,
            x_type,
            qubit_offset,
            ancilla,
            operation_batches.as_deref(),
            &random_values,
        );
    }
    complete(command_buffer)?;
    Ok(states
        .iter()
        .map(|state| state.recorded_outcomes(positions.len()))
        .collect())
}

fn batched_recovery(
    context: &MetalContext,
    states: &[MetalState],
    syndromes: &[Vec<u8>],
    recovery_table: &[Vec<usize>],
    qubit_offset: usize,
    x_recovery: bool,
) -> Result<(), String> {
    let command_buffer = context.queue.new_command_buffer();
    let mut has_operations = false;
    for (state, syndrome) in states.iter().zip(syndromes) {
        if syndrome.iter().all(|&bit| bit == 0) {
            continue;
        }
        let operations: Vec<GateOperation> = recovery_table[syndrome_index(syndrome)]
            .iter()
            .map(|&local_qubit| {
                if x_recovery {
                    GateOperation::X(qubit_offset + local_qubit)
                } else {
                    GateOperation::Z(qubit_offset + local_qubit)
                }
            })
            .collect();
        has_operations |= !operations.is_empty();
        state.encode_operations(command_buffer, &operations);
    }
    if has_operations {
        complete(command_buffer)
    } else {
        Ok(())
    }
}

fn batched_error_correction(
    context: &MetalContext,
    states: &[MetalState],
    trials: &mut [PreparedTrial],
    config: &TrialConfig<'_>,
) -> Result<(), String> {
    for (qubit_offset, ancilla) in [
        (0, ANCILLA_LOCAL),
        (PATCH_QUBITS, PATCH_QUBITS + ANCILLA_LOCAL),
    ] {
        let as_syndromes = batched_stabilizer_measurements(
            context,
            states,
            trials,
            &AS_POSITIONS,
            false,
            qubit_offset,
            ancilla,
            config.operation_error_rate,
        )?;
        batched_recovery(
            context,
            states,
            &as_syndromes,
            config.x_recovery_table,
            qubit_offset,
            true,
        )?;
        let bp_syndromes = batched_stabilizer_measurements(
            context,
            states,
            trials,
            &BP_POSITIONS,
            true,
            qubit_offset,
            ancilla,
            config.operation_error_rate,
        )?;
        batched_recovery(
            context,
            states,
            &bp_syndromes,
            config.z_recovery_table,
            qubit_offset,
            false,
        )?;
    }
    Ok(())
}

fn run_prepared_batch(
    context: Arc<MetalContext>,
    config: &TrialConfig<'_>,
    trials: &mut [PreparedTrial],
) -> Result<Counts, String> {
    let tensor_command = context.queue.new_command_buffer();
    let mut states = Vec::with_capacity(trials.len());
    let mut tensor_inputs = Vec::with_capacity(trials.len());
    for trial in trials.iter() {
        let (state, control_buffer, target_buffer) = MetalState::encode_tensor_patches(
            Arc::clone(&context),
            &trial.control_patch,
            &trial.target_patch,
            tensor_command,
        )?;
        states.push(state);
        tensor_inputs.push((control_buffer, target_buffer));
    }
    complete(tensor_command)?;
    drop(tensor_inputs);

    let cnot_command = context.queue.new_command_buffer();
    for (state, trial) in states.iter().zip(trials.iter_mut()) {
        let operations = transversal_cnot_operations(config.operation_error_rate, &mut trial.rng);
        state.encode_operations(cnot_command, &operations);
    }
    complete(cnot_command)?;

    let target_command = context.queue.new_command_buffer();
    for (state, trial) in states.iter().zip(trials.iter_mut()) {
        let random_values: Vec<f32> = (0..DATA_QUBITS)
            .map(|_| trial.rng.gen::<f64>() as f32)
            .collect();
        state.encode_data_measurements(target_command, PATCH_QUBITS, false, &random_values);
    }
    complete(target_command)?;

    let target_selected: Vec<bool> = states
        .iter()
        .zip(trials.iter_mut())
        .map(|(state, trial)| {
            let mut outcomes = state.recorded_outcomes(DATA_QUBITS);
            for outcome in &mut outcomes {
                *outcome = noisy_readout_bit(*outcome, config.readout_error_rate, &mut trial.rng);
            }
            decoded_destructive_z_bit(&outcomes, config.x_recovery_table) == 1
        })
        .collect();
    let target_count = target_selected.iter().filter(|&&selected| selected).count() as u64;

    let control_command = context.queue.new_command_buffer();
    for ((state, trial), &selected) in states.iter().zip(trials.iter_mut()).zip(&target_selected) {
        if !selected {
            continue;
        }
        let random_values: Vec<f32> = (0..DATA_QUBITS)
            .map(|_| trial.rng.gen::<f64>() as f32)
            .collect();
        state.encode_data_measurements(control_command, 0, true, &random_values);
    }
    if target_count > 0 {
        complete(control_command)?;
    }

    let mut x_minus = 0u64;
    for ((state, trial), &selected) in states.iter().zip(trials.iter_mut()).zip(&target_selected) {
        if !selected {
            continue;
        }
        let control_x_minus = {
            let mut outcomes = state.recorded_outcomes(DATA_QUBITS);
            for outcome in &mut outcomes {
                *outcome = noisy_readout_bit(*outcome, config.readout_error_rate, &mut trial.rng);
            }
            decoded_destructive_x_bit(&outcomes, config.z_recovery_table) == 1
        };
        if control_x_minus {
            x_minus += 1;
        }
    }

    Ok(Counts {
        projection_accepted: trials.len() as u64,
        target_postselected: target_count,
        x_minus,
    })
}

pub(crate) fn is_available() -> bool {
    Device::system_default().is_some()
}

pub(crate) fn device_name() -> Option<String> {
    Device::system_default().map(|device| device.name().to_owned())
}

pub(crate) fn run_chunk(
    config: &TrialConfig<'_>,
    shots: usize,
    seed: u64,
    threads: usize,
) -> Result<Counts, String> {
    let context = shared_context()?;
    let pool = thread_pool(threads)?;
    let results: Result<Vec<Counts>, String> = pool.install(|| {
        (0..shots)
            .into_par_iter()
            .map(|shot| run_trial(Arc::clone(&context), config, splitmix64(seed ^ shot as u64)))
            .collect()
    });
    Ok(results?.into_iter().fold(Counts::default(), Counts::add))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_chunk_repeated_bell_batched(
    config: &TrialConfig<'_>,
    shots: usize,
    seed: u64,
    threads: usize,
    parity_rounds: usize,
    qec_cycles_per_parity: usize,
    batch_size: usize,
) -> Result<RepeatedBellCounts, String> {
    if batch_size == 0 {
        return Err("batch_size must be positive".to_owned());
    }
    let context = shared_context()?;
    let pool = thread_pool(threads)?;
    let prepared: Vec<Option<PreparedTrial>> = pool.install(|| {
        (0..shots)
            .into_par_iter()
            .map(|shot| prepare_trial(config, splitmix64(seed ^ shot as u64)))
            .collect()
    });
    let mut accepted: Vec<PreparedTrial> = prepared.into_iter().flatten().collect();
    let mut counts = RepeatedBellCounts::default();
    for batch in accepted.chunks_mut(batch_size) {
        counts = counts.add(run_prepared_repeated_bell_batch(
            Arc::clone(&context),
            config,
            batch,
            parity_rounds,
            qec_cycles_per_parity,
        )?);
    }
    Ok(counts)
}

pub(crate) fn run_chunk_destructive_bell_batched(
    config: &TrialConfig<'_>,
    shots: usize,
    seed: u64,
    threads: usize,
    batch_size: usize,
) -> Result<DestructiveBellCounts, String> {
    if batch_size == 0 {
        return Err("batch_size must be positive".to_owned());
    }
    let context = shared_context()?;
    let pool = thread_pool(threads)?;
    let prepared: Vec<Option<PreparedTrial>> = pool.install(|| {
        (0..shots)
            .into_par_iter()
            .map(|shot| prepare_trial(config, splitmix64(seed ^ shot as u64)))
            .collect()
    });
    let mut accepted: Vec<PreparedTrial> = prepared.into_iter().flatten().collect();
    let mut counts = DestructiveBellCounts::default();
    for batch in accepted.chunks_mut(batch_size) {
        counts = counts.add(run_prepared_destructive_bell_batch(
            Arc::clone(&context),
            config,
            batch,
        )?);
    }
    Ok(counts)
}

pub(crate) fn run_chunk_legacy(
    config: &TrialConfig<'_>,
    shots: usize,
    seed: u64,
    threads: usize,
) -> Result<Counts, String> {
    let context = shared_context()?;
    let pool = thread_pool(threads)?;
    let results: Result<Vec<Counts>, String> = pool.install(|| {
        (0..shots)
            .into_par_iter()
            .map(|shot| {
                run_trial_legacy(Arc::clone(&context), config, splitmix64(seed ^ shot as u64))
            })
            .collect()
    });
    Ok(results?.into_iter().fold(Counts::default(), Counts::add))
}

pub(crate) fn run_chunk_batched(
    config: &TrialConfig<'_>,
    shots: usize,
    seed: u64,
    threads: usize,
    batch_size: usize,
) -> Result<Counts, String> {
    if batch_size == 0 {
        return Err("batch_size must be positive".to_owned());
    }
    let context = shared_context()?;
    let pool = thread_pool(threads)?;
    let prepared: Vec<Option<PreparedTrial>> = pool.install(|| {
        (0..shots)
            .into_par_iter()
            .map(|shot| prepare_trial(config, splitmix64(seed ^ shot as u64)))
            .collect()
    });
    let mut accepted: Vec<PreparedTrial> = prepared.into_iter().flatten().collect();
    let mut counts = Counts::default();
    for batch in accepted.chunks_mut(batch_size) {
        counts = counts.add(run_prepared_batch(Arc::clone(&context), config, batch)?);
    }
    Ok(counts)
}

pub(crate) fn debug_apply_gates(state: &[Complex64]) -> Result<Vec<Complex64>, String> {
    let context = shared_context()?;
    let state = MetalState::from_complex(context, state)?;
    state.run_operations(&[
        GateOperation::H(0),
        GateOperation::Cnot(0, 4),
        GateOperation::X(2),
        GateOperation::Y(6),
        GateOperation::Z(8),
        GateOperation::Rz(1, 0.37),
    ])?;
    Ok(state.to_complex64())
}

pub(crate) fn debug_probability_one(state: &[Complex64], qubit: usize) -> Result<f64, String> {
    let context = shared_context()?;
    MetalState::from_complex(context, state)?.probability_one(qubit)
}

pub(crate) fn debug_tensor_patches(
    control: &[Complex64],
    target: &[Complex64],
) -> Result<Vec<Complex64>, String> {
    let context = shared_context()?;
    Ok(MetalState::tensor_patches(context, control, target)?.to_complex64())
}

pub(crate) fn debug_apply_stabilizer(
    state: &[Complex64],
    x_type: bool,
    stabilizer_index: usize,
) -> Result<Vec<Complex64>, String> {
    let positions = if x_type { &BP_POSITIONS } else { &AS_POSITIONS };
    let data_mask = positions[stabilizer_index]
        .iter()
        .fold(0u32, |mask, &qubit| mask | (1u32 << qubit));
    let operation = if x_type {
        GateOperation::XStabilizer(ANCILLA_LOCAL, data_mask)
    } else {
        GateOperation::ZStabilizer(ANCILLA_LOCAL, data_mask)
    };
    let state = MetalState::from_complex(shared_context()?, state)?;
    state.run_operations(&[operation])?;
    Ok(state.to_complex64())
}

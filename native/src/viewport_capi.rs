//! Blocking C bindings for host-memory Viewport images.

use std::ffi::{c_char, c_void};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::capi::{
    Failure, OIDNW_ERROR_BUSY, OIDNW_ERROR_GPU, OIDNW_ERROR_MODEL, OidnwDevice, guard, invalid,
};
use crate::{
    Error, PreparedViewport, ViewportDepth, ViewportFormat, ViewportLayout, ViewportModel,
    ViewportOptions, ViewportParams, ViewportPixels,
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PixelLayout {
    channels: u32,
    format: u32,
    row_stride: u32,
}

#[repr(C)]
pub struct Desc {
    pub(crate) next: *const c_void,
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
    pub(crate) max_memory_bytes: u32,
    inputs: [PixelLayout; 7],
    output: PixelLayout,
}

impl Default for Desc {
    fn default() -> Self {
        Self {
            next: std::ptr::null(),
            input_width: 0,
            input_height: 0,
            output_width: 0,
            output_height: 0,
            max_memory_bytes: 0,
            inputs: [PixelLayout::default(); 7],
            output: PixelLayout::default(),
        }
    }
}

#[repr(C)]
pub struct Params {
    next: *const c_void,
    exposure: f32,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    depth_mode: u32,
    near: f32,
    far: f32,
    flags: u32,
    frame_id: u64,
    previous_frame_id: u64,
}

const RESET: u32 = 1;
const HAS_FRAME_ID: u32 = 2;
const HAS_PREVIOUS_ID: u32 = 4;

impl Default for Params {
    fn default() -> Self {
        Self {
            next: std::ptr::null(),
            exposure: 0.0,
            jitter: [0.0; 2],
            motion_scale: [1.0; 2],
            depth_mode: 0,
            near: 0.0,
            far: 0.0,
            flags: 0,
            frame_id: 0,
            previous_frame_id: 0,
        }
    }
}

#[repr(C)]
pub struct Input {
    data: *const u8,
    bytes: usize,
}

#[repr(C)]
pub struct Output {
    data: *mut u8,
    bytes: usize,
}

struct Workspace {
    prepared: PreparedViewport,
    readback: wgpu::Buffer,
}

pub struct Viewport {
    gpu: Arc<crate::capi::Gpu>,
    workspace: Mutex<Workspace>,
}

fn status(error: Error) -> Failure {
    let code = match error {
        Error::Gpu(_) => OIDNW_ERROR_GPU,
        Error::Model(_) => OIDNW_ERROR_MODEL,
        _ => return invalid(error.to_string()),
    };
    Failure(code, error.to_string())
}

impl Desc {
    pub(crate) fn layout(&self, kind: crate::ViewportKind) -> crate::capi::Outcome<ViewportLayout> {
        let input = [self.input_width, self.input_height];
        let output_size = if self.output_width == 0 && self.output_height == 0 {
            input
        } else {
            [self.output_width, self.output_height]
        };
        let mut layout = ViewportLayout::new(kind, input, output_size);
        for (pixels, options) in layout.inputs.iter_mut().zip(self.inputs) {
            options.apply(pixels)?;
        }
        layout.output.channels = layout.inputs[0].channels;
        self.output.apply(&mut layout.output)?;
        Ok(layout)
    }
}

impl PixelLayout {
    fn apply(self, pixels: &mut ViewportPixels) -> crate::capi::Outcome<()> {
        if self.channels != 0 {
            pixels.channels = self.channels;
        }
        pixels.format = match self.format {
            0 => ViewportFormat::Float32,
            1 => ViewportFormat::Float16,
            _ => return Err(invalid("unknown Viewport pixel format")),
        };
        pixels.row_stride = self.row_stride;
        Ok(())
    }
}

impl Params {
    pub(crate) fn parse(&self) -> crate::capi::Outcome<ViewportParams> {
        if !self.next.is_null() || self.flags & !(RESET | HAS_FRAME_ID | HAS_PREVIOUS_ID) != 0 {
            return Err(invalid("invalid Viewport frame flags or extension"));
        }
        let depth = match self.depth_mode {
            0 => ViewportDepth::Linear,
            1 => ViewportDepth::ForwardZ {
                near: self.near,
                far: self.far,
            },
            2 => ViewportDepth::ReverseZ {
                near: self.near,
                far: self.far,
            },
            _ => return Err(invalid("unknown Viewport depth mode")),
        };
        Ok(ViewportParams {
            exposure: (self.exposure != 0.0).then_some(self.exposure),
            jitter: self.jitter,
            motion_scale: self.motion_scale,
            depth,
            reset: self.flags & RESET != 0,
            use_gpu_exposure: false,
            frame_id: (self.flags & HAS_FRAME_ID != 0).then_some(self.frame_id),
            previous_frame_id: (self.flags & HAS_PREVIOUS_ID != 0)
                .then_some(self.previous_frame_id),
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_viewport_desc_default(desc: *mut Desc) {
    if let Some(desc) = unsafe { desc.as_mut() } {
        *desc = Desc::default();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_viewport_params_default(params: *mut Params) {
    if let Some(params) = unsafe { params.as_mut() } {
        *params = Params::default();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_viewport_create(
    device: *const OidnwDevice,
    weights: *const u8,
    weights_size: usize,
    desc: *const Desc,
    output: *mut *mut Viewport,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            let output = output
                .as_mut()
                .ok_or_else(|| invalid("Viewport output handle is required"))?;
            *output = std::ptr::null_mut();
            let gpu = device
                .as_ref()
                .ok_or_else(|| invalid("device is NULL"))?
                .gpu
                .clone();
            let desc = desc
                .as_ref()
                .ok_or_else(|| invalid("Viewport descriptor is NULL"))?;
            if !desc.next.is_null()
                || weights.is_null()
                || weights_size == 0
                || weights_size > isize::MAX as usize
            {
                return Err(invalid("invalid Viewport descriptor or weights span"));
            }
            let weights = std::slice::from_raw_parts(weights, weights_size);
            let model = ViewportModel::from_tza(weights).map_err(status)?;
            let layout = desc.layout(model.kind())?;
            let prepared = model
                .prepare_with_adapter(
                    &gpu.device,
                    &gpu.adapter,
                    &layout,
                    ViewportOptions {
                        max_memory_bytes: desc.max_memory_bytes,
                        ..Default::default()
                    },
                    None,
                )
                .map_err(status)?;
            let readback = crate::denoiser::gpu_checked(&gpu.device, || {
                Ok(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Viewport C readback"),
                    size: prepared.output_byte_size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }))
            })
            .map_err(status)?;
            *output = Box::into_raw(Box::new(Viewport {
                gpu,
                workspace: Mutex::new(Workspace { prepared, readback }),
            }));
            Ok(())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_viewport_execute(
    viewport: *mut Viewport,
    inputs: *const Input,
    input_count: usize,
    output: *const Output,
    params: *const Params,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            let viewport = viewport
                .as_ref()
                .ok_or_else(|| invalid("Viewport is NULL"))?;
            let mut workspace = viewport
                .workspace
                .try_lock()
                .map_err(|_| Failure(OIDNW_ERROR_BUSY, "Viewport is busy".into()))?;
            let Workspace { prepared, readback } = &mut *workspace;
            let output = output
                .as_ref()
                .ok_or_else(|| invalid("Viewport output is NULL"))?;
            let bytes = prepared.output_byte_size();
            if output.data.is_null()
                || (output.bytes as u64) < bytes
                || inputs.is_null()
                || input_count != prepared.input_byte_sizes().len()
            {
                return Err(invalid("invalid Viewport image spans"));
            }
            let inputs = std::slice::from_raw_parts(inputs, input_count);
            for (input, &size) in inputs.iter().zip(prepared.input_byte_sizes()) {
                if input.data.is_null() || (input.bytes as u64) < size {
                    return Err(invalid("invalid Viewport input span"));
                }
            }
            let params = params
                .as_ref()
                .map(Params::parse)
                .transpose()?
                .unwrap_or_default();
            let gpu = &viewport.gpu;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let token = prepared.encode(&mut encoder, params).map_err(status)?;
            let read = crate::denoiser::gpu_checked(&gpu.device, || {
                for ((input, buffer), &size) in inputs
                    .iter()
                    .zip(prepared.input_buffers())
                    .zip(prepared.input_byte_sizes())
                {
                    gpu.queue.write_buffer(
                        buffer,
                        0,
                        std::slice::from_raw_parts(input.data, size as usize),
                    );
                }
                encoder.copy_buffer_to_buffer(prepared.output_buffer(), 0, readback, 0, bytes);
                let index = gpu.queue.submit([encoder.finish()]);
                let (send, receive) = std::sync::mpsc::channel();
                readback.map_async(wgpu::MapMode::Read, .., move |result| {
                    let _ = send.send(result);
                });
                let result = gpu
                    .device
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(index),
                        timeout: Some(Duration::from_secs(60)),
                    })
                    .map_err(|e| Error::Gpu(format!("Viewport GPU wait: {e}")))
                    .and_then(|_| {
                        receive
                            .recv_timeout(Duration::from_secs(5))
                            .map_err(|e| Error::Gpu(e.to_string()))
                    })
                    .and_then(|result| result.map_err(|e| Error::Gpu(e.to_string())));
                if result.is_ok() {
                    let range = readback
                        .get_mapped_range(..)
                        .map_err(|e| Error::Gpu(e.to_string()));
                    if let Ok(range) = range.as_ref() {
                        std::ptr::copy_nonoverlapping(range.as_ptr(), output.data, bytes as usize);
                    }
                    let copied = range.map(|_| ());
                    readback.unmap();
                    copied
                } else {
                    readback.unmap();
                    result
                }
            });
            if let Err(error) = read {
                prepared.abandon(&token).map_err(status)?;
                prepared.reset().map_err(status)?;
                return Err(status(error));
            }
            prepared.confirm(&token).map_err(status)?;
            Ok(())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_viewport_reset(
    viewport: *mut Viewport,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            viewport
                .as_ref()
                .ok_or_else(|| invalid("Viewport is NULL"))?
                .workspace
                .try_lock()
                .map_err(|_| Failure(OIDNW_ERROR_BUSY, "Viewport is busy".into()))?
                .prepared
                .reset()
                .map_err(status)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_viewport_destroy(viewport: *mut Viewport) {
    if !viewport.is_null() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(viewport) })
        }));
    }
}

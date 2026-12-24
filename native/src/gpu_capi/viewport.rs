//! Viewport bindings backed by the shared GPU C submission ledger.
use super::*;
use crate::viewport_capi::{Desc, Params};
use crate::{PreparedViewport, ViewportModel, ViewportOptions, ViewportViews};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuViewportImages {
    pub inputs: [Image; 7],
    pub output: Image,
    pub exposure: Image,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuViewportSubmitDesc {
    pub next: *const c_void,
    pub params: *const Params,
    pub waits: *const TimelinePoint,
    pub wait_count: usize,
    pub signals: *const TimelinePoint,
    pub signal_count: usize,
}

pub struct GpuViewportModel {
    model: ViewportModel,
}

pub struct GpuViewport {
    _lease: Lease,
    inner: Arc<GpuViewportInner>,
}

struct GpuViewportInner {
    state: Arc<DeviceState>,
    inputs: usize,
    data: Mutex<ViewportData>,
}

struct ViewportData {
    prepared: PreparedViewport,
    images: ViewBindings,
}

struct ViewBindings {
    inputs: Vec<(Arc<BufferInner>, u64)>,
    output: (Arc<BufferInner>, u64),
    exposure: Option<(Arc<BufferInner>, u64)>,
}

impl ViewBindings {
    unsafe fn read(
        state: &Arc<DeviceState>,
        images: &GpuViewportImages,
        count: usize,
    ) -> Outcome<Self> {
        let view = |image: Image| -> Outcome<_> {
            let buffer = unsafe { required(image.buffer, "Viewport image buffer")? };
            if !Arc::ptr_eq(state, &buffer.inner.state) {
                return Err(invalid("Viewport image belongs to another GPU device"));
            }
            Ok((buffer.inner.clone(), image.offset))
        };
        let inputs = images.inputs[..count]
            .iter()
            .copied()
            .map(view)
            .collect::<Outcome<Vec<_>>>()?;
        if images.inputs[count..]
            .iter()
            .any(|image| !image.buffer.is_null() || image.offset != 0)
            || (images.exposure.buffer.is_null() && images.exposure.offset != 0)
        {
            return Err(invalid("unused Viewport image descriptors must be zero"));
        }
        let output = view(images.output)?;
        let exposure = (!images.exposure.buffer.is_null())
            .then(|| view(images.exposure))
            .transpose()?;
        let bindings = Self {
            inputs,
            output,
            exposure,
        };
        bindings.roles(false)?;
        Ok(bindings)
    }

    fn roles(&self, publish: bool) -> Outcome<()> {
        let inputs = self.inputs.iter().chain(self.exposure.iter());
        for (buffer, _) in inputs {
            let role = buffer.role.load(Ordering::Relaxed);
            if role > 1 || Arc::ptr_eq(buffer, &self.output.0) {
                return Err(invalid(
                    "Viewport GPU input and output buffers require distinct roles",
                ));
            }
        }
        if self.output.0.role.load(Ordering::Relaxed) == 1 {
            return Err(invalid(
                "Viewport GPU input and output buffers require distinct roles",
            ));
        }
        if publish {
            for (buffer, _) in self.inputs.iter().chain(self.exposure.iter()) {
                buffer.role.store(1, Ordering::Relaxed);
            }
            self.output.0.role.store(2, Ordering::Relaxed);
        }
        Ok(())
    }

    fn image_views(
        &self,
    ) -> (
        Vec<ImageBuffer<'_>>,
        ImageBuffer<'_>,
        Option<ImageBuffer<'_>>,
    ) {
        fn view((buffer, offset): &(Arc<BufferInner>, u64)) -> ImageBuffer<'_> {
            ImageBuffer {
                buffer: &buffer.buffer,
                offset: *offset,
            }
        }
        (
            self.inputs.iter().map(view).collect(),
            view(&self.output),
            self.exposure.as_ref().map(view),
        )
    }

    fn keep_alive(&self) -> Vec<Arc<BufferInner>> {
        self.inputs
            .iter()
            .chain([&self.output])
            .chain(self.exposure.iter())
            .map(|(b, _)| b.clone())
            .collect()
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_gpu_viewport_model_create(
    weights: *const u8,
    weights_size: usize,
    result: *mut *mut GpuViewportModel,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            output(result)?;
            if weights.is_null() || weights_size == 0 || weights_size > isize::MAX as usize {
                return Err(invalid("invalid Viewport weights span"));
            }
            let model = ViewportModel::from_tza(std::slice::from_raw_parts(weights, weights_size))
                .map_err(denoise_error)?;
            result.write(Box::into_raw(Box::new(GpuViewportModel { model })));
            Ok(())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_gpu_viewport_prepare(
    device: *mut GpuDevice,
    model: *const GpuViewportModel,
    desc: *const Desc,
    images: *const GpuViewportImages,
    result: *mut *mut GpuViewport,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            output(result)?;
            let device = required(device, "device")?;
            let _device = exclusive(&device.gate, "device handle is busy")?;
            let model = &required(model, "Viewport model")?.model;
            let desc = required(desc, "Viewport description")?;
            if !desc.next.is_null() {
                return Err(invalid("invalid Viewport description extension"));
            }
            let layout = desc.layout(model.kind())?;
            let inputs = model.kind().input_count();
            let images = required(images, "Viewport images")?;
            with_runtime(&device.state, |runtime| {
                runtime.maintain()?;
                runtime.healthy()?;
                let images = ViewBindings::read(&device.state, images, inputs)?;
                let (input_views, output, exposure) = images.image_views();
                let views = ViewportViews {
                    inputs: &input_views,
                    output,
                    exposure,
                };
                let prepared = model
                    .prepare_with_adapter(
                        &runtime.context.device,
                        &runtime.context.adapter,
                        &layout,
                        ViewportOptions {
                            max_memory_bytes: desc.max_memory_bytes,
                            ..Default::default()
                        },
                        Some(views),
                    )
                    .map_err(denoise_error)?;
                images.roles(true)?;
                let inner = Arc::new(GpuViewportInner {
                    state: device.state.clone(),
                    inputs,
                    data: Mutex::new(ViewportData { prepared, images }),
                });
                result.write(Box::into_raw(Box::new(GpuViewport {
                    _lease: Lease::new(&device.state),
                    inner,
                })));
                Ok(())
            })
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_gpu_viewport_rebind(
    viewport: *mut GpuViewport,
    images: *const GpuViewportImages,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            let inner = &required(viewport, "Viewport")?.inner;
            let mut data = exclusive(&inner.data, "Viewport is busy")?;
            let images = required(images, "Viewport images")?;
            with_runtime(&inner.state, |runtime| {
                runtime.maintain()?;
                runtime.healthy()?;
                let views = ViewBindings::read(&inner.state, images, inner.inputs)?;
                let (inputs, output, exposure) = views.image_views();
                data.prepared
                    .rebind(ViewportViews {
                        inputs: &inputs,
                        output,
                        exposure,
                    })
                    .map_err(denoise_error)?;
                views.roles(true)?;
                data.images = views;
                Ok(())
            })
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_gpu_viewport_submit(
    viewport: *mut GpuViewport,
    desc: *const GpuViewportSubmitDesc,
    sequence: *mut u64,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            check_pointer(sequence, "sequence output")?;
            sequence.write(0);
            let inner = &required(viewport, "Viewport")?.inner;
            let desc = descriptor(desc)?;
            let params = if desc.params.is_null() {
                Default::default()
            } else {
                required(desc.params, "Viewport frame parameters")?.parse()?
            };
            let mut data = exclusive(&inner.data, "Viewport is busy")?;
            with_runtime(&inner.state, |runtime| {
                runtime.admit()?;
                let waits = points(&inner.state, desc.waits, desc.wait_count)?;
                let signals = points(&inner.state, desc.signals, desc.signal_count)?;
                validate_signals(&waits, &signals).map_err(|failure| {
                    if failure.0 == OIDNW_ERROR_DEVICE_LOST {
                        runtime.lost(failure.1)
                    } else {
                        failure
                    }
                })?;
                let mut encoder = runtime
                    .context
                    .device
                    .create_command_encoder(&Default::default());
                let token = data
                    .prepared
                    .encode(&mut encoder, params)
                    .map_err(denoise_error)?;
                let command = encoder.finish();
                let seq = runtime
                    .ledger
                    .accept(Pending {
                        _prepared: inner.clone(),
                        _buffers: data.images.keep_alive(),
                        _waits: waits.clone(),
                        signals: signals.clone(),
                    })
                    .unwrap();
                sequence.write(seq);
                for signal in &signals {
                    signal
                        .sync
                        .last_signal
                        .store(signal.value, Ordering::Relaxed);
                }
                if let Err(error) = runtime.submit_commands(seq, &waits, &signals, Ok(command)) {
                    data.prepared.abandon(&token).map_err(denoise_error)?;
                    return Err(error);
                }
                data.prepared.confirm(&token).map_err(denoise_error)?;
                runtime.healthy()
            })
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_gpu_viewport_reset(
    viewport: *mut GpuViewport,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    unsafe {
        guard(error, capacity, || {
            let inner = &required(viewport, "Viewport")?.inner;
            exclusive(&inner.data, "Viewport is busy")?
                .prepared
                .reset()
                .map_err(denoise_error)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_gpu_viewport_model_destroy(model: *mut GpuViewportModel) {
    if !model.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(model) })));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn oidnw_gpu_viewport_destroy(viewport: *mut GpuViewport) {
    if !viewport.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(viewport) })
        }));
    }
}

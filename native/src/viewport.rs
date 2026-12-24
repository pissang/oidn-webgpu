//! GPU-resident Spatial and Temporal Viewport execution on a host-owned wgpu device.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use wgpu::util::DeviceExt;

use crate::denoiser::gpu_checked;
use crate::{
    Error, ImageBuffer, Network, PipelineMap, PlanResult, Program, Reader, ResourceCaches, Result,
    WeightMap, core_call, create_bind_groups, oidnw_core_inspect_model, oidnw_core_record_viewport,
};

mod packet;
pub(crate) use packet::ViewportPacket;

const FRAME_BYTES: u64 = 48;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ViewportKind {
    Spatial,
    Temporal,
}

impl ViewportKind {
    fn from_word(value: u32) -> PlanResult<Self> {
        match value {
            1 => Ok(Self::Spatial),
            2 => Ok(Self::Temporal),
            _ => Err("unknown Viewport model kind".into()),
        }
    }

    pub fn input_count(self) -> usize {
        match self {
            Self::Spatial => 3,
            Self::Temporal => 7,
        }
    }

    fn channels(self) -> &'static [u32] {
        match self {
            Self::Spatial => &[3, 3, 3],
            Self::Temporal => &[3, 3, 3, 3, 1, 1, 3],
        }
    }
}

/// Validated weights for one Viewport model. Prepared workspaces share GPU
/// weights and pipelines with other workspaces of this model on the same device.
#[derive(Clone)]
pub struct ViewportModel {
    kind: ViewportKind,
    weights: Arc<[u8]>,
    devices: Arc<Mutex<Vec<Weak<DeviceCache>>>>,
}

struct DeviceCache {
    device: wgpu::Device,
    buffers: Mutex<(PipelineMap, WeightMap)>,
}

impl ViewportModel {
    pub fn from_tza(weights: &[u8]) -> Result<Self> {
        let packet = core_call(|output, size| unsafe {
            oidnw_core_inspect_model(weights.as_ptr(), weights.len(), output, size);
        })
        .map_err(Error::Model)?;
        let mut reader = Reader {
            bytes: &packet,
            offset: 0,
        };
        let kind = (|| -> PlanResult<_> {
            match reader.u32()? {
                crate::ERROR_MAGIC => return Err(reader.string()?),
                0x4c44_4f4d => {}
                _ => return Err("invalid model metadata".into()),
            }
            if reader.u32()? != 2 {
                return Err("Viewport requires OIDN 3 TZA weights".into());
            }
            ViewportKind::from_word(reader.u32()?)
        })()
        .map_err(Error::Model)?;
        Ok(Self {
            kind,
            weights: Arc::from(weights),
            devices: Arc::new(Mutex::new(Vec::new())),
        })
    }

    pub fn kind(&self) -> ViewportKind {
        self.kind
    }

    fn device_cache(&self, device: &wgpu::Device) -> Result<Arc<DeviceCache>> {
        let mut devices = self
            .devices
            .lock()
            .map_err(|_| Error::Gpu("Viewport cache lock poisoned".into()))?;
        devices.retain(|cache| cache.strong_count() != 0);
        if let Some(cache) = devices
            .iter()
            .filter_map(Weak::upgrade)
            .find(|cache| cache.device == *device)
        {
            return Ok(cache);
        }
        let cache = Arc::new(DeviceCache {
            device: device.clone(),
            buffers: Mutex::default(),
        });
        devices.push(Arc::downgrade(&cache));
        Ok(cache)
    }

    /// Prepares one or more frames of the same shape. Use one prepared
    /// workspace per temporal sequence. Pass None to allocate host-uploadable
    /// storage buffers, or supply device-local image views.
    pub fn prepare(
        &self,
        device: &wgpu::Device,
        layout: &ViewportLayout,
        options: ViewportOptions,
        views: Option<ViewportViews<'_>>,
    ) -> Result<PreparedViewport> {
        let limits = device.limits();
        let mut config = vec![
            3,
            layout.input_size[0],
            layout.input_size[1],
            layout.output_size[0],
            layout.output_size[1],
            limits.max_buffer_size.min(u32::MAX.into()) as u32,
            limits.max_storage_buffer_binding_size.min(u32::MAX.into()) as u32,
            limits.max_storage_buffers_per_shader_stage,
            limits.max_compute_workgroups_per_dimension,
            limits.max_compute_invocations_per_workgroup,
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
            options.max_memory_bytes,
            options.tile_size[0],
            options.tile_size[1],
            u32::from(options.packed_dot),
        ];
        if layout.inputs.len() != self.kind.input_count() {
            return Err(Error::InvalidArgument(
                "incorrect number of Viewport image layouts".into(),
            ));
        }
        for image in layout
            .inputs
            .iter()
            .chain([&layout.output, &layout.exposure])
        {
            config.extend([image.channels, image.format as u32, image.row_stride]);
        }
        let config: Vec<u8> = config.into_iter().flat_map(u32::to_le_bytes).collect();
        let started = std::time::Instant::now();
        let bytes = core_call(|output, size| unsafe {
            oidnw_core_record_viewport(
                self.weights.as_ptr(),
                self.weights.len(),
                config.as_ptr(),
                config.len(),
                output,
                size,
            )
        })
        .map_err(Error::Model)?;
        let program = Program::parse(&bytes).map_err(Error::Model)?;
        let packet = program
            .viewport
            .clone()
            .filter(|packet| {
                packet.kind == self.kind
                    && packet.input_size == layout.input_size
                    && [program.width, program.height] == layout.output_size
            })
            .ok_or_else(|| {
                Error::Model("Viewport plan does not match the requested shape".into())
            })?;
        let metadata = program.metadata.as_ref().unwrap();
        let info = ViewportInfo {
            input_size: packet.input_size,
            output_size: layout.output_size,
            regions: metadata.parts,
            workspace_bytes: packet.total_bytes,
            largest_binding: packet.largest_binding,
        };
        let frame = metadata.frame.unwrap();
        let input_bytes: Vec<_> = program
            .inputs
            .iter()
            .map(|&id| program.buffers[id].size)
            .collect();
        let output_bytes = program.buffers[program.output].size;
        let host_views = views
            .as_ref()
            .map(|view| validate_views(device, view, &input_bytes, output_bytes))
            .transpose()?;
        let input_buffers = host_views.as_ref().map(|v| v.0.clone());
        let output_buffer = views.as_ref().map(|v| v.output.buffer);
        let cache = self.device_cache(device)?;
        let planning_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut network = {
            let mut locked = cache
                .buffers
                .lock()
                .map_err(|_| Error::Gpu("Viewport cache lock poisoned".into()))?;
            let (pipelines, weights) = &mut *locked;
            let result = gpu_checked(device, || {
                Network::from_program(
                    device,
                    program,
                    input_buffers.as_deref(),
                    output_buffer,
                    false,
                    ResourceCaches { pipelines, weights },
                    planning_ms,
                )
                .map_err(Error::Model)
            });
            if result.is_err() {
                // Error-scope failures can return invalid pipeline handles.
                pipelines.clear();
                weights.clear();
            }
            result?
        };
        if let Some((_, offsets)) = host_views {
            for (id, offset) in network
                .inputs
                .iter()
                .copied()
                .chain([network.output])
                .zip(offsets)
            {
                network.buffer_offsets[id] = offset;
            }
        }
        let groups = create_viewport_groups(device, &network, &packet.pairs)?;
        Ok(PreparedViewport {
            device: device.clone(),
            network,
            groups,
            pairs: packet.pairs,
            info,
            frame,
            input_bytes,
            output_bytes,
            external_exposure: views.is_some_and(|v| v.exposure.is_some()),
            state: History::default(),
            pending: None,
            serial: 0,
            identity: NEXT_WORKSPACE.fetch_add(1, Ordering::Relaxed),
            temporal: self.kind == ViewportKind::Temporal,
            _cache: cache,
        })
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default)]
pub enum ViewportFormat {
    #[default]
    Float32 = 0,
    Float16 = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct ViewportPixels {
    pub channels: u32,
    pub format: ViewportFormat,
    /// Row length in bytes. Zero selects the natural row length rounded up to 4 bytes.
    pub row_stride: u32,
}

impl ViewportPixels {
    pub const fn float32(channels: u32) -> Self {
        Self {
            channels,
            format: ViewportFormat::Float32,
            row_stride: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ViewportLayout {
    pub input_size: [u32; 2],
    pub output_size: [u32; 2],
    /// Spatial: color, albedo, normal. Temporal: color, diffuse albedo,
    /// specular albedo, normal, roughness, depth, motion.
    pub inputs: Vec<ViewportPixels>,
    pub output: ViewportPixels,
    pub exposure: ViewportPixels,
}

impl ViewportLayout {
    pub fn new(kind: ViewportKind, input_size: [u32; 2], output_size: [u32; 2]) -> Self {
        Self {
            input_size,
            output_size,
            inputs: kind
                .channels()
                .iter()
                .copied()
                .map(ViewportPixels::float32)
                .collect(),
            output: ViewportPixels::float32(3),
            exposure: ViewportPixels::float32(1),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ViewportOptions {
    /// Maximum total planned bytes including weights and history. Zero uses device limits.
    pub max_memory_bytes: u32,
    /// Maximum non-overlapping output region size. Both axes must be multiples of 32, or both zero.
    pub tile_size: [u32; 2],
    /// Selects packed signed integer dot products with an exact integer correction.
    pub packed_dot: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ViewportViews<'a> {
    pub inputs: &'a [ImageBuffer<'a>],
    pub output: ImageBuffer<'a>,
    pub exposure: Option<ImageBuffer<'a>>,
}

#[derive(Clone, Copy, Debug)]
pub struct ViewportInfo {
    pub input_size: [u32; 2],
    pub output_size: [u32; 2],
    pub regions: u32,
    pub workspace_bytes: u64,
    pub largest_binding: u64,
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn validate_views(
    device: &wgpu::Device,
    views: &ViewportViews<'_>,
    input_bytes: &[u64],
    output_bytes: u64,
) -> Result<(Vec<wgpu::Buffer>, Vec<u64>)> {
    if views.inputs.len() + 1 != input_bytes.len() {
        return Err(invalid("incorrect number of Viewport input buffers"));
    }
    let align = u64::from(device.limits().min_storage_buffer_offset_alignment);
    let validate = |view: ImageBuffer<'_>, bytes, name| {
        if view.offset % align != 0 || !view.buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
            return Err(invalid(
                "Viewport views require aligned offsets and STORAGE usage",
            ));
        }
        let available = view.buffer.size().saturating_sub(view.offset);
        if bytes > available {
            return Err(Error::BufferTooSmall {
                image: name,
                required: bytes,
                available,
            });
        }
        Ok(())
    };
    let mut inputs = Vec::with_capacity(input_bytes.len());
    let mut offsets = Vec::with_capacity(input_bytes.len() + 1);
    for (view, &size) in views.inputs.iter().zip(input_bytes) {
        validate(*view, size, "Viewport input")?;
        inputs.push(view.buffer.clone());
        offsets.push(view.offset);
    }
    let exposure = if let Some(view) = views.exposure {
        validate(view, *input_bytes.last().unwrap(), "Viewport exposure")?;
        offsets.push(view.offset);
        view.buffer.clone()
    } else {
        offsets.push(0);
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Viewport exposure placeholder"),
            size: *input_bytes.last().unwrap(),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    };
    inputs.push(exposure);
    validate(views.output, output_bytes, "Viewport output")?;
    offsets.push(views.output.offset);
    Ok((inputs, offsets))
}

fn create_viewport_groups(
    device: &wgpu::Device,
    network: &Network,
    pairs: &[[usize; 2]],
) -> Result<Vec<Vec<wgpu::BindGroup>>> {
    viewport_groups(
        device,
        network,
        pairs,
        &network.buffers,
        &network.buffer_offsets,
    )
}
fn viewport_groups(
    device: &wgpu::Device,
    network: &Network,
    pairs: &[[usize; 2]],
    buffers: &[wgpu::Buffer],
    offsets: &[u64],
) -> Result<Vec<Vec<wgpu::BindGroup>>> {
    gpu_checked(device, || {
        let groups = create_bind_groups(
            device,
            &network.pipelines,
            &network.bind_group_descriptions,
            buffers,
            offsets,
        );
        let mut result = vec![groups];
        if !pairs.is_empty() {
            let mut swapped = buffers.to_vec();
            for [a, b] in pairs {
                swapped.swap(*a, *b);
            }
            result.push(create_bind_groups(
                device,
                &network.pipelines,
                &network.bind_group_descriptions,
                &swapped,
                offsets,
            ));
        }
        Ok(result)
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub enum ViewportDepth {
    #[default]
    Linear,
    ForwardZ {
        near: f32,
        far: f32,
    },
    ReverseZ {
        near: f32,
        far: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct ViewportParams {
    pub exposure: Option<f32>,
    /// Reads the exposure value from the prepared GPU exposure buffer.
    pub use_gpu_exposure: bool,
    /// Render jitter in input pixels, each component in [-0.5, 0.5].
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub depth: ViewportDepth,
    pub reset: bool,
    pub frame_id: Option<u64>,
    pub previous_frame_id: Option<u64>,
}

impl Default for ViewportParams {
    fn default() -> Self {
        Self {
            exposure: None,
            use_gpu_exposure: false,
            jitter: [0.0; 2],
            motion_scale: [1.0; 2],
            depth: ViewportDepth::Linear,
            reset: false,
            frame_id: None,
            previous_frame_id: None,
        }
    }
}

#[derive(Default)]
struct History {
    parity: usize,
    jitter: [f32; 2],
    frame_id: Option<u64>,
    valid: bool,
    auto_exposure: bool,
}

impl History {
    fn snapshot(&self, params: ViewportParams) -> Result<([u8; FRAME_BYTES as usize], Self)> {
        let valid = self.valid && !params.reset;
        if valid && params.previous_frame_id.is_some() && params.previous_frame_id != self.frame_id
        {
            return Err(invalid(
                "Viewport motion must point to the last submitted frame",
            ));
        }
        if params
            .jitter
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 0.5)
            || params.motion_scale.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("invalid Viewport jitter or motion scale"));
        }
        if params.exposure.is_some_and(|v| !v.is_finite() || v <= 0.0)
            || (params.exposure.is_some() && params.use_gpu_exposure)
        {
            return Err(invalid(
                "specify one positive finite Viewport exposure source",
            ));
        }
        let (m22, m32, mode) = match params.depth {
            ViewportDepth::Linear => (0.0, 0.0, 0),
            ViewportDepth::ForwardZ { near, far } | ViewportDepth::ReverseZ { near, far } => {
                if !near.is_finite() || near <= 0.0 || !(far > near) {
                    return Err(invalid("Viewport hardware depth requires 0 < near < far"));
                }
                let (near, far) = (f64::from(near), f64::from(far));
                let a = if far.is_infinite() {
                    0.0
                } else {
                    near / (near - far)
                };
                let b = near / (1.0 - near / far);
                let (a, b, mode) = if matches!(params.depth, ViewportDepth::ForwardZ { .. }) {
                    (1.0 - a, -b, 2)
                } else {
                    (a, b, 1)
                };
                if !(a as f32).is_finite() || !(b as f32).is_finite() {
                    return Err(invalid(
                        "Viewport hardware depth coefficients exceed float32 range",
                    ));
                }
                (a as f32, b as f32, mode)
            }
        };
        let motion = if valid { params.motion_scale } else { [0.0; 2] };
        let words = [
            params.jitter[0],
            params.jitter[1],
            motion[0],
            motion[1],
            self.jitter[0],
            self.jitter[1],
            m22,
            m32,
            params.exposure.unwrap_or(0.0),
            u32::from(params.use_gpu_exposure) as f32,
            (mode + if valid { 4 } else { 0 }) as f32,
            u32::from(valid && self.auto_exposure) as f32,
        ];
        let mut bytes = [0; FRAME_BYTES as usize];
        for (value, dst) in words.into_iter().zip(bytes.chunks_exact_mut(4)) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        Ok((
            bytes,
            Self {
                parity: 1 - self.parity,
                jitter: params.jitter,
                frame_id: params.frame_id,
                valid: true,
                auto_exposure: params.exposure.is_none() && !params.use_gpu_exposure,
            },
        ))
    }
}

static NEXT_WORKSPACE: AtomicU64 = AtomicU64::new(1);

/// Identifies the frame encoded by one prepared workspace.
#[must_use = "confirm the token after submission, or abandon it after discarding the encoder"]
#[derive(Debug)]
pub struct ViewportToken {
    workspace: u64,
    serial: u64,
}

pub struct PreparedViewport {
    device: wgpu::Device,
    network: Network,
    groups: Vec<Vec<wgpu::BindGroup>>,
    pairs: Vec<[usize; 2]>,
    info: ViewportInfo,
    frame: usize,
    input_bytes: Vec<u64>,
    output_bytes: u64,
    external_exposure: bool,
    state: History,
    pending: Option<(u64, History)>,
    serial: u64,
    identity: u64,
    temporal: bool,
    _cache: Arc<DeviceCache>,
}

impl PreparedViewport {
    pub fn info(&self) -> &ViewportInfo {
        &self.info
    }
    pub fn input_buffers(&self) -> impl ExactSizeIterator<Item = &wgpu::Buffer> {
        self.network.inputs[..self.input_bytes.len() - 1]
            .iter()
            .map(|&id| &self.network.buffers[id])
    }
    pub fn input_byte_sizes(&self) -> &[u64] {
        &self.input_bytes[..self.input_bytes.len() - 1]
    }
    pub fn exposure_buffer(&self) -> &wgpu::Buffer {
        &self.network.buffers[*self.network.inputs.last().unwrap()]
    }
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        self.network.output_buffer()
    }
    pub fn output_byte_size(&self) -> u64 {
        self.output_bytes
    }

    /// Encodes a frame and snapshots its parameters. Submit on the workspace
    /// device's queue before confirming. Only one token can be outstanding.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        params: ViewportParams,
    ) -> Result<ViewportToken> {
        self.encode_frame(encoder, params, None)
    }

    /// Writes GPU timestamps at the first and last denoising passes. The
    /// host enables TIMESTAMP_QUERY and owns query resolution and readback.
    pub fn encode_with_timestamps(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        params: ViewportParams,
        queries: &wgpu::QuerySet,
        begin: Option<u32>,
        end: Option<u32>,
    ) -> Result<ViewportToken> {
        self.encode_frame(encoder, params, Some((queries, begin, end)))
    }

    fn encode_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        mut params: ViewportParams,
        timestamps: Option<(&wgpu::QuerySet, Option<u32>, Option<u32>)>,
    ) -> Result<ViewportToken> {
        if self.pending.is_some() {
            return Err(invalid("Viewport workspace has an unconfirmed frame"));
        }
        params.use_gpu_exposure |= self.external_exposure;
        let (bytes, next) = self.state.snapshot(params)?;
        let staging = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Viewport frame snapshot"),
                contents: &bytes,
                usage: wgpu::BufferUsages::COPY_SRC,
            });
        encoder.copy_buffer_to_buffer(
            &staging,
            0,
            &self.network.buffers[self.frame],
            0,
            FRAME_BYTES,
        );
        self.network
            .encode_profiled(encoder, timestamps, &self.groups[self.state.parity]);
        self.serial = self.serial.wrapping_add(1);
        self.pending = Some((self.serial, next));
        Ok(ViewportToken {
            workspace: self.identity,
            serial: self.serial,
        })
    }

    fn take_pending(&mut self, token: &ViewportToken) -> Result<History> {
        if token.workspace != self.identity
            || self
                .pending
                .as_ref()
                .is_none_or(|(serial, _)| *serial != token.serial)
        {
            return Err(invalid(
                "Viewport token is stale or belongs to another workspace",
            ));
        }
        Ok(self.pending.take().unwrap().1)
    }

    /// Advances history after submitting the encoder. On a GPU error the host
    /// must reset this workspace before sending another frame.
    pub fn confirm(&mut self, token: &ViewportToken) -> Result<()> {
        let next = self.take_pending(token)?;
        if self.temporal {
            self.state = next;
        }
        Ok(())
    }

    /// Releases a token after discarding its encoder. Never submit an abandoned frame.
    pub fn abandon(&mut self, token: &ViewportToken) -> Result<()> {
        self.take_pending(token)?;
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        if self.pending.is_some() {
            return Err(invalid(
                "resolve the pending Viewport frame before resetting",
            ));
        }
        self.state = History::default();
        Ok(())
    }

    /// Replaces the complete binding set at the prepared size and format.
    pub fn rebind(&mut self, views: ViewportViews<'_>) -> Result<()> {
        if self.pending.is_some() {
            return Err(invalid(
                "resolve the pending Viewport frame before rebinding",
            ));
        }
        let (mut inputs, offsets) =
            validate_views(&self.device, &views, &self.input_bytes, self.output_bytes)?;
        inputs.push(views.output.buffer.clone());
        // Build both sets before replacing any active bindings.
        let mut buffers = self.network.buffers.clone();
        let mut base_offsets = self.network.buffer_offsets.clone();
        for ((id, buffer), offset) in self
            .network
            .inputs
            .iter()
            .copied()
            .chain([self.network.output])
            .zip(inputs)
            .zip(offsets)
        {
            buffers[id] = buffer;
            base_offsets[id] = offset;
        }
        let groups = viewport_groups(
            &self.device,
            &self.network,
            &self.pairs,
            &buffers,
            &base_offsets,
        )?;
        self.groups = groups;
        self.network.buffers = buffers;
        self.network.buffer_offsets = base_offsets;
        self.external_exposure = views.exposure.is_some();
        Ok(())
    }

    /// Encodes and submits one frame to the device's queue. Use the returned
    /// index to await GPU completion when reading output on the CPU.
    pub fn submit(
        &mut self,
        queue: &wgpu::Queue,
        params: ViewportParams,
    ) -> Result<wgpu::SubmissionIndex> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Viewport"),
            });
        let token = self.encode(&mut encoder, params)?;
        let submission = gpu_checked(&self.device, || Ok(queue.submit([encoder.finish()])));
        match submission {
            Ok(index) => {
                self.confirm(&token)?;
                Ok(index)
            }
            Err(error) => {
                self.abandon(&token)?;
                self.reset()?;
                Err(error)
            }
        }
    }
}

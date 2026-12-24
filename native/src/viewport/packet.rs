//! Viewport planner config and validation for recorded program metadata.
use super::{FRAME_BYTES, ViewportKind, ViewportLayout, ViewportOptions};
use crate::{Command, Error, Operation, PlanResult, Program, Reader, Result, capability_words};
use std::collections::HashSet;

pub(super) fn config_bytes(
    device: &wgpu::Device,
    adapter: Option<&wgpu::Adapter>,
    layout: &ViewportLayout,
    options: ViewportOptions,
    kind: ViewportKind,
) -> Result<Vec<u8>> {
    let limits = device.limits();
    let mut config = vec![
        if adapter.is_some() { 4 } else { 3 },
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
    if layout.inputs.len() != kind.input_count() {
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
    if let Some(adapter) = adapter {
        config.extend(capability_words(device, adapter));
    }
    Ok(config.into_iter().flat_map(u32::to_le_bytes).collect())
}

#[derive(Clone, Debug)]
pub(crate) struct ViewportPacket {
    pub(super) kind: ViewportKind,
    pub(super) input_size: [u32; 2],
    pub(super) pairs: Vec<[usize; 2]>,
    pub(super) total_bytes: u64,
    pub(super) largest_binding: u64,
}

impl ViewportPacket {
    pub(crate) fn parse(reader: &mut Reader<'_>) -> PlanResult<Self> {
        if reader.u32()? != 0x5450_5756 {
            return Err("missing Viewport program metadata".into());
        }
        let kind = ViewportKind::from_word(reader.u32()?)?;
        let input_size = [reader.u32()?, reader.u32()?];
        let count = reader.u32()?;
        if count != if kind == ViewportKind::Temporal { 4 } else { 0 } {
            return Err("invalid Viewport history role count".into());
        }
        let pairs = (0..count)
            .map(|_| Ok([reader.u32()? as usize, reader.u32()? as usize]))
            .collect::<PlanResult<Vec<_>>>()?;
        let low = u64::from(reader.u32()?);
        let high = u64::from(reader.u32()?);
        let largest_binding = u64::from(reader.u32()?);
        Ok(Self {
            kind,
            input_size,
            pairs,
            total_bytes: low | (high << 32),
            largest_binding,
        })
    }

    pub(crate) fn validate(&self, program: &Program) -> PlanResult<()> {
        let metadata = program
            .metadata
            .as_ref()
            .ok_or("missing Viewport replay metadata")?;
        let frame = metadata.frame.ok_or("missing Viewport frame constants")?;
        let valid_buffer = |id: usize| {
            program
                .buffers
                .get(id)
                .filter(|buffer| {
                    buffer.size > 0
                        && buffer.size % 4 == 0
                        && buffer.data.len() as u64 <= buffer.size
                })
                .is_some()
        };
        let mut resources = HashSet::new();
        let roles = program
            .inputs
            .iter()
            .copied()
            .chain([program.output, frame])
            .chain(self.pairs.iter().flatten().copied())
            .chain(metadata.weights.iter().copied());
        if roles
            .into_iter()
            .any(|id| !valid_buffer(id) || !resources.insert(id))
        {
            return Err("invalid or repeated Viewport resource id".into());
        }
        if !program.output_external
            || program.inputs.len() != self.kind.input_count() + 1
            || !(1..=4).contains(&program.output_channels)
            || program.width == 0
            || program.height == 0
            || self.input_size.contains(&0)
            || program.buffers[frame].size != FRAME_BYTES
            || program.buffers[frame].usage & wgpu::BufferUsages::COPY_DST.bits() == 0
        {
            return Err("invalid Viewport external resources".into());
        }
        let max = self.largest_binding;
        if program
            .buffers
            .iter()
            .any(|b| b.size > max || b.size == 0 || b.size % 4 != 0 || b.data.len() as u64 > b.size)
            || self
                .pairs
                .iter()
                .any(|[read, write]| program.buffers[*read].size != program.buffers[*write].size)
            || program
                .pipelines
                .iter()
                .any(|(shader, entry)| *shader >= program.shaders.len() || entry.is_empty())
        {
            return Err("invalid Viewport buffer or shader description".into());
        }
        for group in &program.bind_groups {
            if group.pipeline >= program.pipelines.len() || group.group != 0 {
                return Err("invalid Viewport bind group layout".into());
            }
            let mut bindings = HashSet::new();
            for &[binding, buffer, offset, size] in &group.entries {
                let buffer = program
                    .buffers
                    .get(buffer as usize)
                    .ok_or("invalid Viewport binding buffer")?;
                if !bindings.insert(binding)
                    || u64::from(offset) >= buffer.size
                    || u64::from(offset) + u64::from(size) > buffer.size
                {
                    return Err("invalid Viewport binding range".into());
                }
            }
        }
        for op in &program.operations {
            let Operation::Submit(commands) = op else {
                return Err("unexpected Viewport queue write".into());
            };
            for command in commands {
                let Command::Dispatch {
                    pipeline,
                    bind_group,
                    x,
                    y,
                    z,
                } = *command
                else {
                    return Err("unexpected Viewport recorded copy".into());
                };
                if [x, y, z].contains(&0)
                    || program
                        .bind_groups
                        .get(bind_group)
                        .is_none_or(|g| g.pipeline != pipeline)
                {
                    return Err("invalid Viewport dispatch".into());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Denoiser, ViewportModel, ViewportParams};

    #[test]
    #[ignore = "requires a real GPU and OIDN 3 TZA files (OIDN_VIEWPORT_SPATIAL and OIDN_VIEWPORT_TEMPORAL)"]
    fn viewport_pipeline_cache_survives_size_and_scale_changes() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let experimental = Denoiser::experimental_features(&adapter);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: Denoiser::recommended_features(&adapter) | experimental,
            required_limits: adapter.limits(),
            experimental_features: if experimental.is_empty() {
                wgpu::ExperimentalFeatures::disabled()
            } else {
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            },
            ..Default::default()
        }))
        .unwrap();

        for (file, sizes) in [
            (
                "OIDN_VIEWPORT_SPATIAL",
                &[
                    ([65, 37], [65, 37]),
                    ([157, 115], [157, 115]),
                    ([97, 53], [97, 53]),
                    ([65, 37], [65, 37]),
                ][..],
            ),
            (
                "OIDN_VIEWPORT_TEMPORAL",
                &[
                    ([65, 37], [65, 37]),
                    ([101, 63], [151, 94]),
                    ([77, 51], [154, 102]),
                    ([43, 39], [129, 117]),
                    ([65, 37], [65, 37]),
                ][..],
            ),
        ] {
            let path = std::env::var(file).unwrap();
            let model = ViewportModel::from_tza(&std::fs::read(path).unwrap()).unwrap();
            let mut counts = Vec::new();
            for &(input, output) in sizes {
                let layout = ViewportLayout::new(model.kind(), input, output);
                let options = ViewportOptions {
                    tile_size: [96, 96],
                    ..Default::default()
                };
                let mut workspace = model
                    .prepare_with_adapter(&device, &adapter, &layout, options, None)
                    .unwrap();
                let index = workspace
                    .submit(
                        &queue,
                        ViewportParams {
                            exposure: Some(0.375),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                device
                    .poll(wgpu::PollType::Wait {
                        submission_index: Some(index),
                        timeout: Some(std::time::Duration::from_secs(60)),
                    })
                    .unwrap();
                let regions = workspace.info().regions;
                drop(workspace);
                let count = model
                    .device_cache(&device)
                    .unwrap()
                    .buffers
                    .lock()
                    .unwrap()
                    .0
                    .len();
                let added = count - counts.last().copied().unwrap_or(0);
                if !counts.is_empty() {
                    assert_eq!(added, 0, "{input:?} -> {output:?}");
                }
                eprintln!(
                    "{:?} {input:?} -> {output:?}, {regions} regions, {added} new pipelines",
                    model.kind()
                );
                counts.push(count);
            }
            assert!(counts[0] > 0);
        }
    }
}

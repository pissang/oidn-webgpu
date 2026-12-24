//! Validation for the history roles in recorded Viewport programs.
use super::{FRAME_BYTES, ViewportKind};
use crate::{Command, Operation, PlanResult, Program, Reader};
use std::collections::HashSet;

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

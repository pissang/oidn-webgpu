use crate::{Command, Kernel, Operation, Program, record};
use std::collections::BTreeSet;

const MIB: u32 = 1024 * 1024;
const DEFAULT_LIMITS: [u32; 2] = [256 * MIB, 128 * MIB];
const WHOLE: u32 = 1;
const STRIPS: u32 = 2;
const TILES: u32 = 3;

#[derive(Clone, Copy)]
enum Tiling {
    /// Config version 1 with a fixed tile edge.
    V1(u32),
    /// Config version 2: deprecated tile edge and workspace limit in MiB.
    V2 { edge: u32, memory: u32 },
}
use Tiling::*;

const AUTO: Tiling = V2 { edge: 0, memory: 0 };
const fn memory(mib: u32) -> Tiling {
    V2 { edge: 0, memory: mib }
}

fn config(size: [u32; 2], kernel: Kernel, tiling: Tiling, [max_buffer, max_binding]: [u32; 2], storage: u32) -> Vec<u32> {
    let (version, edge) = match tiling {
        V1(edge) => (1, edge),
        V2 { edge, .. } => (2, edge),
    };
    let mut config = vec![version, size[0], size[1], 0, kernel as u32];
    config.extend([11, storage, 256, 256, 256, 65535, 32, 32]);
    config.extend([1, 1, 0, 8, 8, 8]); // one f16/f32 cooperative matrix
    config.extend([0, 0, 0, 1, 0, edge, 0]);
    if let V2 { memory, .. } = tiling {
        config.extend([memory, max_buffer, max_binding, 256]);
    }
    config
}

fn weights(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/../weights/{name}.tza", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn plan_with(name: &str, size: [u32; 2], kernel: Kernel, tiling: Tiling, limits: [u32; 2], storage: u32) -> Program {
    let config = config(size, kernel, tiling, limits, storage);
    Program::parse(&record(&weights(name), &config, true).unwrap()).unwrap()
}

fn plan(name: &str, size: [u32; 2], kernel: Kernel, tiling: Tiling, limits: [u32; 2]) -> Program {
    plan_with(name, size, kernel, tiling, limits, 32768)
}

fn route(program: &Program) -> (u32, u32) {
    let meta = program.metadata.as_ref().unwrap();
    (meta.route, meta.parts)
}

/// Bytes the Rust API reports as `workspace_bytes`.
fn workspace(program: &Program) -> u64 {
    let weights = &program.metadata.as_ref().unwrap().weights;
    program
        .buffers
        .iter()
        .enumerate()
        .filter(|(id, _)| !program.inputs.contains(id) && *id != program.output && !weights.contains(id))
        .map(|(_, buffer)| buffer.size)
        .sum()
}

fn word(data: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(data[4 * index..4 * index + 4].try_into().unwrap())
}

/// Every output pixel is written exactly once; returns the input column origins.
fn check_output(program: &Program) -> BTreeSet<u32> {
    let mut columns = BTreeSet::new();
    let mut covered = vec![0_u8; (program.width * program.height) as usize];
    for group in &program.bind_groups {
        for &[_, id, _, _] in &group.entries {
            let buffer = &program.buffers[id as usize];
            match buffer.label.as_str() {
                "oidn/native/input/params" => {
                    columns.insert(word(&buffer.data, 4));
                }
                "oidn/native/output/params" => {
                    let (x, y, w, h) = (word(&buffer.data, 2), word(&buffer.data, 3), word(&buffer.data, 4), word(&buffer.data, 5));
                    assert!(x + w <= program.width && y + h <= program.height);
                    for row in y..y + h {
                        let start = (row * program.width + x) as usize;
                        for pixel in &mut covered[start..start + w as usize] {
                            *pixel += 1;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    assert!(covered.iter().all(|&writes| writes == 1));
    columns
}

fn arena_count(program: &Program) -> usize {
    program.buffers.iter().filter(|b| b.label == "oidn/rows/activations").count()
}

#[test]
fn many_tiles_and_strips_replay_in_bounded_batches() {
    for (limit, expected) in [(32, TILES), (48, STRIPS)] {
        let program = plan("rt_hdr_alb_nrm", [1920, 1080], Kernel::ImplicitGemm, memory(limit), DEFAULT_LIMITS);
        let (selected, parts) = route(&program);
        assert_eq!(selected, expected);
        assert!(parts > 1);
        assert!((2..parts as usize).contains(&program.operations.len()));
        let mut total = 0;
        let mut batch_size = None;
        for (i, operation) in program.operations.iter().enumerate() {
            let Operation::Submit(commands) = operation else { panic!("unexpected queue write") };
            let capacity = *batch_size.get_or_insert(commands.len());
            assert!((1..=capacity).contains(&commands.len()));
            assert!(commands.len() == capacity || i + 1 == program.operations.len());
            assert!(commands.iter().all(|command| matches!(command, Command::Dispatch { .. })));
            total += commands.len();
        }
        assert!(total >= 2 * parts as usize);
    }
}

fn check_strips(program: &Program, columns_range: std::ops::RangeInclusive<usize>, limits: [u32; 2], budget: u64) {
    assert_eq!(route(program).0, STRIPS);
    for group in &program.bind_groups {
        for &[_, id, offset, size] in &group.entries {
            let buffer = &program.buffers[id as usize];
            if buffer.label == "oidn/rows/activations" {
                assert_eq!(offset % 256, 0);
                assert!((1..=limits[1]).contains(&size));
                assert!(buffer.size <= u64::from(limits[0]));
                assert!(u64::from(offset) + u64::from(size) <= buffer.size);
            }
        }
    }
    let columns = check_output(program);
    assert!(columns_range.contains(&columns.len()), "{} columns", columns.len());
    assert_eq!(columns.first(), Some(&0));
    assert_eq!(arena_count(program), 1);
    assert!(workspace(program) <= budget);
    assert!(program.shaders.iter().any(|s| s.contains("firstRow")));
}

#[test]
fn automatic_tiling_runs_the_whole_image_when_it_fits_the_device() {
    for (name, size, kernel) in [
        ("rt_hdr_alb_nrm", [1920, 1080], Kernel::SubgroupMatrix),
        ("rt_hdr_alb_nrm_small", [1920, 1080], Kernel::ImplicitGemm),
        ("rt_hdr_alb_nrm", [431, 959], Kernel::ImplicitGemm),
    ] {
        let program = plan(name, size, kernel, AUTO, [1024 * MIB, 1024 * MIB]);
        assert_eq!(route(&program), (WHOLE, 1));
        assert_eq!(arena_count(&program), 0);
        check_output(&program);
    }
}

#[test]
fn automatic_tiling_uses_strips_when_the_whole_image_exceeds_device_limits() {
    for (name, size, kernel, columns) in [
        ("rt_hdr_alb_nrm", [3840, 2160], Kernel::ImplicitGemm, 3),
        ("rt_hdr_alb_nrm_small", [3841, 2161], Kernel::ImplicitGemm, 2),
        ("rt_hdr_calb_cnrm_large", [3840, 2160], Kernel::SubgroupMatrix, 4),
    ] {
        let program = plan(name, size, kernel, AUTO, DEFAULT_LIMITS);
        check_strips(&program, columns..=columns, DEFAULT_LIMITS, u64::from(448 * MIB));
        assert_eq!(route(&program).1 % columns as u32, 0);
    }
}

#[test]
fn memory_limit_excludes_images_and_weights() {
    let limits = [1024 * MIB, 512 * MIB];
    for (name, size, columns) in [
        ("rt_hdr_calb_cnrm_large", [1920, 1080], 1),
        ("rt_hdr_alb_nrm_small", [3840, 2160], 1),
        ("rt_hdr_alb_nrm", [3840, 2160], 2),
        ("rt_hdr_calb_cnrm_large", [3840, 2160], 2),
        ("rt_hdr_calb_cnrm_large", [4096, 2304], 3),
    ] {
        let program = plan(name, size, Kernel::SubgroupMatrix, memory(448), limits);
        check_strips(&program, columns..=columns, limits, u64::from(448 * MIB));
    }
}

#[test]
fn memory_limit_selects_the_cheapest_route_that_fits() {
    let limits = [1024 * MIB, 1024 * MIB];
    let name = "rt_hdr_alb_nrm";
    let size = [1920, 1080];
    let whole = plan(name, size, Kernel::ImplicitGemm, AUTO, limits);
    assert_eq!(route(&whole), (WHOLE, 1));
    let whole_mib = workspace(&whole).div_ceil(u64::from(MIB)) as u32;
    assert_eq!(route(&plan(name, size, Kernel::ImplicitGemm, memory(whole_mib), limits)), (WHOLE, 1));

    // Narrower row windows trade work for memory before tiles do.
    for mib in [whole_mib - 1, 96, 48] {
        let strips = plan(name, size, Kernel::ImplicitGemm, memory(mib), limits);
        check_strips(&strips, 1..=4, limits, u64::from(mib * MIB));
    }
    // Below the smallest strip workspace, the largest rectangular tiles that fit.
    for mib in [40, 32] {
        let tiles = plan(name, size, Kernel::ImplicitGemm, memory(mib), limits);
        assert_eq!(route(&tiles).0, TILES);
        assert!(workspace(&tiles) <= u64::from(mib * MIB));
        assert_eq!(arena_count(&tiles), 0);
        check_output(&tiles);
    }
    let error = record(&weights(name), &config(size, Kernel::ImplicitGemm, memory(1), limits, 32768), true)
        .and_then(|bytes| Program::parse(&bytes).map(|_| ()))
        .unwrap_err();
    assert!(error.contains("max_memory_mb"), "{error}");
}

#[test]
fn deprecated_tile_edge_does_not_change_the_recorded_program() {
    let weights = weights("rt_hdr_alb_nrm");
    for (size, tiling, expected) in [
        ([960, 540], V1(0), WHOLE),
        ([960, 540], AUTO, WHOLE),
        ([3840, 2160], AUTO, STRIPS),
        ([1920, 1080], memory(48), STRIPS),
        ([1920, 1080], memory(32), TILES),
    ] {
        let record_plan = |tiling| {
            let words = config(size, Kernel::ImplicitGemm, tiling, DEFAULT_LIMITS, 32768);
            record(&weights, &words, true).unwrap()
        };
        let baseline = record_plan(tiling);
        assert_eq!(route(&Program::parse(&baseline).unwrap()).0, expected);
        for edge in [1, 432, u32::MAX] {
            let legacy = match tiling {
                V1(_) => V1(edge),
                V2 { memory, .. } => V2 { edge, memory },
            };
            assert!(record_plan(legacy) == baseline, "{size:?} with edge {edge}");
        }
    }
}

#[test]
fn kernels_without_row_support_fall_back_to_tiles() {
    // Direct kernels have no row addressing. Large's final RGB convolution
    // needs more than 8 KiB of workgroup storage, leaving it without a row kernel.
    for (name, kernel, storage) in [
        ("rt_hdr_alb_nrm", Kernel::Direct, 32768),
        ("rt_hdr_calb_cnrm_large", Kernel::ImplicitGemm, 8192),
    ] {
        let program = plan_with(name, [3840, 2160], kernel, AUTO, DEFAULT_LIMITS, storage);
        assert_eq!(route(&program).0, TILES);
        assert_eq!(arena_count(&program), 0);
        check_output(&program);
    }
}

#[test]
fn strips_that_would_need_more_than_four_columns_use_tiles() {
    let program = plan("rt_hdr_calb_cnrm_large", [3840, 2160], Kernel::SubgroupMatrix, AUTO, [160 * MIB, 128 * MIB]);
    assert_eq!(route(&program).0, TILES);
    assert_eq!(arena_count(&program), 0);
}

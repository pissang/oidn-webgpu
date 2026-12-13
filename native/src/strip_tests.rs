use crate::{Kernel, Program, record};
use std::collections::BTreeSet;

const MIB: u32 = 1024 * 1024;

fn plan(
    name: &str,
    size: [u32; 2],
    edge: u32,
    kernel: Kernel,
    version: u32,
    limits: [u32; 2],
) -> Program {
    plan_with_storage(name, size, edge, kernel, version, limits, 32768)
}

fn plan_with_storage(
    name: &str,
    size: [u32; 2],
    edge: u32,
    kernel: Kernel,
    version: u32,
    [max_buffer, max_binding]: [u32; 2],
    workgroup_storage: u32,
) -> Program {
    let weights = std::fs::read(format!(
        "{}/../weights/{name}.tza",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let mut config = vec![version, size[0], size[1], 0, kernel as u32];
    config.extend([11, workgroup_storage, 256, 256, 256, 65535, 32, 32]);
    config.extend([1, 1, 0, 8, 8, 8]); // one f16/f32 cooperative matrix
    config.extend([0, 0, 0, 1, 0, edge, 0]);
    if version == 2 {
        config.extend([max_buffer, max_binding, 256]);
    }
    Program::parse(&record(&weights, &config, true).unwrap()).unwrap()
}

fn workspace(program: &Program) -> u64 {
    let weights = &program.metadata.as_ref().unwrap().weights;
    program
        .buffers
        .iter()
        .enumerate()
        .filter(|(id, _)| {
            !program.inputs.contains(id) && *id != program.output && !weights.contains(id)
        })
        .map(|(_, buffer)| buffer.size)
        .sum()
}

fn check_strips(program: &Program, edge: u32, expected_columns: usize, limits: [u32; 2]) {
    let mut columns = BTreeSet::new();
    let mut covered = vec![0_u8; (program.width * program.height) as usize];
    let mut arenas = BTreeSet::new();
    for group in &program.bind_groups {
        for &[_binding, id, offset, size] in &group.entries {
            let buffer = &program.buffers[id as usize];
            if buffer.label == "oidn/rows/activations" {
                arenas.insert(id);
                assert_eq!(offset % 256, 0);
                assert!((1..=limits[1]).contains(&size));
                assert!(buffer.size <= u64::from(limits[0]));
                assert!(u64::from(offset) + u64::from(size) <= buffer.size);
            }
            let word = |index: usize| {
                let i = 4 * index;
                u32::from_le_bytes(buffer.data[i..i + 4].try_into().unwrap())
            };
            match buffer.label.as_str() {
                "oidn/native/input/params" => {
                    columns.insert(word(4));
                    if expected_columns == 1 {
                        assert_eq!(word(2), program.width.next_multiple_of(16));
                    } else {
                        assert!(word(2) < program.width);
                    }
                    assert!(word(3) < program.height);
                }
                "oidn/native/output/params" => {
                    let (x, y, w, h) = (word(2), word(3), word(4), word(5));
                    assert!(
                        w <= edge && h <= edge && x + w <= program.width && y + h <= program.height
                    );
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
    assert_eq!(columns.len(), expected_columns);
    assert_eq!(columns.first(), Some(&0));
    assert_eq!(arenas.len(), 1);
    assert!(workspace(program) <= u64::from(448 * MIB));
    assert!(covered.iter().all(|&writes| writes == 1));
}

#[test]
fn native_strips_respect_device_limits_and_preserve_output_tiles() {
    let limits = [256 * MIB, 128 * MIB];
    for (name, size, kernel, columns) in [
        ("rt_hdr_alb_nrm", [1920, 1080], Kernel::SubgroupMatrix, 1),
        (
            "rt_hdr_alb_nrm_small",
            [1920, 1080],
            Kernel::SubgroupMatrix,
            1,
        ),
        ("rt_hdr_alb_nrm", [431, 959], Kernel::ImplicitGemm, 1),
        ("rt_hdr_alb_nrm", [959, 431], Kernel::ImplicitGemm, 1),
        ("rt_hdr_alb_nrm", [3840, 2160], Kernel::ImplicitGemm, 3),
        (
            "rt_hdr_alb_nrm_small",
            [3841, 2161],
            Kernel::ImplicitGemm,
            2,
        ),
        (
            "rt_hdr_calb_cnrm_large",
            [3840, 2160],
            Kernel::SubgroupMatrix,
            4,
        ),
    ] {
        let strips = plan(name, size, 439, kernel, 2, limits);
        let tiled = plan(name, size, 439, kernel, 1, limits);
        check_strips(&strips, 432, columns, limits);
        assert_eq!(
            strips.metadata.as_ref().unwrap().tile_count,
            tiled.metadata.as_ref().unwrap().tile_count
        );
        assert!(strips.shaders.iter().any(|s| s.contains("firstRow")));
        assert!(!tiled.shaders.iter().any(|s| s.contains("firstRow")));
    }
}

#[test]
fn strip_workspace_budget_excludes_images_and_weights() {
    let limits = [1024 * MIB, 512 * MIB];
    for (name, size, columns) in [
        ("rt_hdr_calb_cnrm_large", [1920, 1080], 1),
        ("rt_hdr_alb_nrm_small", [3840, 2160], 1),
        ("rt_hdr_alb_nrm", [3840, 2160], 2),
        ("rt_hdr_calb_cnrm_large", [3840, 2160], 2),
        ("rt_hdr_calb_cnrm_large", [4096, 2304], 3),
    ] {
        let strips = plan(name, size, 432, Kernel::SubgroupMatrix, 2, limits);
        check_strips(&strips, 432, columns, limits);
    }
}

#[test]
fn missing_rgb_row_kernel_falls_back_to_the_rectangular_program() {
    // GEMM fits in 8 KiB, but Large's final RGB convolution needs more.
    let render = |version| {
        plan_with_storage(
            "rt_hdr_calb_cnrm_large",
            [960, 540],
            432,
            Kernel::ImplicitGemm,
            version,
            [256 * MIB, 128 * MIB],
            8192,
        )
    };
    let tiled = render(1);
    let fallback = render(2);
    assert_eq!(fallback.metadata.as_ref().unwrap().tile_count, 6);
    assert_eq!(workspace(&fallback), workspace(&tiled));
    assert_eq!(fallback.shaders, tiled.shaders);
}

#[test]
fn strips_that_would_need_more_than_four_columns_use_tiles() {
    let program = plan(
        "rt_hdr_calb_cnrm_large",
        [3840, 2160],
        432,
        Kernel::SubgroupMatrix,
        2,
        [160 * MIB, 128 * MIB],
    );
    assert_eq!(program.metadata.unwrap().tile_count, 45);
    assert!(
        !program
            .buffers
            .iter()
            .any(|b| b.label == "oidn/rows/activations")
    );
}

#[test]
fn whole_image_direct_and_infeasible_strips_keep_rectangular_execution() {
    for (edge, kernel, limit) in [
        (0, Kernel::ImplicitGemm, 1024),
        (432, Kernel::Direct, 256),
        (432, Kernel::ImplicitGemm, 128),
    ] {
        // Two tall columns need more saved features than the device can hold.
        let program = plan(
            "rt_hdr_alb_nrm",
            [864, 4320],
            edge,
            kernel,
            2,
            [limit * MIB, 128 * MIB],
        );
        assert_eq!(
            program.metadata.unwrap().tile_count,
            if edge == 0 { 1 } else { 20 }
        );
        assert!(
            !program
                .buffers
                .iter()
                .any(|b| b.label == "oidn/rows/activations")
        );
    }
}

use crate::{Kernel, Program, record};
use std::collections::BTreeSet;

const MIB: u32 = 1024 * 1024;

fn plan(
    name: &str,
    size: [u32; 2],
    edge: u32,
    kernel: Kernel,
    version: u32,
    max_buffer: u32,
) -> Program {
    let weights = std::fs::read(format!(
        "{}/../weights/{name}.tza",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let mut config = vec![version, size[0], size[1], 0, kernel as u32];
    config.extend([11, 32768, 256, 256, 256, 65535, 32, 32]);
    config.extend([1, 1, 0, 8, 8, 8]); // one f16/f32 cooperative matrix
    config.extend([0, 0, 0, 1, 0, edge, 0]);
    if version == 2 {
        config.extend([max_buffer, 128 * MIB, 256]);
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

fn check_strips(program: &Program, edge: u32, full_width: bool) {
    let mut columns = BTreeSet::new();
    let mut covered = vec![0_u8; (program.width * program.height) as usize];
    let mut arenas = BTreeSet::new();
    for group in &program.bind_groups {
        for &[_binding, id, offset, size] in &group.entries {
            let buffer = &program.buffers[id as usize];
            if buffer.label == "oidn/rows/activations" {
                arenas.insert(id);
                assert_eq!(offset % 256, 0);
                assert!((1..=128 * MIB).contains(&size));
                assert!(u64::from(offset) + u64::from(size) <= buffer.size);
            }
            let word = |index: usize| {
                let i = 4 * index;
                u32::from_le_bytes(buffer.data[i..i + 4].try_into().unwrap())
            };
            match buffer.label.as_str() {
                "oidn/native/input/params" => {
                    columns.insert(word(4));
                    if full_width {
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
    assert_eq!(columns.len() == 1, full_width);
    assert_eq!(columns.first(), Some(&0));
    assert_eq!(arenas.len(), 1);
    assert!(covered.iter().all(|&writes| writes == 1));
}

#[test]
fn native_strips_share_one_arena_and_keep_the_tile_budget() {
    for (name, size, kernel, full_width) in [
        ("rt_hdr_alb_nrm", [1920, 1080], Kernel::SubgroupMatrix, true),
        (
            "rt_hdr_alb_nrm_small",
            [1920, 1080],
            Kernel::SubgroupMatrix,
            true,
        ),
        ("rt_hdr_alb_nrm", [431, 959], Kernel::ImplicitGemm, true),
        ("rt_hdr_alb_nrm", [959, 431], Kernel::ImplicitGemm, true),
        ("rt_hdr_alb_nrm", [3840, 2160], Kernel::ImplicitGemm, false),
        (
            "rt_hdr_alb_nrm_small",
            [3841, 2161],
            Kernel::ImplicitGemm,
            false,
        ),
        (
            "rt_hdr_calb_cnrm_large",
            [3840, 2160],
            Kernel::SubgroupMatrix,
            false,
        ),
    ] {
        let strips = plan(name, size, 439, kernel, 2, 256 * MIB);
        let tiled = plan(name, size, 439, kernel, 1, 256 * MIB);
        check_strips(&strips, 432, full_width);
        assert!(workspace(&strips) <= workspace(&tiled));
        assert_eq!(
            strips.metadata.as_ref().unwrap().tile_count,
            tiled.metadata.as_ref().unwrap().tile_count
        );
        assert!(strips.shaders.iter().any(|s| s.contains("firstRow")));
        assert!(!tiled.shaders.iter().any(|s| s.contains("firstRow")));
    }
}

#[test]
fn whole_image_direct_and_infeasible_strips_keep_rectangular_execution() {
    for (edge, kernel, limit) in [
        (0, Kernel::ImplicitGemm, 1024),
        (432, Kernel::Direct, 256),
        (432, Kernel::ImplicitGemm, 128),
    ] {
        // Two tall columns need more saved features than the device can hold.
        let program = plan("rt_hdr_alb_nrm", [864, 4320], edge, kernel, 2, limit * MIB);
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

use oidn_webgpu::{
    ViewportDepth, ViewportLayout, ViewportModel, ViewportOptions, ViewportParams, wgpu,
};

fn read(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prepared: &oidn_webgpu::PreparedViewport,
) -> Vec<f32> {
    let size = prepared.output_byte_size();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(prepared.output_buffer(), 0, &staging, 0, size);
    let index = queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(index),
            timeout: Some(std::time::Duration::from_secs(60)),
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    staging
        .get_mapped_range(..)
        .unwrap()
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}

#[test]
#[ignore = "requires a real GPU and OIDN 3 TZA files (OIDN_VIEWPORT_SPATIAL and OIDN_VIEWPORT_TEMPORAL)"]
fn viewport_gpu_frames() {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .unwrap();
    eprintln!("Adapter: {:?}", adapter.get_info());
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let mut samples = serde_json::Map::new();
    for temporal in [false, true] {
        let file = std::env::var(if temporal {
            "OIDN_VIEWPORT_TEMPORAL"
        } else {
            "OIDN_VIEWPORT_SPATIAL"
        })
        .unwrap();
        let model = ViewportModel::from_tza(&std::fs::read(file).unwrap()).unwrap();
        let layout = ViewportLayout::new(
            model.kind(),
            [9, 7],
            if temporal { [19, 15] } else { [9, 7] },
        );
        let mut prepared = model
            .prepare(&device, &layout, ViewportOptions::default(), None)
            .unwrap();
        upload(&queue, &prepared, temporal);
        let mut packed = model
            .prepare(
                &device,
                &layout,
                ViewportOptions {
                    packed_dot: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        upload(&queue, &packed, temporal);
        let first_params = ViewportParams {
            jitter: [-0.25, 0.25],
            frame_id: Some(20),
            ..Default::default()
        };
        prepared.submit(&queue, first_params).unwrap();
        let first = read(&device, &queue, &prepared);
        packed.submit(&queue, first_params).unwrap();
        assert_eq!(first, read(&device, &queue, &packed));
        assert!(first.iter().all(|x| x.is_finite() && *x >= 0.0));
        assert!(first.iter().any(|&x| x > 0.1));
        eprintln!(
            "{:?} first {:?} {:?}",
            model.kind(),
            prepared.info(),
            &first[..9]
        );

        let mut discarded =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let token = prepared
            .encode(&mut discarded, ViewportParams::default())
            .unwrap();
        assert!(
            prepared
                .encode(&mut discarded, ViewportParams::default())
                .is_err()
        );
        assert!(prepared.reset().is_err());
        drop(discarded);
        prepared.abandon(&token).unwrap();
        assert!(prepared.confirm(&token).is_err());
        let second = if temporal {
            let second_params = ViewportParams {
                previous_frame_id: Some(20),
                frame_id: Some(21),
                ..Default::default()
            };
            prepared.submit(&queue, second_params).unwrap();
            let second = read(&device, &queue, &prepared);
            assert_ne!(first, second);
            assert!(second.iter().all(|x| x.is_finite() && *x >= 0.0));
            let reverse_z = ViewportParams {
                previous_frame_id: Some(21),
                depth: ViewportDepth::ReverseZ {
                    near: 0.1,
                    far: f32::INFINITY,
                },
                ..Default::default()
            };
            prepared.submit(&queue, reverse_z).unwrap();
            assert!(
                read(&device, &queue, &prepared)
                    .iter()
                    .all(|x| x.is_finite())
            );
            second
        } else {
            first.clone()
        };
        prepared.reset().unwrap();
        prepared.submit(&queue, first_params).unwrap();
        assert_eq!(first, read(&device, &queue, &prepared));
        samples.insert(
            if temporal { "temporal" } else { "spatial" }.to_string(),
            serde_json::json!({ "first": first, "second": second }),
        );
    }
    if let Ok(path) = std::env::var("OIDN_VIEWPORT_GPU_SAMPLES") {
        std::fs::write(path, serde_json::Value::Object(samples).to_string()).unwrap();
    }
}
fn upload(queue: &wgpu::Queue, prepared: &oidn_webgpu::PreparedViewport, temporal: bool) {
    for (role, buffer) in prepared.input_buffers().enumerate() {
        let values: Vec<f32> = (0..buffer.size() / 4)
            .map(|i| match (temporal, role) {
                (_, 0) => 0.2 + 1.4 * ((i * 7) % 19) as f32 / 18.0,
                (_, 1) => 0.3,
                (true, 2) => 0.07,
                (false, 2) | (true, 3) => {
                    if i % 3 == 2 {
                        1.0
                    } else {
                        0.0
                    }
                }
                (true, 4) => 0.2,
                (true, 5) => 2.0,
                (true, 6) => {
                    if i % 3 == 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                _ => unreachable!(),
            })
            .collect();
        let data: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        queue.write_buffer(buffer, 0, &data);
    }
}

#[test]
#[ignore = "requires a real GPU and Temporal TZA (OIDN_VIEWPORT_TEMPORAL)"]
fn viewport_gpu_sizes() {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
            max_buffer_size: adapter.limits().max_buffer_size,
            ..Default::default()
        },
        ..Default::default()
    }))
    .unwrap();
    let model = ViewportModel::from_tza(
        &std::fs::read(std::env::var("OIDN_VIEWPORT_TEMPORAL").unwrap()).unwrap(),
    )
    .unwrap();
    for output_size in [[1280, 720], [1920, 1080]] {
        let layout = ViewportLayout::new(model.kind(), [1280, 720], output_size);
        let start = std::time::Instant::now();
        let mut prepared = model
            .prepare(
                &device,
                &layout,
                ViewportOptions {
                    packed_dot: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        let preparation = start.elapsed();
        upload(&queue, &prepared, true);
        let mut samples = Vec::new();
        for _ in 0..4 {
            let start = std::time::Instant::now();
            let index = prepared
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
            samples.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let result = read(&device, &queue, &prepared);
        assert!(result.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(result.iter().any(|&v| v > 0.1));
        eprintln!(
            "{:?} prepare_ms={:.1} submit_ms={samples:?}",
            prepared.info(),
            preparation.as_secs_f64() * 1000.0
        );
    }
}

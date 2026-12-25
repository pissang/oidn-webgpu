use oidn_webgpu::{
    Denoiser, ViewportDepth, ViewportLayout, ViewportModel, ViewportOptions, ViewportParams, wgpu,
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

fn viewport_device(adapter: &wgpu::Adapter) -> (wgpu::Device, wgpu::Queue) {
    let experimental = Denoiser::experimental_features(adapter);
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: Denoiser::recommended_features(adapter)
            | experimental
            | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY),
        required_limits: adapter.limits(),
        experimental_features: if experimental.is_empty() {
            wgpu::ExperimentalFeatures::disabled()
        } else {
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        },
        ..Default::default()
    }))
    .unwrap()
}

#[test]
#[ignore = "requires a real GPU and OIDN 3 TZA files (OIDN_VIEWPORT_SPATIAL and OIDN_VIEWPORT_TEMPORAL)"]
fn viewport_gpu_frames() {
    let instance = wgpu::Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .unwrap();
    eprintln!("Adapter: {:?}", adapter.get_info());
    let (device, queue) = viewport_device(&adapter);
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
            .prepare_with_adapter(&device, &adapter, &layout, ViewportOptions::default(), None)
            .unwrap();
        upload(&queue, &prepared, temporal);
        let prepare = |options| {
            let workspace = model.prepare(&device, &layout, options, None).unwrap();
            upload(&queue, &workspace, temporal);
            workspace
        };
        let run = |workspace: &mut oidn_webgpu::PreparedViewport, params| {
            workspace.submit(&queue, params).unwrap();
            read(&device, &queue, workspace)
        };
        let mut standard = prepare(ViewportOptions::default());
        let mut packed = prepare(ViewportOptions {
            packed_dot: true,
            ..Default::default()
        });
        let first_params = ViewportParams {
            jitter: [-0.25, 0.25],
            frame_id: Some(20),
            ..Default::default()
        };
        let first = run(&mut prepared, first_params);
        assert_eq!(first, run(&mut standard, first_params));
        assert_eq!(first, run(&mut packed, first_params));

        // On small frames FP16 panels cost more than the scratch space they save.
        let standard_bytes = standard.info().workspace_bytes;
        let packed_bytes = packed.info().workspace_bytes;
        if standard_bytes > packed_bytes {
            for budget in [standard_bytes - 1, packed_bytes] {
                let mut capped = prepare(ViewportOptions {
                    max_memory_bytes: budget.try_into().unwrap(),
                    ..Default::default()
                });
                assert!(capped.info().workspace_bytes <= budget);
                assert_eq!(first, run(&mut capped, first_params));
            }
        }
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
            let second = run(&mut prepared, second_params);
            assert_eq!(second, run(&mut standard, second_params));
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
            assert!(run(&mut prepared, reverse_z).iter().all(|x| x.is_finite()));
            second
        } else {
            first.clone()
        };
        prepared.reset().unwrap();
        assert_eq!(first, run(&mut prepared, first_params));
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
    let (device, queue) = viewport_device(&adapter);
    eprintln!(
        "Adapter: {:?}, matrix configurations: {:?}",
        adapter.get_info(),
        adapter.cooperative_matrix_properties()
    );
    let model = ViewportModel::from_tza(
        &std::fs::read(std::env::var("OIDN_VIEWPORT_TEMPORAL").unwrap()).unwrap(),
    )
    .unwrap();
    let mut expected = Vec::new();
    for packed_dot in [true, false] {
        let mut last = None;
        for (case, output_size) in [[1280, 720], [1920, 1080], [1280, 720]]
            .into_iter()
            .enumerate()
        {
            let layout = ViewportLayout::new(model.kind(), [1280, 720], output_size);
            let start = std::time::Instant::now();
            let prepared = model
                .prepare_with_adapter(
                    &device,
                    &adapter,
                    &layout,
                    ViewportOptions {
                        packed_dot,
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
            let preparation = start.elapsed();
            last = Some(prepared);
            let prepared = last.as_mut().unwrap();
            upload(&queue, prepared, true);
            let samples = timed_frames(&device, &queue, prepared);
            let result = read(&device, &queue, prepared);
            assert!(result.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(result.iter().any(|&v| v > 0.1));
            if packed_dot {
                expected.push(result);
            } else {
                assert!(
                    result == expected[case],
                    "Convolution variants differ at {output_size:?}"
                );
            }
            eprintln!(
                "packed={packed_dot} {:?} prepare_ms={:.1} (wall, encode and submit, GPU) ms={samples:?}",
                prepared.info(),
                preparation.as_secs_f64() * 1000.0
            );
        }
        drop(last);
    }
}

fn timed_frames(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    prepared: &mut oidn_webgpu::PreparedViewport,
) -> Vec<(f64, f64, Option<f64>)> {
    let queries = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
        .then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            })
        });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (0..12)
        .map(|_| {
            let start = std::time::Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            let params = ViewportParams {
                exposure: Some(0.375),
                ..Default::default()
            };
            let token = if let Some(queries) = &queries {
                let token = prepared
                    .encode_with_timestamps(&mut encoder, params, queries, Some(0), Some(1))
                    .unwrap();
                encoder.resolve_query_set(queries, 0..2, &resolve, 0);
                encoder.copy_buffer_to_buffer(&resolve, 0, &staging, 0, 16);
                token
            } else {
                prepared.encode(&mut encoder, params).unwrap()
            };
            let index = queue.submit([encoder.finish()]);
            let encode = start.elapsed().as_secs_f64() * 1000.0;
            prepared.confirm(&token).unwrap();
            let result = queries.as_ref().map(|_| {
                let (tx, rx) = std::sync::mpsc::channel();
                staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
                rx
            });
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: Some(std::time::Duration::from_secs(60)),
                })
                .unwrap();
            let wall = start.elapsed().as_secs_f64() * 1000.0;
            let gpu = result.and_then(|rx| {
                rx.recv().unwrap().unwrap();
                let elapsed = {
                    let range = staging.get_mapped_range(..).unwrap();
                    let read_tick =
                        |start| u64::from_le_bytes(range[start..start + 8].try_into().unwrap());
                    let (begin, end) = (read_tick(0), read_tick(8));
                    end.checked_sub(begin)
                        .filter(|&ticks| ticks > 0 && end != u64::MAX)
                };
                staging.unmap();
                elapsed.map(|ticks| ticks as f64 * queue.get_timestamp_period() as f64 / 1e6)
            });
            (wall, encode, gpu)
        })
        .collect()
}

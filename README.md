# oidn-webgpu

[Open Image Denoise](https://github.com/RenderKit/oidn) (OIDN) on WebGPU. It denoises path-traced images on the GPU, in browsers and natively through [wgpu](https://wgpu.rs).

> Formerly published as `oidn-web`; versions up to 0.5.0 remain available under that name.

![Classroom 2 at 8 samples: noisy input on the left, OIDN denoised output on the right](https://raw.githubusercontent.com/pissang/oidn-webgpu/main/docs/images/classroom2-comparison.png)

[Classroom 2 in MuTracer](https://mutracer.meimu-studio.com/viewer/#model=research-classroom2&envIntensity=4&skyTime=16.0833&envResolution=2k&groundShadow=false&maxSamples=8&denoiseWhileConverging=true), rendered at 1280 × 720.

## Runtimes

| Runtime                                                 | Status         | Distribution                         | Guide                                             |
| ------------------------------------------------------- | -------------- | ------------------------------------ | ------------------------------------------------- |
| Browser (WebGPU)                                        | Released (0.x) | npm `oidn-webgpu`                    | [docs/web.md](docs/web.md)                        |
| C/C++, sharing the host's Metal, Vulkan or DX12 buffers | Experimental   | GitHub Releases or build from source | [native/README.md](native/README.md#gpu-c-api)    |
| Rust, sharing the host's wgpu device and buffers        | Experimental   | crates.io or Cargo Git dependency    | [native/README.md](native/README.md#rust-api)     |
| C, CPU images in and out                                | Experimental   | GitHub Releases or build from source | [native/README.md](native/README.md#cpu-c-filter) |

Every runtime executes the same WGSL kernels, planned by the same TypeScript core. The [native guide](native/README.md) records tested GPU configurations and output validation.

## Quick start (browser)

```shell
npm i oidn-webgpu
```

Weights are not in the package. Copy a `.tza` file from [`weights/`](weights/) or [oidn-weights](https://github.com/RenderKit/oidn-weights) and serve it with your app.

```ts
import { loadDenoiser } from 'oidn-webgpu';

const denoiser = await loadDenoiser('/weights/rt_ldr.tza');
const { output } = await denoiser.denoise({ color: ctx.getImageData(0, 0, width, height) });
ctx.putImageData(output, 0, 0);
```

The [browser guide](docs/web.md) covers HDR input, auxiliary images, GPU buffers, cancellation, warm-up and sharing the GPU with a renderer. Upgrading from 0.6: [Migrate from 0.6 to 0.7](docs/migration-0.7.md).

## Choose weights

Pick the weights from what your renderer produces. The same files work in every runtime.

| File                                                                             | Color        | Auxiliary inputs                                   | Browser options                     |
| -------------------------------------------------------------------------------- | ------------ | -------------------------------------------------- | ----------------------------------- |
| `rt_ldr.tza`                                                                     | LDR          | none                                               | `{}`                                |
| `rt_ldr_alb_nrm.tza`                                                             | LDR          | albedo + normal                                    | `{}`                                |
| `rt_hdr.tza`                                                                     | HDR          | none                                               | `{ hdr: true }`                     |
| `rt_hdr_alb_nrm.tza`                                                             | HDR          | albedo + normal                                    | `{ hdr: true }`                     |
| `rt_hdr_alb_nrm_small.tza`                                                       | HDR          | albedo + normal; faster, lower quality             | `{ hdr: true }`                     |
| `rt_hdr_calb_cnrm.tza`                                                           | HDR          | noise-free albedo + normal                         | `{ hdr: true }`                     |
| `rt_hdr_calb_cnrm_large.tza`                                                     | HDR          | noise-free albedo + normal; slower, higher quality | `{ hdr: true }`                     |
| `rtlightmap_hdr.tza` ([oidn-weights](https://github.com/RenderKit/oidn-weights)) | HDR lightmap | none                                               | `{ hdr: true, hdrTransfer: 'log' }` |

For the models above, pass `hdr` to match the weights. The library detects the model size and auxiliary inputs from the file.

### OIDN 3 Viewport

| TZA file | Use | Required inputs |
| --- | --- | --- |
| [`rtvsd_col_alb_nrm_i8.tza`](https://github.com/RenderKit/oidn-weights/blob/8dbb37d77409ddc85afe581898600b2d6e175358/rtvsd_col_alb_nrm_i8.tza) | Spatial, same-size output | Color, albedo, normal |
| [`rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza`](https://github.com/RenderKit/oidn-weights/blob/8dbb37d77409ddc85afe581898600b2d6e175358/rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8.tza) | Temporal, 1× to 3× output | Color, diffuse and specular albedo, normal, roughness, depth, motion |

In browsers, load Spatial weights with `loadDenoiser` and Temporal weights with `loadTemporalDenoiser`. See the [Browser Viewport API](docs/web.md#oidn-3-viewport) and [Native Viewport API](native/README.md#oidn-3-viewport).

## Documentation

| Document                                                                 | Covers                                                                                   |
| ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| [docs/web.md](docs/web.md)                                               | Browser API: loading, inputs, `denoise`, GPU pipelines, sharing, precision, profiling    |
| [docs/migration-0.7.md](docs/migration-0.7.md)                           | Browser upgrade from 0.6: before/after code, deprecated forms, behavior changes          |
| [native/README.md](native/README.md)                                     | GPU C/C++, CUDA, Rust and CPU C APIs, image contract, builds and precompiled packages    |
| [native/examples/gpu-integration.md](native/examples/gpu-integration.md) | GPU C API step by step in plain C, C++17 wrapper details, Windows CUDA adapter           |
| [docs/development.md](docs/development.md)                               | Architecture, build/test/benchmark commands, updating OIDN models, CI                    |
| [docs/native-release.md](docs/native-release.md)                         | Maintainer guide for publishing native packages and the crate                            |
| [AGENTS.md](AGENTS.md)                                                   | Repository map and working rules for coding agents and contributors                      |
| [llms.txt](llms.txt)                                                     | Doc index for LLM tools                                                                  |
| [CHANGELOG.md](CHANGELOG.md)                                             | Browser package release notes and migration steps                                        |
| [native/CHANGELOG.md](native/CHANGELOG.md)                               | Native library (Rust crate, C/C++ packages) release notes and migration steps            |

## Examples and users

- Run `npm run dev` and open a page in [`/examples/`](examples/). The `viewport.html` example accepts either OIDN 3 TZA file above.
- [Basic example](https://oidn-web-example.vercel.app/) ([code](https://github.com/pissang/oidn-web-example/blob/main/src/main.js)), built on the earlier `oidn-web` 0.3 API
- [three-gpu-pathtracer `OIDNDenoiser`](https://github.com/gkjohnson/three-gpu-pathtracer/blob/main/src/webgpu/API.md#oidndenoiser)
- [Vector to 3D](https://www.figma.com/community/plugin/1264600219316901594/) Figma plugin

## Credits and license

Inspired by Max Liani's series [DNND: a deep neural network dive](https://maxliani.wordpress.com/2023/03/17/dnnd-1-a-deep-neural-network-dive/).

Code is MIT licensed ([LICENSE](LICENSE)). The OIDN weights in [`weights/`](weights/) are Apache 2.0 ([weights/LICENSE.txt](weights/LICENSE.txt)).

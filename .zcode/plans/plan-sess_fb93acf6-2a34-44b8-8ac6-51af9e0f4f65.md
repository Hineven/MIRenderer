## 程序化体积云 — 第一阶段：密度场 + 简单 march 可视化

### 目标
大气中程序化云的密度场生成与简单 raymarching 可视化，重点是程序化生成算法调试。不做：真实光照研究（单散射最简版即可）、穿云 GI 交互（明确后置）、降噪实现（但通道架构预留）、云影。

### 架构决策
1. **密度场 = 世界空间平铺噪声 3D 纹理**（128³ R8_UNORM）：bake 一次，采样时 `frac(world / tile_size)` wrap 平铺，与相机无关；**只在密度 cvar 变化时重 bake**（快照比较，不依赖 cvar dirty 机制）。持久纹理放 `RendererViewPersistentData`（`r_persistent.h`），Init 建一次 + SetExport，绝不每帧重建（大气 LUT 同款规则）。
2. **CPU 数据通道**：2D coverage map（512² R8）由 CPU 生成（`NoiseHelpers::PerlinNoise2D` 周期 FBM，`repeat=512` 保证平铺无缝）→ 上传 GPU → bake shader 采样混合。通路打通后，后续换复杂算法只改 CPU 生成器。
3. **云 radiance 独立通道**（对齐 `DiffuseDirectLightingData::radiance` → denoiser → composition 模式）：`CloudLightingData::radiance`（film 尺寸 R16G16B16A16_FLOAT，RGB=云光照、A=透射率），composition 作为独立输入消费（`EnableCloud` 开关）。**为 denoiser 预留**：将来加 `denoised_cloud_radiance` + `CVar_UseDenoisedCloudLighting` 切换（仿 `CVar_UseDenoisedDirectLighting`，r_composition.cpp:37-42），本阶段不实现。
4. **合成语义**：与现有体积项同构 `Radiance * T + InScatter`。云 march 用 G_Depth 截断（march 到 min(云层远点, 几何深度)，相机在云层内从相机开始）→ 几何像素云遮几何、天空像素云叠天空自动成立，无需额外深度纹理。
5. **调试设施**：cvar 全家桶（`r.cloud.*`，pymi 立即可用）；march shader 内 debug mode（0=正常 / 1=积分密度 / 2=透射率 / 3=3D 密度水平切片伪彩——切片高度 cvar 控制，直接可视化密度场形态）；导出通道 `cloud_radiance`（debug mode 下即切片/密度显示）；`r.debug.view_mode` 加分支上屏。

### 文件改动

**1. 新增 `mi/renderer/shaders/Cloud.hlsl`**
- 3D hash（基于 `pcgHash`，`headers/Hash.hlsl` 已有）+ 3D value noise（trilinear）+ FBM（多 octave）
- `BakeCloudDensity`（`[numthreads(4,4,4)]`，dispatch 32³）：texel→世界坐标 `(idx+0.5)/128 * tile_size`；`density = height_gradient(h) * remap(FBM(world*freq+seed), 1-coverage, 1, 0, 1) * density_scale`；height_gradient = 双 smoothstep [floor, ceil]；coverage 可选采样 CPU map（`frac(world_xz * map_scale)` wrap）；写 `RWTexture3D` R8
- `CloudRayMarch`（`[numthreads(8,8,1)]`，全屏）：射线 `ro = NDC2ToCameraOrigin`、`rd = NDC2ToCameraDirectionUnnormalized`（`headers/Camera.hlsl`，|rd|∝线性深度，`t = (h - ro.y)/rd.y` 即米制）；march 范围 = 射线与 [ceil, floor] 交点（相机在层内从 0 开始），远点截断于几何深度（`ReversedZDepthToLinearDepth` + G_Depth）；每步：密度→`σ = density*extinction`、`T *= exp(-σ*dt)`、单散射 `radiance += T*σ*sun_irradiance*exp(-σ*light_dist)`（`light_dist = (ceil-h)/max(sun_dir.y,eps)` 简化光程），powder 可选（cvar，默认 0）；输出 RGBA（RGB radiance、A transmittance）；debug mode 分支改写输出
- 采样器：LinearWrapSampler（密度/覆盖图）、PointEdgeSampler（G_Depth）

**2. 新增 `mi/renderer/renderer/r_cloud.h` / `r_cloud.cpp`**
- cvar：`r.cloud.enable`(bool,默认 false)、`r.cloud.density.{tile_size(3000),seed,frequency,octaves(4),scale,height_floor(1500),height_ceil(3500),coverage(0.5)}`、`r.cloud.coverage.{enable(map,默认false),map_scale}`、`r.cloud.march.{steps(64),extinction,powder(0)}`、`r.cloud.debug.{mode(0),slice_height}`
- `CloudUB`（cvar 填充 + SunDirection/SunIrradiance 来自场景平行光，复用 r_sky.cpp:196-232 的取法）
- `CloudDensityBakeShader` / `CloudRayMarchShader`（`IMPLEMENT_RDG_COMPUTE_SHADER(..., "mi/renderer/shaders/Cloud.hlsl", "BakeCloudDensity"/"CloudRayMarch")`，r_sky.cpp:112-141 模式）
- `Renderer::Render_UpdateCloudDensity`：need_bake（首帧 true）+ 密度 cvar 快照比较；bake 用 `Helpers::AddComputePass` + `kNeverCull`（r_sky.cpp:357 模式）；coverage map CPU 生成（`PerlinNoise2D` FBM，repeat=512）+ `Helpers::Upload_Async` 上传（mi_renderer_init.cpp:20-29 模式），coverage cvar 变化时重建
- `Renderer::Render_CloudRayMarch`：enable 时 `Allocate` march 输出纹理（仿 `VolumeGridDirectLightingData::Allocate`，r_volume_grid_direct_lighting.cpp:26-36）+ AddComputePass
- `CloudLightingData`（仿 `VolumeGridDirectLightingData`，r_volume_grid_direct_lighting.h:16-21）：`TRef<RDGTexture> radiance` + `Allocate`

**3. 修改 `mi/renderer/renderer/r_persistent.h`**：加 cloud 持久成员（仿 multi_scatter_ 结构，注释同步"绝不每帧重建"规则）：
```cpp
// --- Procedural cloud density field ---
// 128^3 R8 world-tiling density texture + optional CPU-sent 2D coverage map.
// Created once in Init(); re-baked only when the density cvars change (snapshot
// comparison in r_cloud.cpp). Same "never recreate per frame" rule as the LUTs.
struct {
    TRef<RDGTexture> density_;
    TRef<RDGTexture> coverage_;
    bool need_bake_ { true };
} cloud_;
```

**4. 修改 `mi/renderer/mi_renderer_view.cpp`**：`Init()`（:290-338 区）创建 density（`Create3D(128,128,128,kR8_UNORM,kShaderResource|kUnorderedAccess|kTransferSrc)` + SetName("CloudDensity") + SetExport）与 coverage（`Create2D(512,512,kR8_UNORM,...)` + SetName("CloudCoverageMap") + SetExport）

**5. 修改 `mi/renderer/mi_renderer.cpp`**
- `Render()` 在 `Render_DenoiseLighting`(:683) 与 `Render_LightingComposition`(:696) 之间插入 `Render_UpdateCloudDensity(view, builder)` + `Render_CloudRayMarch(view, builder)`（G_Depth 已可用）
- `RegisterResource("cloud_radiance", ...)`（仿 :685-688，enable 时）

**6. 修改 `mi/renderer/renderer/r_composition.cpp` + `mi/renderer/shaders/LightingComposition.hlsl`**
- 参数区加 `SHADER_RESOURCE_PARAMETER(Texture2D, CloudRadiance)`；UB 加 `uint EnableCloud`（:85-94 区，注意 16 字节对齐）；绑定 `view->cloud_lighting_ ? ...radiance.Raw() : nullptr`（仿 VolumeGridDirectLightingTexture :152）
- 合成（:105-108 区，两条路径都加）：
  ```hlsl
  // Clouds: marched layer, RGB = in-scattered radiance, A = transmittance (geometry
  // depth clipped). Same semantics as the volume terms; enabled via UB.EnableCloud.
  // NOTE: cloud radiance stays a separate channel (r_cloud) so a dedicated denoiser
  // can consume it later (denoised_cloud_radiance + use_denoised switch).
  float4 Cloud = CloudRadiance.SampleLevel(PointEdgeSampler, UV, 0);
  float3 CloudRadianceTerm = UB.EnableCloud != 0 ? Cloud.rgb : 0;
  float CloudTransmittance = UB.EnableCloud != 0 ? Cloud.a : 1.0f;
  // Radiance = (Emission + SurfaceRadiance) * Transmittance * CloudTransmittance
  //         + VolumeRadiance + VolumeGridRadiance + CloudRadianceTerm;
  ```
- `RWShadedRadianceWithoutEmission` / `RWShadedVolumeRadiance` 不动（云不进 reuse）；aerial perspective 先按现状（云随几何一起雾化，远处云雾化偏差留 TODO）

**7. 修改 `applications/3d_viewer/viewer_app.cpp`**：导出表加 `{"cloud_radiance", {"cloud_radiance", nullptr, PixelFormatType::kUnknown, false}}`（:56-73）+ `GetSupportedViewerFrameExportNames`（:78-101）加名字

**8. 修改 `applications/3d_viewer/pymi/zmq_client.py`**：`VIEWER_EXPORT_CHANNELS` 文档加 `cloud_radiance` 条目

**9. 修改 `mi/renderer/renderer/r_debug_views.cpp`**：`debug_views_` 加 `visualize_clouds_output_` 成员（mi_renderer_view.h:151-157），`CVar_DebugViewMode` else-if 链（:303-312）加分支：云开启时把 `cloud_lighting_->radiance` CopyTexture 到 debug_output_ 上屏

### 明确不做
- 云的多次散射/真实光照研究（第一阶段为 Beer-Lambert 单散射 + 简化光程 + 可选 powder）
- 穿云 GI 交互（1-scattering 后置）
- denoiser 实现（只留通道架构与注释）
- 云影、风/动画、时域重投影/降分辨率、3D 纹理完整导出（C 阶段）
- 不动 `r_sky.cpp` 大气代码、不动 GigaVoxel/体积网格管线

### 验证
用户自行 build（RelWithDebInfo）。手动验证路径：`r.cloud.enable 1` 看云；`r.cloud.debug.mode 1/2/3` 调试显示（3=密度切片，配合 `r.cloud.debug.slice_height`）；改 `r.cloud.density.*` 观察自动重建（快照触发）；`pymi export --types cloud_radiance` 导出核验（含 stats 检查）；`r.debug.view_mode` 新分支上屏。新增 shader 需注意维度验证 B（C++ 声明 Texture3D/RWTexture3D 与 shader 一致，已就绪）。
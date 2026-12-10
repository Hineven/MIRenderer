# Hash Grid 多跳光照缓存方案（待审阅）

本文记录 screen probe、镜面反射和液体反射共用 secondary-hit 路径的多跳光照升级方案。方案已获批准并按此实施，实际验证范围见第 10 节。

## 1. 目标与边界

目标：

- Hash Grid 的直接光 NEE 不再采样 skydome；太阳、局部光和方块光的现有路径保持不变。
- 对屏幕历史未能完整解析的 surface visibility hit，增加一次 cosine-weighted hemisphere 漫反射采样。
- 新增 ray 使用 coarse visibility tracing。命中后仍按 screen history → 现有 Hash Grid 的顺序解析，miss 时读取 skydome。
- 第二跳不计算 NEE、太阳或 shadow ray，不创建新的 cache key，也不向第二跳 cell 写入样本。
- screen probe、specular reflection 和 liquid reflection 复用同一套实现。

本期不做：

- 不修改 primary surface 的直接光天空采样。
- 不修改 `VolumeIndirectLighting.hlsl` 的独立路径。
- 不改变 Hash Grid 的 key、tile 布局、持久化格式和反射命中的消费方式。
- 不在单帧内递归生成第三跳。多跳通过已有 cache 的帧间反馈形成。

## 2. 当前路径

`SecondaryHitRayBatch` 已经提供共用抽象（`r_diffuse_indirect_lighting.h`）。每个 batch 的所有者负责 ray 生成、coarse trace 和第一层 screen resolve；未解析的 hit 进入 `hit_shading_point_list`。

当前顺序如下：

1. `ResolveHitLightingFromScreenHistoryAndSpecialEmitter` 尝试屏幕历史，处理特殊 emitter 和天空 miss，并收集未解析 hit（`DiffuseIndirectLighting.hlsl:1058`）。
2. `SampleLightRaysForUpdateRayHits` 对未解析 hit 做 NEE，调用 `HashGrids_AllocateTile`，生成 shadow ray（`DiffuseIndirectLighting.hlsl:1177`）。当前 `SampleOneLightSample_RIS` 的 `bWithEnvironment` 为 `true`，所以 skydome 也进入直接光采样。
3. `ResolveUpdateRayHitsDirectLightingFromTraceResult` 将直接光写入第一跳 cell 的更新缓冲（`DiffuseIndirectLighting.hlsl:1323`）。
4. `Render_UpdateHashGridCache` 先清理新 tile，再 filter 本帧样本（`r_world_radiance_cache.cpp:450`）。
5. `Render_ResolveSecondaryHitsFromWorldCache` 读取 filter 后的第一跳 cell，所有者再消费完整 hit radiance。

第二跳可以复用第 1 步和第 5 步，但中间不能再次执行直接光和 cache allocation。

## 3. 总体数据流

把当前的 `Render_UpdateHashGridCache` 拆成 clear-new 和 filter 两个阶段，在所有者的直接光 pass 与最终 cache resolve 之间插入间接光阶段。

```text
Render_PrepareHashGridCache

Diffuse / Specular / Liquid 各自的第一条 ray batch
  coarse visibility trace
  screen history / special emitter resolve
  未解析 hit：直接光 NEE（排除 skydome）+ shadow ray
  直接光写入第一跳 cell 的更新缓冲

ClearNewHashGridTileCells
  新 tile 清零；已有 tile 的历史 radiance 保持不变

对每个第一跳 batch 执行一次间接光阶段
  SampleIndirectRays             每个未解析 surface hit 生成一条 cosine ray
  CoarseVisibilityTrace          第二条 ray
  ScreenResolve                  复用现有 screen / special emitter / sky miss 初解
  LocateExistingCache            查找已有 key 并刷新 timestamp，不分配、不创建 key
  ResolveFromExistingCells       复用现有 cache 读取；此时新 tile 已清零，旧 tile 尚未 filter
  AccumulateIndirect             乘第一跳 Lambertian 权重，写入第一跳结果

FilterHashGrids
  将第一跳的直接光和间接光作为一个样本并入历史

FinishDiffuse / FinishSpecular / FinishLiquid
  读取 filter 后的第一跳 cell，消费逻辑保持不变
```

间接光是一个逻辑阶段，内部仍按现有 RDG/HWRT 架构拆成采样、追踪和 resolve pass，不在 compute shader 内嵌递归 tracing。

## 4. 第一跳与第二跳的契约

### 4.1 哪些第一跳生成间接 ray

只为进入 `hit_shading_point_list` 的 surface hit 生成一条间接 ray。

屏幕历史已经提供完整 shaded radiance 的 hit 不再追加间接光。volume、Gaussian 和无效 hit 沿用现有特殊处理，不进入 Lambertian bounce。

第一跳仍使用现有 key，并继续把直接光写入自己的 cell。近距离等 `bBypass` 情况继续直接把 radiance 写入 batch，不改变现有防泄漏规则。

### 4.2 第二跳如何解析

第二跳使用独立的 `SecondaryHitRayBatch`，拥有独立的 origin、direction、state、result、radiance 和最小 hit-resolve scratch。

- count 与第一跳未解析 hit 数一致，不为额外递归保留容量。
- screen resolve 复用 `ResolveHitLightingFromScreenHistoryAndSpecialEmitter`。
- 对 screen 未解析的 surface hit，使用 hit position、反向 ray direction、hit distance 和 normal 构造与第一跳相同的查询 key。
- 查询只调用 `HashGrids_GetEntryKey` 和 `HashGrids_Find`，再复用现有 cell resolve。
- 不调用 `HashGrids_AllocateTile` 或 `HashGrids_AccumulateSamplesToCell`，不写第二跳 radiance。命中已有 tile 后调用 `HashGrids_TouchTile` 刷新 timestamp，并让它经过零新增样本的 filter 来延续传输路径寿命。
- cache miss 或近距离 bypass 且没有 screen radiance 时贡献为 0。初版不为第二跳增加直接光兜底。
- ray miss 继续通过现有 `EvaluateEnvironmentMap` 读取 skydome，因此天空可以进入第一跳的间接光样本。

screen history、现有 cache 和 skydome 是互斥的解析路径，不能把同一第二跳的多个来源相加。history 和 cache 给出的已经是第二跳表面出射的 direct + indirect radiance，因此不再乘第二跳 albedo。

`SecondaryHitResolveScratch` 的分配应拆成 hit-resolve 基础部分和 direct-lighting 扩展部分。第二跳只分配基础部分，不持有无用的 shadow-ray buffer。

现有 `FillSecondaryHitResolveParameters` 主要服务直接光采样。复用 screen resolve 时必须补齐 `PreviousDepthTexture`、`PreviousNormalTexture`、`PreviousShadedDiffuseRadianceWithoutEmission`、`ResetCache`、`NoEnvironmentLight` 和特殊 emitter 参数，不能只绑定 ray 与 cache 后就调用该入口。

## 5. Skydome 与 BRDF 权重

### 5.1 NEE 排除 skydome

只修改共用 secondary-hit 直接光采样：

```hlsl
SampleOneLightSample_RIS(..., bWithEnvironment = false, ...);
```

太阳的 `SunThroughShadowMaps` 分支、其他局部光 NEE 和 primary surface 的环境采样不变。secondary hit 的 sky 贡献由 ray miss 和新增漫反射 bounce 提供。

### 5.2 Cosine 采样权重

第一跳按 coarse albedo 和 normal 视为 Lambertian：

```text
f_r        = albedo / π
pdf(ω)     = max(dot(N, ω), 0) / π
估计权重   = f_r · dot(N, ω) / pdf(ω) = albedo
```

所以第二跳 radiance 只乘第一跳 `CM.Albedo`，不再额外乘 cosine、π 或第二跳 albedo。ray origin 继续使用现有的法线偏移，随机种子与直接光采样去相关。

screen probe 原有的 update-ray `InvPdf` 只在 probe 汇总时使用一次。specular 的 GGX weight 仍由 `ComposeSpecularIndirect` 应用一次，liquid 的 unit mirror weight 仍由 `ComposeLiquidReflection` 应用一次，Fresnel 仍留在后续 `LiquidShading`。这些权重都不进入新增 bounce。

## 6. Cache 时序与样本计数

### 6.1 为什么必须拆开 clear-new 和 filter

新分配 tile 在 clear-new 前仍可能带有旧槽位的 radiance。第二跳若在 clear-new 前调用 `HashGrids_Find`，可能读到不属于该 key 的旧值。

filter 又必须等第一跳的直接光和间接光都写完。因此顺序固定为：

```text
第一跳直接光写入 → clear-new → 第二跳只读 resolve + 第一跳间接光写入 → filter → 第一跳读取
```

第二跳读取的是已有 tile 的历史 radiance；本帧新 key 在清零后返回 0。它不会读取本帧尚未 filter 的直接光更新缓冲，也不会形成同帧递归依赖。

### 6.2 直接光与间接光属于同一个样本

同一第一跳 hit 的直接光和间接光必须合并为一个 cache sample。若分别以 `SampleCount = 1` 写入，filter 会把两项平均，而不是相加。

实现上，间接光部分以 `SampleCount = 0` 加入同一更新 cell：RGB 累加，样本数不增加。第一跳直接光 pass 已经为该 hit 写入一个样本，因此 filter 后的值是 `direct + indirect`，样本权重仍为一次路径采样。这里需要一条明确的 shader 注释和针对性数据检查。

写入位置必须沿用现有 `bBypass` 契约：

| 第一跳状态 | 间接光写入第一跳 cell | 间接光写入第一跳 batch radiance |
|---|---:|---:|
| `!bBypass` | 是，`SampleCount = 0` | 否，后续 cache read 已返回 direct + indirect |
| `bBypass` | 是，`SampleCount = 0`，供后续查询使用 | 是，因为当前 batch 跳过 cache read |

`!bBypass` 时同时写两处会把间接光计算两次。两种 bypass 状态下，只要写第一跳 cell，就都使用 count-zero 累积。

## 7. 代码组织建议

- `DiffuseIndirectLighting.hlsl`
  - 直接光 NEE 关闭 environment。
  - 新增间接 ray 采样、只读 cache locate 和间接贡献累积入口。
  - 复用现有 screen resolve、radiance packing 和 cell resolve，不复制一套屏幕重投影。
- `r_diffuse_indirect_lighting.cpp/.h`
  - 拆分 scratch 的基础部分和 direct-lighting 部分。
  - 增加共用的 `Render_ShadeSecondaryHitsWithIndirectLighting`，同时接收第一跳和第二跳 batch。
  - 新增参数结构只暴露多跳阶段所需资源，不复用 direct-light 字段保存第二跳数据。
- `r_world_radiance_cache.cpp`
  - 将 clear-new 和 filter 分成可独立调用的阶段，保留现有 tile 更新逻辑。
- `mi_renderer.cpp`
  - 按第 3 节统一编排 diffuse、specular、liquid 的间接光阶段。
- `r_specular_indirect_lighting.cpp`
  - 提供 batch 和必要 resolve 输入，不改变反射环境 miss、命中着色和 denoiser 接口。
- `HashGridCacheResources.hlsl`
  - 优先复用现有 find/read API；只有确有必要时提取只读查询辅助函数。

第二跳 batch 使用帧内临时资源，RDG 在不同所有者的阶段结束后回收。不为它增加持久 cache 状态。

### 7.1 已知近似

- coarse hit payload 和 shaded history 都不保存 emission。第二跳随机命中发光表面时不能取回其 emission；第一跳 NEE 的局部光采样不变。
- 第二跳的 diffuse screen history 与 Lambertian 近似一致，金属在该历史中可能为黑，未解时继续走现有 cache。
- 第二跳只读取 radiance，但成功查询会刷新已有 tile 的 timestamp，避免相机离开直接光区域后，仍被间接传输使用的 entry 按近场寿命过快失效。

## 8. 验证重点

按风险排序：

1. **冷启动与新 tile**：第一帧和强制 reset 后，第二跳读不到旧槽位辐射；没有 NaN、Inf 或异常高亮。
2. **样本计数**：一个第一跳 hit 的直接光与间接光相加后计为一个样本，不被平均成一半。
3. **只读第二跳**：对比间接阶段前后的 allocation 和 radiance 写入，第二跳不产生新 key 或新辐射样本；已有 tile 的 timestamp 刷新和零样本 filter 属于寿命维护。
4. **天空对照**：仅 skydome 照明时仍有合理环境光；关闭 environment 后该项为 0；局部光 NEE 和太阳阴影路径不回归。
5. **颜色渗色**：用两面不同颜色的漫反射墙和封闭/半封闭场景确认第二跳带来间接颜色，而不是简单提高天空亮度。
6. **反射路径**：specular 和 liquid 的原始 Fresnel、环境 miss 和命中权重不变，新增的仅是 hit 的漫反射间接光。
7. **screen 命中去重**：屏幕历史已完整解析的第一跳不追加间接光。
8. **性能**：分别记录采样、coarse trace、screen resolve 和 cache resolve 的 GPU 时间，以及整帧 p50、p99、1% low 和最慢帧。重点检查多个 batch 同帧更新时的集中开销，不用平均值掩盖慢帧。

调试导出至少覆盖第二跳 ray 数、screen/cache/sky 各自解析数量和第二跳 radiance。实机场景使用一次性世界，不修改正式存档。

## 9. 实施顺序

1. 拆 clear-new / filter，并保持现有多跳关闭时的数据流等价。
2. 关闭 secondary-hit NEE 的 environment，确认天空 miss 路径不变。
3. 拆 scratch，接入只读第二跳 batch 和间接光阶段。
4. 加入 Lambertian 权重及单样本累积，检查冷启动和计数。
5. 接入 specular 与 liquid，最后做性能与画面检查。

## 10 实施与验证记录（2026-12-09）

实现已按上述顺序落地，第二跳使用纯 `VisibilityTraceType::kCoarse`。`macromc_app` 和 `3d_viewer` 的 RelWithDebInfo 构建均通过，启动阶段的 shader 编译与 reflection 检查通过。

有效导出使用 `water_bug` 机位，只启用 diffuse batch 以隔离第二跳路径：

- `DiffuseIndirectHitRayCount = 170453`。
- `DiffuseIndirectHitCacheResolveCount = 44098`。
- 142,611 个有效第二跳槽位的 radiance 非零。
- Hash Grid active tiles 为 60,437，update tiles 为 24,683。

specular 在 `3d_viewer` 的 `light_room` 场景中另做有效导出：`SpecularIndirectHitRayCount = 66`，其中 41 条进入只读 cache resolve，47 个槽位的 radiance 非零。MacroMC `water_bug` 的默认粗糙度没有产生 specular ray，那次零计数不作为功能证据。

liquid 使用 `water_bug`：`LiquidIndirectHitRayCount = 1868`，其中 992 条进入只读 cache resolve，1,113 个槽位的 radiance 非零。

三种 batch 的导出均没有非有限像素或应用错误。验证层仍只有启动时已有的 10 条 `VUID-VkRayTracingPipelineCreateInfoKHR` 错误和 20 条警告。独立静态审查未发现第二跳容量、RDG 依赖、key 宏、`bBypass`、count-zero 累积或反射权重方面的正确性问题。

早期默认机位的 cache 计数为 0，没有覆盖有效路径，不作为功能证据。本轮没有测量帧时间分布或完成画面 A/B，不能据此声明性能与视觉验收完成。退出时仍出现既有间歇性挂起，测试进程已由脚本清理。

后续寿命修正：`LocateIndirectUpdateRayHitsInWorldCache` 在成功找到已有 tile 后刷新 timestamp。该操作只为仍在使用的间接传输路径续命；零新增样本的 filter 保持原 radiance，不引入新 key 或第二跳辐射写入。

# 太阳阴影贴图与直接光改造计划

> 本文记录 MacroMC 太阳直接光从 RIS（Resampled Importance Sampling）切换到近场 RT Shadow 与光空间 clipmap 的设计。
> 2026-11-28 已按当前实现和最新约束重新审计。单套 `Texture2DArray`、逐层拍摄矩阵、共享 GPU culling、128 m 近场 RT 和无 RIS 运行回退是实施前提。
> 通用 DrawRegistry 与 History HiZ 的既有约束和验收记录见 [GENERAL_CULLING_PLAN.md](GENERAL_CULLING_PLAN.md)。

## 1. 已确定的边界

### 1.1 阴影结构

- 使用一套光空间 clipmap。每层 2048×2048，最细层 L0 覆盖 128×128 m，即 1/16 m/texel。
- 层级逐级放大两倍。L0–L10 共 11 层时，L10 覆盖宽度为 131072 m，即相机周围约 64 km 半径。
- 所有层存放在同一个 D32 `Texture2DArray` 中，array layer 与 clipmap level 一一对应。shader 通过动态 level 索引采样，不为每层建立独立纹理或 SRV。
- 深度图基础占用约 176 MiB。相机、几何和太阳方向更新均不建立第二套完整 array。
- 每层独立保存拍摄时的相机矩阵、深度范围、更新状态和几何版本。
- 各层采用整层重建和 interleaved 滚动更新。环形滚动、条带清除和 texel 复用暂不做。

### 1.2 光照路径

- 近场 128 m 以内使用独立的二值 RT Shadow pass，远处使用 clipmap 中的有界光方向 march。
- RT Shadow 拥有自己的光线、状态和输出缓冲，不经过 DI 的 ray allocator 或状态缓冲。
- 本轮不保留 transmittance 语义，可以假设场景中不存在 VolumeGrid。opaque 和 cutout 按二值遮挡处理。
- 太阳直接光不使用 PCSS，也不在运行中回退 RIS。太阳变化、层级更新和更新失败都不触发 RIS 路径。
- 地面太阳辐照度和太阳圆盘角半径使用 unified 的当前光照参数，不随阴影层或阴影帧保存。阴影层更新滞后时，光照参数无需跟随回退。
- 本轮替换现有表面 diffuse direct lighting 中的太阳候选，不新增独立的太阳 specular direct 路径。
- GI、Volume Grid direct lighting 和其他体积光照保持现有路径，之后逐步接入。本轮渲染验收不考虑 VolumeGrid。
- RT hit point 等着色点以后可以使用单点采样和 bias jitter，质量要求低于主视角直接光。
- 云阴影、月亮阴影、完整日夜更替和远场高度场步进暂不做。

### 1.3 流送和几何覆盖

- 阴影计算不改变 resident 集合、TargetPlan 或 LFC 请求原因。
- 阴影只消费当前光栅集合能够提供的几何。超出当前 caster 覆盖的山体不产生阴影，这是已接受的质量边界。
- 不为阴影增加独立的流送请求、LOD 切割或生成任务。
- RT 使用现有 GPU GigaVoxel 和 PTLAS，map 使用 DrawRegistry 中同一套 raster caster 数据。

### 1.4 调试范围

- 本轮渲染调试和验收限制在原点 5 km 以内。
- 原点约 10 km 以外的既有精度和几何接缝问题另案处理。

## 2. 当前代码契约和实施缺口

### 2.1 直接光和 GI 的太阳采样是分开的

`mi/renderer/shaders/DirectLighting.hlsl` 的 `SpawnLightSamples` 负责表面直接光 RIS；`DiffuseIndirectLighting.hlsl` 的 `SampleLightRaysForUpdateRayHits` 负责 GI 命中点的另一次 RIS。

切换时只修改表面直接光采样的 `bWithDirectional`，不能修改全局 `DirectionalLightEnabled()`，否则 GI 和体积光照会一起改变。

现有 `LightingComposition.hlsl` 会乘 DiffuseBRDF。太阳直接光 pass 对太阳圆盘样本计算：

```text
unified_sun_irradiance / N × Σ saturate(dot(normal, sun_direction_i)) × sun_visibility_i
```

这里不乘 albedo，也不额外乘太阳立体角。基础 RIS pass 负责其他光源并清除输出一次，太阳 pass 随后累加到现有 `DiffuseDirectLightingTexture`，继续交给现有 diffuse denoiser 和 composition。

### 2.2 近场复用二值 RT Shadow 基础

`Render_HardwareShadowRayTracing` 和 `TraceShadowRays.hlsl` 已支持 StaticMesh、GigaVoxel、cutout any-hit、可选世界坐标 origin、TMax 和间接光线列表。

本轮可以假设不存在 VolumeGrid，因此近场直接复用这套二值命中能力。新旧 pass 的 buffer 所有权需要分开，不能复用 DI 的计数器和状态存储。

### 2.3 旧阴影图不能直接扩展

`r_shadow_map.cpp` 当前只有 StaticMesh、单张 1024² 阴影图和 moments 输出，没有接入 GigaVoxel 的直接光采样。

旧路径使用 `glm::orthoRH_ZO`、`kLess` 和清除值 1，实际是普通深度；其中 reversed-Z 注释不能作为新实现依据。新 clipmap 统一使用主光栅的 reversed-Z 约定。

旧 `DirectionalLightForShadowMap` 的 `lookAt + up=(0,1,0)` 构造也不能直接复用，太阳接近天顶时需要稳定的光空间基向量。

### 2.4 共享 culling 需要先完成视图泛化

当前适配器已经给 GigaVoxel 和 StaticMesh item 标记 `kShadowDepth` 候选位，但只创建 `kMainRaster` variant、range 和 batch。

`Render_CullDrawBatch` 仍直接读取 `main_cull_view_` 和主相机 `ViewCommonShaderParameters`。在阴影实施前必须改成显式 `CullView` 输入，使主相机和每个阴影层级执行同一套 GPU culling 与 sparse command emit。

CPU `CullDrawItemsCPU` 继续作为参考实现和验收工具，不作为阴影的运行回退路径。若当前 GPU culling 无法支持独立正交视图，先升级 culling，不在阴影中另写一套遍历和绘制逻辑。

## 3. 单套 array 和逐层版本

### 3.1 数据结构

```text
SunShadowClipmap
    Texture2DArray depth_array[11]
    levels[11]

SunShadowLevel
    拍摄时 world_to_view、world_to_ndc_reversed_z
    拍摄时相机位置、方向、up、fov、宽高比、near/far
    光空间原点、局部深度范围、texel 世界尺寸
    拍摄时太阳方向版本
    build_geometry_revision、update_serial
    dirty/building/ready/failed
    更新耗时、draw 数、三角形数和距上次更新的帧数
```

这些状态全部按值持久化，不能保存指向当前帧 `ViewCommonShaderParameters` 的指针。

矩阵中已经包含该层拍摄时的太阳方向和光空间基向量。地面辐照度、颜色、强度和圆盘角半径不进入 `SunShadowLevel`，采样时读取 unified 的当前光照参数。

shader 使用统一的一组参数：

```text
Texture2DArray SunShadowDepthArray
StructuredBuffer<SunShadowLevelShaderParameters> SunShadowLevels
```

`SunShadowLevels[level]` 与该层深度内容具有相同的 `update_serial`。录制层更新和后续采样时，矩阵与深度必须作为同一个版本发布。

### 3.2 同方向更新

- 每次只在一个 array layer 上执行完整清除和绘制。
- RDG 建立整层写入与后续整组采样之间的依赖。无需为该层建立第二份深度纹理。
- 更新成功后，同时发布该层的新矩阵、深度范围、版本和深度内容。
- 更新在录制前失败或超过预算时跳过本次写入，继续读取该层旧矩阵和旧深度。
- 未更新层不受其他层写入影响，继续按自己的拍摄矩阵参与查询。

### 3.3 太阳方向变化

太阳方向变化只使各层分别变脏，不建立 `pending_sun_frame`，也不设置整套帧的 ready 门槛。

- 已重建层使用新方向的拍摄矩阵。
- 尚未重建层继续使用旧方向的拍摄矩阵和旧深度。
- 每次查询进入某一层时，都使用该层自己的矩阵变换接收点、采样方向并解释深度，不能用当前帧矩阵替换。
- 不同层可以处于不同太阳版本。由此产生的局部或远近距离阴影更新延迟是可接受行为。
- 层级更新完成后立即生效，不等待其他层，因此 interleaved 更新不会额外增加太阳延迟。

首次创建 clipmap 时，先为全部层建立有效初始矩阵并清除各自深度，再启用新太阳直接光路径。运行期间不存在以 RIS 处理未就绪层、太阳变化或更新失败的状态。

### 3.4 滚动调度

- 相机平移只有在某层的吸附原点、覆盖范围或深度范围实际改变时才使该层变脏。
- 太阳方向变化使全部层分别变脏，各层仍按调度独立发布。
- 首版没有逐 item 变化日志时，caster 的新增、删除、transform、几何或 cutout 材质变化可以保守地使全部层变脏。
- 近层可以有更高优先级，轮转游标和最大等待帧数共同保证粗层不会长期饥饿。
- 每层重建在录制前检查 command、index 和三角形预算。超预算时保留旧版本，不提交部分层级。
- 空层只清除并发布有效矩阵，不创建空 indirect draw。

## 4. 共享 DrawRegistry 和 GPU culling

### 4.1 先泛化当前 CullView 实现

阴影接入前完成以下改造，并用主光栅回归验证：

- `Render_CullDrawBatch` 显式接收持久 `CullView`、当前输出和相关资源，不读取 `main_cull_view_`。
- 当前视锥矩阵来自 `CullViewState.world_to_ndc_reversed_z`，不来自主相机 `View.Camera`。
- History 输入也来自同一个 `CullView`，主视图和阴影视图互不覆盖。
- item/range mirror 继续在 cull 前有序上传，command 和 binding payload 先清零。
- 输出容量使用逻辑 buffer 大小，索引、item id、instance count 和 FirstInstance 校验保持有效。
- 主光栅与各阴影层级共享同一个 culling shader、容量检查和 indirect command 发射实现。

History HiZ 的年龄按 `CullView` 自己的 `raster_serial` 计算。该序号只在视图实际执行一次光栅时递增，主视图的全局 `frame_index` 不参与比较。阴影层级采用任意 interleaved 更新模式和频率时，未光栅的视图不会让 History 仅因时间经过而失效；两次光栅之间才增加一岁。稀疏视图的历史有效位仍在同一个 `CullView` 抽象中处理。

### 4.2 补齐 shadow variant 和 batch

- GigaVoxel 和 StaticMesh 共用现有 `DrawItem`、item id、world bounds 和 transform/revision。
- 每个可投影 item 增加 `kShadowDepth` variant。shadow range 与 main range 属于不同 batch，但引用相同几何跨度和实例身份。
- 适配器在几何、transform、可见性或材质 revision 变化时同步更新 main 和 shadow 数据，旧异步上传不能覆盖新 generation。
- opaque、cutout、双面和几何堆资源变化使用明确的 shadow batch key。
- 阴影绘制使用与主光栅相同的 registry 更新结果，不重新遍历 LOD 树，不建立另一套 slot 或命令生成机制。
- 本轮不引入紧凑可见 id 列表、GPU draw count、mesh shader 或动态 instancing。

## 5. 光空间 march 与近远分段

### 5.1 每层使用自己的拍摄矩阵

对公共接收点 `P` 和 unified 当前太阳圆盘样本方向 `L`，保持世界空间光线连续：

```text
P(t) = P + t × L
Q(t) = WorldToLightNDC_level(P(t))
D(t) = SunShadowDepthArray[Q.xy, level]
```

进入某一层后，接收点、方向和深度解释全部使用 `SunShadowLevels[level]` 的拍摄矩阵。太阳变化后，旧层因此表现为旧矩阵对应的阴影延迟，而不是读取一份用当前矩阵错误解释的旧深度。

沿光线的 XY 投影遍历 texel，在 texel 进入和离开位置比较光线深度与 `D`，检测光线穿过深度面的过程，必要时在 texel 内做少量 refine。单次深度比较不能替代穿越判断。

层级接续保留世界空间 `t`、位置和方向。由于相邻层可能具有不同太阳版本，每次进入新层都重新通过该层矩阵计算光空间坐标，不复用上一层归一化深度。

### 5.2 深度约定

- 新层级统一使用 reversed-Z：近平面为 1，远平面为 0，深度清除为 0，深度比较使用 `kGreater`。
- 光空间 forward 沿太阳光行进方向，受光点指向太阳的方向为 `-forward`。
- 每层光空间 near/far 保守覆盖该层 caster 和接收光线区间，与主相机 near/far 无关。
- CPU 用 double 计算 texel 吸附、局部原点和矩阵，再转换为 shader 参数。
- bias 按层级 texel 尺寸、入射角和 LOD 误差缩放。
- cutout 使用共享的 alpha cutoff 和双面规则，旧 `ShadowMap.hlsl` 的固定 0.5 阈值不能直接复用。

### 5.3 有界 march

- 每层 march 具有明确的步数和距离上限，并记录实际步数与超限数。
- 超过步数预算时使用当前或更粗层的单点查询作为带标记的近似，不能无记录地当成完全受光。
- 超出声明的最大阴影距离才按无遮挡处理。
- 层级更新失败时继续使用该层旧版本，不改变样本预算，也不回退 RIS。
- 初版不实现完整深度 HiZ 遍历。是否增加 min/max mip 或其他加速结构由测量决定。

### 5.4 128 m RT 与 map 分段

对同一个太阳圆盘样本：

```text
V_i = RT_Visible[0, 128m)
    × ShadowMap_March[128m, max_shadow_distance]
```

- RT 只处理 128 m 以内的精细接触和二值 cutout 遮挡。
- map 从 128 m 开始处理远处遮蔽。
- 两段共享未偏移接收点、样本方向、随机种子和公共世界空间 ray origin。
- 区间边界只由一个阶段负责，避免同一穿越被重复计算。
- map 各层可能使用不同太阳版本的拍摄矩阵，这是已接受的逐层更新延迟。
- RT hit point 等其他着色点以后可以复用单点查询接口。

正确性对照使用同一独立 RT pass 做全距离、高样本、同圆盘方向的二值 tracing，并关闭 map。该对照只用于调试和验收，不是运行回退路径。

## 6. 直接光切换

新太阳直接光路径启用后：

1. 基础直接光 RIS 保留环境和其他光源，但排除太阳候选。
2. 独立太阳 pass 按 unified 当前光照参数生成圆盘样本。
3. 每个样本组合 128 m 内 RT visibility 和远段 array march visibility。
4. 太阳贡献累加到现有 diffuse direct lighting 纹理，再进入原有降噪和 composition。
5. GI 和体积光照继续使用原有方向光采样。

以下情况均不触发 RIS 回退：

- 太阳方向改变。
- 各层太阳版本不同。
- 某层等待更新或本次更新失败。
- 首套 array 初始化后的正常滚动更新。

开发用的全 RT 对照和模式开关只用于 A/B 验收，不参与上述运行状态判断。

## 7. 分阶段实施和验收

### 阶段 0：泛化共享 GPU culling

- 将 `Render_CullDrawBatch` 改为显式 `CullView` 输入，移除对主相机和 `main_cull_view_` 的隐式依赖。
- 验证同一 shader 对透视主视图和独立正交视图生成各自命令。
- 保持 item/range 上传顺序、清零、逻辑容量和间接工作量检查。
- CPU 只做参考对照。

验收：主光栅既有 compute-only 和真实 indirect draw 回归通过；正交视图与主视图使用同一实现，输出和 History 不互相覆盖。

### 阶段 1：单套 array 和阴影深度生成

- 建立单个 11 层 D32 `Texture2DArray` 和逐层持久参数。
- 补齐 GigaVoxel/StaticMesh shadow variant、batch 和共享 GPU culling 输出。
- 为全部层建立有效初始矩阵并清除深度，再实现逐层整层绘制。
- 验证 reversed-Z、光空间深度范围和视锥外 caster。

验收：任意 array layer 都能独立导出；平面、单体遮挡、悬挑和视锥外 caster 深度正确；不存在第二套深度 array 或独立阴影遍历。

### 阶段 2：逐层矩阵的有界 march

- 实现 `Texture2DArray` 动态层级采样和单层查询。
- 实现层级接续、穿越 refine、步数限制和超限计数。
- 让不同层使用不同拍摄矩阵和太阳版本进行查询。
- 使用全距离高样本 RT 对照，不使用 TAA 掩盖错误。

验收：遮挡边界、接触区域、掠过深度面的光线和层级接缝没有系统性误判；旧层不会被当前矩阵错误解释。

### 阶段 3：128 m 独立 RT Shadow 和分段

- 建立独立光线、状态和输出 buffer，复用二值 RT Shadow。
- 实现 `[0,128m)` 与 `[128m,max)` 分段及边界归属。
- 固定统一样本方向和随机种子。

验收：近处细节与 RT 对照一致，128 m 过渡没有重复遮挡或漏光，RT 光线容量和 indirect trace 都有硬上限。

### 阶段 4：interleaved 滚动更新

- 实现逐层脏标记、公平调度和矩阵/深度同版本发布。
- 验证相机移动、几何变化和太阳方向变化。
- 记录每层太阳版本、几何版本、更新序号和距上次更新帧数。

验收：新层完成后立即生效，不等待其他层；太阳变化时各层按自己的拍摄矩阵采样，延迟随逐层更新消失，没有整套帧阻塞。

### 阶段 5：正式切换 diffuse direct 太阳路径

- 表面直接光 RIS 排除太阳，独立太阳 pass 累加。
- 接入 unified 当前辐照度和圆盘角半径。
- 保持 GI、Volume Grid direct lighting 和其他体积光照原路径。

验收：没有重复或遗漏太阳贡献；太阳变化、逐层更新和更新失败均不进入 RIS；同机位全 RT 对照达到约定的图像误差范围。

### 阶段 6：按测量优化

- 控制流送集合后比较每层 culling、光栅、march 和 RT 成本。
- 根据 march 步数和超限数决定深度加速结构。
- 根据稀疏视图更新特性决定是否在同一 CullView 抽象中启用阴影 History HiZ。

验收：性能报告包含真实可见数、逐层更新成本和光线容量，不只报告 active range 上限。

## 8. 验证场景和工具

优先在原点 5 km 内搭建和选择场景：

- 平面上的单根柱子，检查硬阴影和太阳圆盘半影。
- 悬挑、屋檐和洞穴入口，检查深度面穿越、自遮挡和掠射光线。
- 树叶等 cutout 方块，检查共享 cutoff、双面和 RT/map 一致性。
- 视锥外但仍在现有 caster 集合内的遮挡物。
- 层级边界、吸附原点变化和相机连续移动。
- 太阳方向变化时，细层先更新、粗层后更新的中间状态。
- 流送中的节点出现、替换和删除。
- 异常 counter、超容量 ray list 和超预算层级，检查旧版本保留及空命令输出。

使用同一独立 RT pass 的全距离高样本结果作为正确性对照，固定随机种子并关闭 TAA。使用 `pymi` 做 shader reload、固定帧推进和 RDG 资源导出。

性能记录至少包括 GPU 分段、渲染线程耗时、每层重建成本、draw 数、三角形数、march 步数、超限数、RT 光线容量和 overflow。显存报告只包含一套深度 array 及明确的辅助结构。

本轮优先使用可重复 smoke 和导出数据。GPU 验收先跑 compute-only 和小场景，再开启真实 indirect draw，不能通过修改系统 TDR 超时掩盖问题。

## 9. 暂不展开的事项

- 第二套完整阴影 array 或整套太阳帧交换。
- 太阳直接光的 RIS 运行回退。
- VolumeGrid 和 transmittance 阴影语义。
- 第二套阴影专用 culling 或 CPU culling 运行回退。
- 紧凑 command、GPU count、mesh shader 和动态 instancing。
- 云阴影、月亮阴影和完整日夜更替。
- GI、体积光照和 RT hit point 的正式接入。
- 新旧太阳方向的整套帧混合。
- 环形滚动、条带清除和 texel 复用。
- 原点 10 km 以外的既有精度和几何接缝问题。
- 远场超出当前 raster caster 集合的阴影支持。

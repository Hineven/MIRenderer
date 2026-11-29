# 通用 DrawRegistry 与 History HiZ Culling 实现计划

> 本文是太阳阴影贴图改造的前置工作计划，目标是在 renderer 层建立跨 GigaVoxel、StaticMesh 和未来 instance 的通用绘制数据与剔除机制。
> 2026-11-28：阶段 0 到 4 的主体实现已经落地，部分动态更新和时序回归仍待补。当前状态、实测结果和未解决问题见第 11 节。
> 2026-11-29：DrawBatch 前道分类、逐类紧凑 command 和 GPU count 已接入主光栅与太阳阴影；culling 前 draw/range 生产仍保留 O(N) 扫描。
>
> 本文中的「节点」是可以独立剔除的逻辑绘制单元。GigaVoxel 的一个 Exact Chunk 或一个 LFC LOD Node 都是节点，subchunk 是节点内部的 DrawRange，不强制成为独立节点。

## 1. 目标与范围

### 1.1 目标

- 消除稳态下每帧遍历全部 LOD node、StaticMeshInstance 和 subchunk 来重建 draw command 的路径。
- 让主光栅、阴影层级和未来其他 raster pass 共用同一份几何绘制数据。
- 用统一的 `CullView` 描述视图，并让它跨帧保存历史 HiZ 及其视图状态。
- 使用 History HiZ 做保守的历史遮挡剔除，支持相机移动、LOD 替换、流送和删除。
- 保持现有 GigaVoxel 的 LOD 选择、fallback、resident 和 TargetPlan 语义不变。
- 保留现有 StaticMesh、GigaVoxel 的 visibility payload 和 RT 编码，不用 DrawItem 编号替换它们。

### 1.2 本阶段不做

- 不做历史可见列表、可见性缓存或只根据上一帧可见集生成候选。
- 不做 mesh shader、Nanite 式 cluster 系统或完整 GPUScene 替换。
- 不做 culling 前 draw/range 生产的 incremental 维护；当前保留现有 O(N) 扫描。
- 不实现太阳阴影贴图本身，但要用一个额外的正交 CullView 验证接口可以支撑它。
- 不改变 LOD 选择、流送请求、resident 集合或 TargetPlan。
- 不把 StaticMesh 和 GigaVoxel 的顶点格式、材质表或 shader header 强行统一。

## 2. 现有代码和接入点

当前 `Render_PrepareGigaVoxel` 每帧遍历 `ForEachRasterChunk`，为每个非空 subchunk 创建 `RHIDrawIndexedIndirectCommand` 和 `GigaVoxelDrawHeader`，再上传完整命令和 header buffer。

当前 `Render_PrepareStaticMeshes` 每帧遍历可见 StaticMeshInstance 的 geometry/material 组合，按 vertex/index buffer 和 cull mode 排序后上传完整命令。

这两条路径都改成：

```text
几何内容或 LOD 选择变化
    -> DrawRegistry 增量更新
    -> 当前 CullView 做通用 culling
    -> 各 DrawBatch 生成自己的 command 输出
    -> 现有 VS/PS 使用稳定的 binding 数据
```

现有 `Render_ComputeHiZBuffer` 在主光栅之后生成 `hzb_` 和 `or_flags_`。其中 `hzb_` 保存最近深度，继续供 SSRT 使用；通用 History HiZ 使用同一组 pass 生成的独立 `far_hzb_`，保存最远深度，供保守的完全遮挡判定使用。

现有 LFC resolve 使用的 CPU `RasterDepthBoundsSnapshot` 和 `IsGigaVoxelLFCAABBFullyOccluded` 暂时保留。它是 LOD resolve 的专用路径，不与通用 DrawRegistry culling 合并为另一套并行机制。通用 culling 的 AABB HiZ 测试要和它做结果对照。

## 3. 核心数据模型

### 3.1 DrawItem：逻辑绘制节点

`DrawItem` 是一个可以独立剔除的逻辑节点，不等同于一条 Vulkan draw。

```text
DrawItem
    item_id                 全局稳定编号
    source_type             StaticMesh、GigaVoxel、未来类型
    instance_id             现有 RenderableIndex 或未来实例句柄
    logical_node_id         适配器定义的逻辑节点身份
    bounds                  用于 culling 的局部或世界包围盒
    transform_id            变换数据引用
    source_revision
    generation
    active
    candidate_pass_mask
    parent_item / child_links  可选的层级关系
    lod_level                可选的层级信息
    DrawVariant 引用
```

GigaVoxel 的映射：

- Exact Chunk：逻辑身份为 `ChunkCoord + representation`。
- LFC Node：逻辑身份为 `GigaVoxelLFCNodeKey`。
- 当前 `GigaVoxelChunkId` 是 payload 句柄，不单独作为逻辑身份，因为设备槽位可能复用。
- LOD Node 可以同时有子节点和自己的 fallback DrawRange，父子互斥由 GigaVoxel 适配器处理。

StaticMesh 的映射：

- 一个 StaticMeshInstance 或其中一个 geometry group 可以是一个 DrawItem。
- 具体 geometry/material 组合放在 DrawRange 中。
- instance 变换和 geometry 的局部包围盒分开保存，便于同一个 mesh 被多个 instance 使用。

### 3.2 DrawRange：节点内部的几何范围

```text
DrawRange
    range_id / generation
    所属 item_id
    batch_id
    binding_id
    base_draw_command
    可选的局部包围盒
    active / tombstone
```

- GigaVoxel 的一个 subchunk 对应一个 DrawRange。
- StaticMesh 的一个 geometry/material 组合对应一个 DrawRange。
- 删除 subchunk 只使对应 range 失效，不影响同一个 LOD Node 的其他 range。
- 删除整个 LOD Node 时，节点及其全部 range 一起退出后续 pass。

### 3.3 DrawVariant：pass 对节点的解释

```text
DrawVariant
    item_id
    pass_family          主光栅、阴影深度、未来其他类别
    DrawRange 引用或范围
    batch 映射
```

阴影的多个层级共用同一个 shadow variant，不按层级复制静态数据。不同层级只是不同的 CullView。

### 3.4 DrawBatch：资源和 pipeline 的边界

```text
DrawBatch
    graphics pipeline / shader permutation
    vertex/index buffer 绑定
    cull mode
    稳定的 shader binding 表
    本 batch 的 command 输出和容量
```

示例：

- GigaVoxel opaque：全局 geometry heap、opaque pipeline、GigaVoxel header。
- GigaVoxel masked：全局 geometry heap、masked pipeline、atlas 和材质表。
- StaticMesh：某个 vertex/index buffer 组合、材质布局和 cull mode。

通用 culling 不需要知道这些差异，只输出 item_id。命令发射阶段根据 DrawVariant 把可见 item 的 range 写入对应 batch。

## 4. 编号、shader 兼容和资源生命周期

### 4.1 两类编号分离

```text
item_id       全局 DrawRegistry 中的稳定剔除编号
binding_id    某个 DrawBatch 内稳定的 shader 数据编号
first_instance = binding_id
```

- culling 只使用 item_id。
- `first_instance` 使用 batch 内的 binding_id。
- StaticMesh 继续读取自己的 renderable/descriptor 表。
- GigaVoxel 继续读取自己的 chunk/subchunk 表。
- 现有 visibility buffer 的 `RenderableIndex + RenderableType + payload` 不变。
- RT 的 `InstanceCustomIndex` 不变。

命令紧凑化只重排 command，不移动 binding table 中的记录，也不要求所有类型使用统一 shader header。

### 4.2 资源引用

DrawRegistry 和 DrawBatch 必须显式管理：

- vertex/index buffer 的有效范围。
- GigaVoxel geometry range 和 chunk header keeper。
- StaticMesh device geometry 和材质资源。
- 持久 shader binding table。
- 旧 buffer 和旧 slot 的延迟释放。

GigaVoxel 全局 heap 扩容时，如果 element offset 不变，只更新 batch 的 buffer 绑定。StaticMesh 的 buffer 变化可能使对应 batch 失效并重新建立。

所有 GPU 数据更新在 render thread 通过现有上传和 RDG 机制完成。worker 只产生网格和 CPU 侧变更记录。

### 4.3 slot 分配和回收

复用 `ExtendableSlotAllocator` 的编号分配思路，必要时使用 `TDelayedReleaseKeeper` 延迟回收：

- item_id 由全局 allocator 分配。
- binding_id 由 batch 内 allocator 分配。
- 删除时先标记 inactive/tombstone，旧帧不再使用后才能复用。
- 新的逻辑内容可以使用新 item_id，避免旧异步结果覆盖新内容。
- slot 的压缩是低频维护，不在删除路径上即时搬移其他节点。

## 5. DrawRegistry 增量更新

### 5.1 更新来源

GigaVoxel 适配器处理：

- `PublishDevicePayload` 后的新节点或新 payload。
- subchunk 更新和整个 chunk 替换。
- `RetireDevicePayload`、`RemoveChunk` 和 LFC 对应路径。
- LFC published selection 变化导致的 candidate 状态变化。

StaticMesh 适配器处理：

- renderable 添加、删除和可见性变化。
- geometry/material 变化。
- transform、bounds 和 device buffer 变化。
- mesh 内容或 pipeline 布局变化。

第一版 candidate 集合以当前实际绘制集合为准，保证行为可对照。未来如果把更多 CPU frustum 工作迁移到 GPU，再单独扩大 candidate，不改变 LOD 和流送语义。

### 5.2 更新形式

使用增量记录：

```text
AddItem / RemoveItem
UpdateBounds / UpdateTransform
UpdateGeometryRange / UpdateMaterial
AddVariant / RemoveVariant
```

不允许用每帧全量遍历代替这些更新。调试模式可以提供全量重建和 CPU/GPU 结果校验，但它不是正常帧路径。

节点内容替换需要检查 source revision 和 generation，旧异步上传不能复活已经删除的 item 或 range。

## 6. 持久 CullView 与 History HiZ

### 6.1 CullView 的职责

`CullView` 是一个跨帧存在的逻辑视图对象，不是一次性参数包：

```text
CullView
    view_id / view_kind
    current_view_state
    previous_view_state
    view_revision / raster_serial
    HistoryHiZ 及其视图状态
    history_validity
```

主相机的 CullView 由 RendererView 持有。每个阴影层级有自己的 CullView，并和对应 `SunShadowClipmap` 层级状态关联。

`raster_serial` 是该视图的光栅序号，只在实际执行此视图的一次光栅时递增。主视图通常每个全局帧递增一次，阴影视图仅在本层参与 interleaved 光栅更新时递增。全局 `frame_index` 只用于诊断和跨系统对齐，不参与 History 年龄计算。

一个 CullView 可以服务多个 pass_family。不同 pass 的 DrawVariant 和 DrawBatch 在 culling 之后分别生成。

### 6.2 History HiZ 数据

每份 History HiZ 包含：

```text
HistoryHiZ
    hiz_texture                 最近深度，保留给既有用途
    far_hiz_texture             最远深度，用于完全遮挡判定
    or_flags_texture
    camera_state / world_to_ndc_reversed_z
    viewport / film_dimensions
    raster_serial / view_revision
    valid
```

- 深度来源沿用当前 `hzb_`、`far_hzb_` 和 `or_flags_`，遮挡测试读取 `far_hzb_`。
- 当前帧主光栅完成后，由 `Render_ComputeHiZBuffer` 生成新的 HiZ。
- 该视图一次光栅完成后，将这份 HiZ 的持久引用、拍摄时的视图状态和当前 `raster_serial` 保存到历史槽。
- 下一次该视图光栅的 culling 读取历史槽，本次光栅继续生成新的 HiZ。主视图的两次光栅通常相邻，阴影视图的两次光栅可以间隔任意数量的全局帧。
- `max_history_raster_age` 比较当前与历史 `raster_serial` 的差值。视图未光栅时 History 不会因主视图前进而老化。
- 历史资源使用持久 RDG 引用和 `SetExport` 或等价的 RHI 持久资源路径，不能保存一个已经失效的当帧指针。
- 历史深度只读，不能在生成它的同一次光栅中同时作为当前 culling 的历史输入。

### 6.3 History HiZ 的保守测试

通用测试步骤：

1. 对 DrawItem 做当前视锥测试，未通过的剔除。
2. 如果 History HiZ 不可用，保留通过视锥测试的 item。
3. 将 item 的 AABB 投影到历史视图，计算屏幕包围盒和深度范围。
4. 按包围盒大小选择 HiZ mip，读取深度和 `or_flags_`。
5. 只有整个测试区域都能被历史深度明确遮住，且 flags 允许时，才标记为 occluded。
6. 任何一个角点、texel 或 flag 无法确定，都按未遮挡处理，保留 item。

第一版不把历史可见列表当作候选来源，也不把历史不可见状态当成永久剔除依据。History HiZ 只用于当前候选集合中的额外遮挡测试。

### 6.4 历史兼容和失效

以下情况使 History HiZ 在当前帧失效或退回仅视锥剔除：

- 相机切镜、传送或大幅运动。
- 投影、FOV、viewport、near/far 或深度约定改变。
- 世界原点或坐标参考系改变。
- 历史纹理尺寸、格式或相机状态不匹配。
- 历史数据尚未生成或已超过允许的光栅年龄。

相机静止或满足兼容条件时，优先使用历史测试。相机重投影可以作为后续优化，但必须先通过运动和 disocclusion 场景验证，不能在第一版中用不可靠的历史结果替换保守保留。

DrawItem 的 bounds、transform 或 generation 改变时，更新当前帧的 culling 输入。几何变化不使整帧 History 失效；History 是否可用只由视图和历史资源状态决定。短暂假剔除可以在后续帧收敛，优先避免流送和 LOD 变化引起整帧退回视锥剔除。HiZ 纹理本身的失效条件不变。

## 7. 通用 culling 和命令输出

### 7.1 前道分类与紧凑输出

`DrawBatch` 是完整绘制配置的类别边界，包含 source/pass family、pipeline key、graphics pipeline、vertex/index buffer、cull mode 和 binding stride。`DrawRegistry` 在 batch 创建、资源更新和删除时维护 `ordered_batch_ids_`，prepare 只线性消费，不再按这些字段执行每帧 `std::sort`。uber-buffer 指针变化只调整类别索引，不迁移 ranges 或 binding table。

每个 batch 的 command 容量仍取本 batch 的 sparse range 数。culling 在同一个 compute dispatch 内完成可见性判定和 wave compaction：

```text
for each batch in ordered_batch_ids:
    clear batch.visible_count

    for each range in batch:
        valid = range_active
             && item_active
             && current_frustum_visible(item)
             && !fully_occluded_by_history(item)

    for each wave:
        wave_base = atomic_add(batch.visible_count, wave_visible_count)
        visible lane writes command to wave_base + wave_prefix
        command.first_instance = output_first_instance + range.binding_id

    drawIndexedIndirectCount(batch.commands, batch.visible_count,
                             max_count = batch.range_capacity)
```

类别之间保持 `ordered_batch_ids_` 的顺序，类别内部不保证原顺序。无效或 tombstone range 不写入紧凑列表，command buffer 未消费的槽位也不需要清零。

### 7.2 容量、binding 和 RHI 契约

可见命令数不会超过输入 range 数，而输入 range 数就是输出容量上界，因此这条路径不需要扩容、GPU 读回或溢出回退。count buffer 在每次 culling 前通过 tracked RDG clear 清零，cull dispatch 写 count，graphics pass 同时将 commands 和 count 标记为 indirect read。

紧凑化只改变 command 的存放位置。`first_instance` 仍指向原 binding id，StaticMesh、GigaVoxel 和太阳阴影的 binding table 不随 command 搬移。GigaVoxel masked 的输出区段仍以 opaque 容量为起点，不能使用紧凑后的 opaque 数量。

RHI 复用 `RHICommandDrawIndexedIndirect` 的可选 count buffer，并由 Vulkan `drawIndexedIndirectCountKHR` 消费。`RHIDrawIndexedIndirectCommand` 继续按 32 字节 stride 使用，GPU 写入结构保留对应字段和 padding，不能只按 Vulkan 的 20 字节基础结构写入。

### 7.3 分层 culling 的位置

第一版可以只做 DrawItem 级测试，通过后发出节点的有效 DrawRange。

后续如果节点数量继续增长，再增加：

```text
DrawItem / chunk 级粗筛
    -> DrawRange / subchunk 级细筛
```

层级 culling 只负责减少工作，不改变父子 LOD 互斥和候选集合。

## 8. 实施阶段

### 阶段 0：接口、调试和参考实现

- 建立 `DrawItem`、`DrawRange`、`DrawVariant`、`DrawBatch`、`CullView` 和 `VisibleSet` 类型。
- 明确 item_id、binding_id、generation、batch 生命周期。
- 增加全量重建、CPU 参考 culling、DrawRegistry 导出和计数器。
- 不改变最终画面。

验收：同一批输入可以由 CPU 参考实现算出候选 item、可见 item 和 range，导出结果可重复。

### 阶段 1：通用持久 DrawRegistry

- 实现 item/range/binding allocator 和增量更新。
- 接入 GigaVoxel LOD Node、Exact Chunk 和 subchunk。
- 接入 StaticMeshInstance 及其 geometry/material range。
- 保留现有 shader payload 和资源编码。
- 处理替换、删除、LFC 选择变化和设备 buffer 更新。

验收：稳态不再每帧遍历全部 LOD node 和 StaticMesh geometry 来生成命令；删除和替换不产生旧几何；CPU 参考数据与 registry 一致。

### 阶段 2：主光栅通用视锥 culling 和紧凑命令

- 用通用 GPU/CPU culling 生成主光栅各 batch 的 command。
- 保持现有主光栅 shader 和 visibility decode。
- 对照当前路径的图像、draw 数、子块材质和 LOD 选择。
- 测量原 `Render_PrepareGigaVoxel` 的 CPU 成本、registry 更新成本、GPU culling/emit 成本和固定容量扫描成本。

验收：画面行为一致，主光栅不再每帧全量重建命令；opaque/masked、StaticMesh/GigaVoxel 都走同一套 culling 输入。

### 阶段 3：持久 CullView 和 History HiZ

- 让主相机 CullView 持有历史 HiZ、历史相机状态和有效标志。
- 在现有 HiZ 生成后保存历史引用，在下一帧主光栅前使用。
- 加入保守 AABB HiZ 测试和失效回退。
- 对照仅视锥 culling 与 History HiZ culling 的图像和可见 item 集合。

验收：历史有效时减少被遮挡 item；历史失效时不影响画面；相机运动、传送、resize、disocclusion、LOD 替换和流送场景没有错误消失的几何。

### 阶段 4：多 CullView 验证和阴影前置接口

- 创建一个额外的正交 CullView，复用同一 DrawRegistry。
- 验证主相机和正交视图有独立的视图状态、History HiZ 和输出。
- 不接入太阳阴影画面，不改变任何 resident 或 TargetPlan。

验收：两个视图可以独立剔除同一批 item，互不覆盖历史资源或 pass 输出，具备太阳阴影层级接入条件。

### 阶段 5：按测量结果优化

- 评估 chunk 级粗筛、subchunk 级细筛和动态 instancing。
- 评估 History HiZ 的相机重投影和更积极的复用策略。
- 将 culling 前 draw/range 生产改为 incremental 维护，移除剩余 O(N) 扫描。
- 再决定是否进入 mesh shader 和更大规模 GPU-driven culling。

## 9. 验证场景和指标

### 9.1 正确性场景

- 平面和简单 StaticMesh，检查视锥内外和视角变化。
- GigaVoxel Exact Chunk、LFC Node、父子 LOD 切换和 fallback。
- 一个 LOD Node 内多个 subchunk，删除其中一个和删除整个节点。
- subchunk 替换后旧异步 payload 到达。
- opaque/masked 混合、StaticMesh 与 GigaVoxel 同屏。
- 相机静止、慢速移动、快速旋转、传送和 viewport 改变。
- 物体从遮挡后露出、流送中新节点出现、旧节点离开。
- 原点 5 km 内的验收场景；原点 10 km 外的既有精度问题另案处理。

History HiZ 对照必须同时保留：

- 仅视锥 culling。
- 无 History HiZ 的完整候选输出。
- History HiZ 输出。

任何几何错误消失都视为问题；多绘制但不错误剔除属于可以进一步优化的保守行为。

### 9.2 性能和状态指标

- `Render_PrepareGigaVoxel` 和 StaticMesh 原路径的 CPU 时间。
- DrawRegistry 增量更新时间和上传字节数。
- culling/emit GPU 时间。
- 当前 candidate、可见 item、可见 range 和各类别的 GPU count。
- 每个 batch 的 sparse slot 容量、紧凑命令数和容量利用率。
- active/tombstone slot 数量和压缩次数。
- History HiZ 有效光栅比例、遮挡数、未知数、失效原因和光栅年龄。
- 主线程、渲染线程、RHI 线程和 GPU 分段时间。

调试输出至少支持按 item_id、LOD Node、batch 和 CullView 导出，能够定位一个错误剔除来自哪个节点、哪个视图和哪一份历史数据。

## 10. 与太阳阴影计划的衔接

本任务完成后，太阳阴影只需要：

1. 为每个阴影层级建立一个持久 CullView。
2. 复用 DrawRegistry 中已有的 LOD Node 和 DrawRange。
3. 使用 shadow DrawVariant 和 shadow DrawBatch 生成当前层级的命令。
4. 按自己的更新相机状态管理 History HiZ。

阴影不会改变 DrawRegistry 的候选集合，也不需要重新遍历 LOD 树。太阳阴影的具体光照、march 和帧交换仍在 `SUN_SHADOW_MAP_PLAN.md` 中实施。

## 11. 实施状态与验收记录（2026-11-28 至 2026-11-29）

### 11.1 当前实现

- 阶段 0 到 4 的主体实现已经落地。GigaVoxel 适配器按 dirty chunk 更新 registry，StaticMesh 按实例和 mesh revision 更新；主光栅支持 CPU 参考输出、GPU compute culling 和真实 GPU indirect draw。`StaticMesh` 在添加和移除 primitive 时登记材质反向引用，材质 dirty 会推进 mesh raster revision，因此 forward/double-sided 变化可以触发 DrawBatch 迁移。
- 2026-11-29：`DrawRegistry` 在 batch 创建和资源变更时维护完整绘制配置顺序，StaticMesh prepare 的 registry batch 排序已删除。`CullDrawBatch` 使用 wave compaction 输出逐类紧凑命令，StaticMesh、GigaVoxel 和 SunShadow 均通过 `DrawIndexedIndirectCount` 消费；类别内部不保证顺序，binding table 保持原位。
- History 使用独立的 `far_hzb_`，不改动 SSRT 使用的最近深度 `hzb_`。第 0 层的有效尺寸按 `(film_dimensions + 1) / 2` 计算，不能用 padded HiZ 尺寸反推。
- `tests/renderer/test_cull_view.cpp` 创建了额外的正交 CullView，覆盖 128×128 m，使用 reversed-Z。两个 CPU-only smoke 分别检查共享 registry 的独立 item/range 输出和独立 History 生命周期，后者也覆盖 viewport 失效与重新捕获。
- 默认开关保持为：

```text
r.draw_registry.enable = true
r.draw_registry.gpu_culling = false
r.draw_registry.gpu_draw = false
r.draw_registry.history_hiz = false
```

### 11.2 异常调查的观察与处理

观察：异常时间接命令里出现过 `[5994, 4713, ...]` 等与当前 range 无关的旧数据，也有异常大的 `instance_count`。cull 执行时读到的 mirror 与整图结束后导出的本帧 range 不一致。把 pool 的尾部当有效命令也曾造成误判，后续探针统一按 `list_rdg_resources()` 在分配前记录的逻辑 `size_bytes` 截断。

解释：pass 建立顺序和修复后的对照支持上传逆序这一原因。`Render_CullDrawBatch` 在 prepare 阶段创建 compute pass，而 item/range 原本等待稍后的 `BatchedUploadBuffers`；实际执行顺序使 cull 读到上一帧或 pool 中的旧数据。

处理：item/range mirror 改为 cull 前显式 `Helpers::UploadWithRDG()`。binding payload 先清零；无效 range 不进入紧凑前缀，未消费 command 槽位不再清零。CPU 与 GPU 校验索引范围、item id、`instance_count`、`FirstInstance` 和逻辑输出容量。公共 indirect dispatch/trace/draw 发射器增加必填工作量上限，避免坏 counter 放大成无界 GPU 工作量。当前主光栅每命令只接受一个实例。

`mi/rdg/rdg_builder.cpp` 仍从 moved-from 的 `culled_edges` / `culled_pass_heads` 读取前驱计数。一次全局调度改动已经撤回；该问题需要独立图调度测试和单独修复，本轮没有解决。

### 11.3 正确性观察

以下为 2026-11-28 的 RelWithDebInfo 单次或同会话对照，机位限制在原点和 `(100, 600, 0)`。这些结果只覆盖列出的路径。

- MacroMC compute-only 对照：14,984 条非零 GPU 命令与对应 range 的五个命令字段全部一致，非零命令的 `instance_count` 都为 1。
- StaticMesh compute-only 对照：deferred 11/11 一致；forward 0/0，当次没有 forward 命令。
- StaticMesh 与 MacroMC 的真实 GPU indirect draw 对 legacy：本次导出的 visibility/depth 都是零差异。
- 两者开启 History 后，本次 visibility/depth 也是零差异。MacroMC 额外两帧以及移动到 `(100, 600, 0)` 后的首轮和重新收敛帧仍为零差异。
- History 第 0 层坐标修正前，一次 MacroMC 对照有 169,636 个不一致像素；修正后上述复测为零差异。一次中间运行仍有 594 个，最终完整复测没有复现。
- `renderer_cull_view_test` 的 2 个 smoke 通过；`renderer_giga_voxel_streaming_test` 的 12 个 cases 通过。
- `temp/pq/viewer_culling_dynamic_cmd.py` 在 640×360、suspended、compute-only 条件下完成 7 组小 buffer 对照：baseline、两次 transform、hide、reveal、material 切换和恢复，CPU/GPU 可见性及非零命令字段全部一致，异常 `instance_count` 为 0。hide 时 deferred 从 11 降为 10，reveal 恢复；forward/double-sided 时 deferred 从 11 降为 9、forward 从 0 增为 2，恢复后回到 11/0。slot 容量因 tombstone 增长，不作为必须恢复的指标。
- suspended 的 StaticMesh 全屏 baseline 也曾得到 visibility/depth 零差异。一组非 suspended 对照在两次导出之间发生视角改变，数据已废弃，不能用于判断 culling。
- 2026-11-29 紧凑输出 focused smoke：`renderer_cull_view_test` 的 7 个测试通过，其中新增用例覆盖 batch 类别顺序、配置更新和删除。light_room 的 L0 两个 batch 分别得到 0/0 和 11/11，紧凑前缀与 CPU 视锥参考按 multiset 完全一致；主 deferred 为 11 条、forward 为 0 条，深度导出没有非有限值。
- MacroMC 树冠机位导出中，opaque 为 2,131 / 21,003（count / capacity），masked 为 12,808 / 37,951。两个前缀合计 14,939 条命令，前缀内零命令、越界 binding 和错误类别基址均为 0。未消费槽位的旧数据不计入当帧命令数。
- 一次主视图 CPU 对照产生了不同命令集。现有 GPU AABB 测试遇到 `clip.w <= 0` 会保守保留，CPU 平面测试会剔除其中一部分，因此这组数据不能用于判定紧凑化是否丢命令。跨进程按 device chunk header 或几何堆 offset 做身份比较也不稳定，相关对照未用于结论。
- 上述修复后运行没有观测到 device lost。其他场景和更长运行时间未覆盖。

### 11.4 性能观察

`temp/pq/culling_perf.py` 在同一会话里采样，单位为 ms，取稳定窗口 median：

| 模式 | render thread | frame | GPU |
| --- | ---: | ---: | ---: |
| legacy | 4.476 | 10.507 | 9.671 |
| registry CPU | 4.430 | 9.027 | 8.199 |
| registry GPU | 3.704 | 9.230 | 8.491 |
| registry GPU + History | 3.668 | 9.277 | 8.475 |

各模式的流送集合不同，GPU draw count 当前只是 active range 上限，不是 History 后的真实可见数。这组读数不能用来宣称总体性能收益，也不足以改变默认开关。

#### 紧凑化 A/B（2026-11-29）

同一 suspended 脚本在近原点树冠机位连续推进 120 帧，History HiZ 和 TAA 关闭。下表单位为 ms，每格为 p50 / p99 / max；`frame_ms` 没有逐帧 RPC 间隔。

| 指标 | 固定容量输出 | 紧凑输出 + GPU count |
| --- | ---: | ---: |
| frame | 51.670 / 82.689 / 85.812 | 50.065 / 61.137 / 64.575 |
| render work | 5.487 / 13.865 / 14.037 | 4.767 / 11.041 / 11.344 |
| RHI wait | 0.0005 / 0.371 / 1.332 | 0.0004 / 0.477 / 3.485 |
| GPU wait | 45.908 / 74.393 / 77.291 | 44.743 / 54.170 / 60.380 |
| GPU timestamp | 51.355 / 78.698 / 79.213 | 49.496 / 53.494 / 53.664 |

固定容量版本有 58,434 个逻辑命令槽和 14,939 条非零命令；紧凑版本有 58,954 个槽，GPU count 同样为 14,939。两次独立运行的 LFC resident 节点数分别为 13,116 和 13,158，场景规模并不完全一致。上述数据只描述本次采样，不能把全部帧时间变化归因于紧凑化；compact 组的 RHI wait 最大值也高于基线。本轮没有逐帧记录 PTLAS write，慢帧的流送和 PTLAS 归因未展开。原始数据见 `temp/pq/perf/compact_baseline/report.json` 与 `temp/pq/perf/compact_current/report.json`。

### 11.5 待补验收与后续决策

- StaticMesh geometry 内容变化和实例删除。viewer 的 `RemoveRenderableNodeByIndex` 目前仍是 `Not implemented yet`，不能用这条路径冒充删除验收。
- GigaVoxel 热子块删除、整个节点删除、ID 复用、冷热迁移和几何堆扩容。
- 实际窗口 resize、disocclusion 和更多历史失效时序。CPU smoke 已覆盖 viewport 状态失效，动态全屏图像尚未完成。
- 动态全屏 A/B 受 ZMQ 导出阻塞：多次服务端记录所有 part 已发送，客户端 60 秒内收不到元数据。一次带时间戳的运行里服务端在请求后 26 ms 回复。suspended、隐藏窗口和降低分辨率都没有消除该现象；传输根因未定位，本轮改用小 buffer 验收动态 registry。
- 更多流送和 History 场景的 GPU count 验收，以及控制流送集合后的性能复测。
- culling 前 draw/range 生产仍有 O(N) 扫描，incremental 维护留待后续；mesh shader 和动态 instancing 不在本轮范围内。

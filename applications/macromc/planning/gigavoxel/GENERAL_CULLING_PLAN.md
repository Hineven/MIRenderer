# 通用 DrawRegistry 与 History HiZ Culling 实现计划

> 本文是太阳阴影贴图改造的前置工作计划，目标是在 renderer 层建立跨 GigaVoxel、StaticMesh 和未来 instance 的通用绘制数据与剔除机制。
> 当前只确定实现结构、资源契约和验收顺序，尚未开始实现。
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
- 不做 GPU count indirect draw，先使用固定容量的稀疏命令输出。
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

现有 `Render_ComputeHiZBuffer` 在主光栅之后生成 `hzb_` 和 `or_flags_`。通用 History HiZ 直接使用这份数据，不另建深度金字塔。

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
    view_revision / frame_index
    HistoryHiZ 及其视图状态
    history_validity
```

主相机的 CullView 由 RendererView 持有。未来每个阴影层级有自己的 CullView，并和对应 SunShadowFrame 的 active/build 状态关联。

一个 CullView 可以服务多个 pass_family。不同 pass 的 DrawVariant 和 DrawBatch 在 culling 之后分别生成。

### 6.2 History HiZ 数据

每份 History HiZ 包含：

```text
HistoryHiZ
    hiz_texture
    or_flags_texture
    camera_state / world_to_ndc_reversed_z
    viewport / film_dimensions
    frame_index / view_revision
    valid
```

- 深度来源沿用当前 `hzb_` 和 `or_flags_`。
- 当前帧主光栅完成后，由 `Render_ComputeHiZBuffer` 生成新的 HiZ。
- 帧末将这份 HiZ 的持久引用和当前相机状态保存到 CullView 的历史槽。
- 下一帧 culling 读取历史槽，当前帧继续生成新的 HiZ。
- 历史资源使用持久 RDG 引用和 `SetExport` 或等价的 RHI 持久资源路径，不能保存一个已经失效的当帧指针。
- 历史深度只读，不能在生成它的同一帧同时作为当前帧 culling 的历史输入。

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
- 历史数据尚未生成或已超过允许的帧龄。

相机静止或满足兼容条件时，优先使用历史测试。相机重投影可以作为后续优化，但必须先通过运动和 disocclusion 场景验证，不能在第一版中用不可靠的历史结果替换保守保留。

DrawItem 的 bounds、transform 或 generation 改变时，该 item 按未知状态处理，不使用旧的 item 级判断。HiZ 纹理本身是否失效由视图状态决定。

## 7. 通用 culling 和命令输出

### 7.1 第一阶段：固定容量稀疏输出

每个 DrawBatch 有自己的 command buffer，容量为本 batch 的最大 range 数：

```text
for each active DrawItem:
    if not current_frustum_visible(item):
        continue
    if history_hiz_available and fully_occluded(item):
        continue
    mark item visible

for each visible DrawRange:
    command = range.base_command
    command.first_instance = range.binding_id
    command.instance_count = 1
    write command to its batch
```

不可见或 tombstone range 写 `index_count=0`、`instance_count=0`。每个 batch 使用固定 draw count，现有 `drawIndexedIndirect` 即可工作。

`RHIDrawIndexedIndirectCommand` 当前在 RHI 中按 32 字节 stride 使用，GPU 写入结构必须保留对应字段和 padding，不能只按 Vulkan 的 20 字节基础结构写入。

### 7.2 后续阶段：紧凑列表和 GPU count

如果固定容量扫描成为瓶颈，再拆成：

```text
CullSlots
    输出可见 item/range id 和 count

EmitDrawCommands
    根据 id 读取 range.base_command
    将 first_instance=binding_id 的命令追加到对应 batch
```

届时再增加 `DrawIndexedIndirectCount` 的 RHI command、feature 检查、count buffer usage 和容量溢出处理。溢出必须设置标志并可回退，不能静默丢失绘制项。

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

### 阶段 2：主光栅通用视锥 culling 和稀疏命令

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

- 评估紧凑 command、GPU count、chunk 级粗筛、subchunk 级细筛和动态 instancing。
- 评估 History HiZ 的相机重投影和更积极的复用策略。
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
- 当前 candidate、可见 item、可见 range、零命令和 overflow 数量。
- 每个 batch 的 command 数和固定容量扫描数量。
- active/tombstone slot 数量和压缩次数。
- History HiZ 有效帧比例、遮挡数、未知数、失效原因和帧龄。
- 主线程、渲染线程、RHI 线程和 GPU 分段时间。

调试输出至少支持按 item_id、LOD Node、batch 和 CullView 导出，能够定位一个错误剔除来自哪个节点、哪个视图和哪一份历史数据。

## 10. 与太阳阴影计划的衔接

本任务完成后，太阳阴影只需要：

1. 为每个阴影层级建立一个持久 CullView。
2. 复用 DrawRegistry 中已有的 LOD Node 和 DrawRange。
3. 使用 shadow DrawVariant 和 shadow DrawBatch 生成当前层级的命令。
4. 按自己的更新相机状态管理 History HiZ。

阴影不会改变 DrawRegistry 的候选集合，也不需要重新遍历 LOD 树。太阳阴影的具体光照、march 和帧交换仍在 `SUN_SHADOW_MAP_PLAN.md` 中实施。

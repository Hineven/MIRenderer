# MacroMC LFC Renderer Contract

本文定义 MacroMC 与 Renderer 之间的 LOD Far Chunk（LFC）职责边界、节点数据、请求通路和发布规则。实现以本文为准；早期文档中 Renderer 烘焙 LOD 或光栅与 RT 共用屏幕可见集的假设不再适用。

## 1. 职责边界

MacroMC 负责：

- 原始 chunk 的生成、修改和持久化。
- 体素简化、LOD 合并、来源版本与失效传播。
- LOD host 数据供给、mesh 生成和 Archive 读写。
- meshing 所需的同层六邻居数据在生成服务内加载或生成。邻居只用于边界剔除和重网格，不注册额外 Renderer 节点，也不影响 Renderer 的覆盖与驻留决策。邻居区域由 exact chunk、Raster 后代或 Raster 祖先覆盖时，其同层 mip 不代表实际渲染表面；生成服务将该方向按空气处理，保留跨 LOD 侧面。只有 `kRaster` 请求参与此判断，RT-only 请求不影响光栅 mesh。邻居有效性进入 remesh fingerprint，覆盖层级变化会触发重网格。
- 根据 Renderer 请求安排工作优先级和背压。

Renderer 负责：

- 节点元数据、目标 LOD、Raster／RT 覆盖集和驻留决策。
- 向 MacroMC 请求急需的 host 数据。
- host→GPU 流送、设备预算、光栅、BLAS 和 PTLAS。
- stale generation 拒绝及各自覆盖集的原子发布。

Renderer 不读取 `ChunkData`，不简化体素，不生成 LOD。MacroMC 不直接操作 RHI、BLAS 或 PTLAS。

## 2. 体素与层级

L0 使用现有 `ChunkData`，布局为 32×64×32 个 block、一个 palette 和 16 个 subchunk。每个 LOD 节点沿用相同的 32×64×32 数据布局，只增加 LOD block 的世界尺寸。因此 exact 和 LOD 可以复用 codec、palette 和 mesher 输入布局。

节点键为：

```text
GigaVoxelLFCNodeKey {
    base_leaf_coord: 节点覆盖区域的最小 L0 chunk 坐标
    level: LOD 层级
}
```

近处每个父节点合并 2×2×2 个子节点。Y 覆盖完整世界高度后改为 2×2×1，避免继续扩张垂直范围。节点元数据包含：

- `child_mask`：哪些子节点可能非空；未置位子节点视为空且已满足。
- `source_kind`：正式 chunk-derived、父级 fallback 或未来的临时来源。
- `source_revision`：逻辑版本，不使用 wall-clock 时间。
- generator、simplifier 和 registry 身份。
- 来源指纹：用于判断合并输入是否变化。

Archive 保存体素 LOD。mesh、代表色和 BLAS 都是可重建的下游产物。

## 3. Renderer 接口

Renderer 提供四类操作：

```text
Register/UpdateLFCNode   注册拓扑、来源、revision 和可用性
UploadLFC_Async          上传已经生成的 GigaVoxelHostMesh
RemoveLFCNode            移除节点及其驻留数据
ConsumeLFCRequests       消费当前急需的 host 数据请求
```

首版 mesh 沿用现有约束：

- node-local float3 米制顶点。
- subchunk-local indices。
- 最多 16 个 subchunk。
- 每三角形一个 uint32 material entry。
- 非退化三角形。

`GigaVoxelChunkHeader` 显式保存 node origin 和 material mode。LFC material entry 打包 RGB8 与 opaque 标志；VC/TFC 的 atlas tile entry 保持原布局。LFC 恒 cold，不走 hot VC 编辑路径。

## 4. 请求反馈通路

Renderer 输出：

```text
LFCRequest {
    node_key
    minimum_revision
    priority
    reason_mask: Raster | RT | Fallback
}
```

规则：

- 同 key 请求合并，最新 revision、最高优先级和 reason 并集生效。
- Render→gameplay 使用独立 SPSC 队列；gameplay 再调度 Archive 或 worker。
- worker 不直接调用 Renderer，结果通过 gameplay→render 命令队列返回。
- 队列满时显式背压，不能静默丢弃。
- 节点失去某种需求时清除对应 reason；已完成结果仍可写入 Archive。
- Renderer 驱逐 host LOD 后，再次需要时重新发请求。

请求和驻留集合是 Raster、RT 及双方 fallback 祖先的并集。MacroMC 不只根据屏幕可见内容安排生成。

## 5. Raster 覆盖集

Raster 目标由节点 AABB 距离、层级滞回和视锥决定。覆盖解析遵循：

1. 需要细化时检查所有可能非空的子节点。
2. 所有子节点都具备可绘制的 current payload 后，整组切换到子级。
3. 任一子节点未就绪时继续绘制父级。
4. child mask 中的空子节点不需要 mesh，视为已满足。
5. 一个覆盖集中不能同时出现祖先和后代。

Raster visible snapshot 可以随相机朝向变化，只服务绘制，不影响 RT 实例集合。

## 6. RT 覆盖集

RT 使用独立的距离阈值、层级滞回和驻留 margin。选择只依赖相机位置，不依赖相机朝向、视锥或 Raster visible set。

RT 集合包含相机背后、视锥外和被遮挡的节点，为 GI、反射和阴影提供稳定几何。一个区域可以同时由 Raster 使用细 LOD、RT 使用较粗 LOD；两种节点按需共同驻留。

RT 细化或粗化按子树整组替换。相关 current payload 与 BLAS 全部就绪后才发布，并维护独立的 `rt_instances_revision` 和 RT instance snapshot：

- 相机原地旋转不改变 RT 集合、实例 revision 或 PTLAS 构建工作量。
- 相机移动穿过距离阈值时才更新 RT LOD。
- 滞回、驻留 margin 和更新预算减少频繁变化。
- 首版沿用现有 PTLAS builder，只有 RT revision 变化才触发重建。
- PTLAS partition 局部更新属于后续性能工作。

Raster 与 RT 不要求使用相同 LOD，但各自覆盖集内部不能出现祖先和后代重叠。

### 6.1 与 VC/TFC 的空间切换

已有 current payload 的精确 VC/TFC chunk 在对应 L0 key 上形成 external coverage。Raster 和 RT 分别判断覆盖状态，因此 RT 还要求精确 chunk 已有 BLAS。external coverage 视为已满足，但不产生 LFC draw 或 host 请求。

包含 external coverage 的祖先必须继续细化，避免父节点覆盖精确 chunk。混合子树还有其他 LOD 子节点未就绪时保留已就绪的 LFC 子节点，并继续发出缺失请求；此时不选择共同父节点，因为父节点会与精确几何重叠。缺失区域在数据到达前可以暂时留空，精确 chunk 的区域始终由原路径覆盖。精确 payload 被换出后 external coverage 消失，LFC 恢复普通 fallback 规则。

## 7. 流送与发布

LFC 复用现有 DevicePayload、geometry heap、material buffer、AsyncStreamer、partition helper、BLAS 和 delayed destruction。

每个节点维护独立的 host、current、pending、generation 和 stream state：

- host revision 变化使旧 pending 失效。
- stale generation 可以完成 GPU copy，但不能发布。
- Raster、RT、pending 目标和双方 fallback 祖先共同决定 device residency。
- host cache 驱逐不等于节点元数据删除；重新需要时通过请求通路恢复。
- Renderer 拥有节点注册、host/device 驻留和 LOD 选择。`LFCGenerationService` 只能通过注册和上传命令创建或更新数据，其本地缓存驱逐不得删除 Renderer 节点。
- 请求 reason 表示当前覆盖需求，pending 单独表示 host payload 缺失或过期。payload 已就绪时保留覆盖 reason，Renderer 自己驱逐 host 后再次触发 payload 请求。
- 光栅 draw snapshot 与 RT instance snapshot 分别更新，互不强制使用相同 LOD。

## 8. 首版范围

首版使用硬件光栅、float3 顶点、direct RGB8 和每节点 BLAS。以下功能后置：

- 透明与水的特殊合并。
- heightfield provisional。
- 软件光栅和 NaN visibility 标记。
- uint16 顶点与 LOD block 直投。
- 柱状 LOD 编码。
- PTLAS partition 局部更新和 BLAS serialization cache。

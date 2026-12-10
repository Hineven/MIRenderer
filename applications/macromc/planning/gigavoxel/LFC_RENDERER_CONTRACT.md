# MacroMC LFC Renderer Contract

本文定义 MacroMC 与 Renderer 之间的 LOD Far Chunk（LFC）职责边界、节点数据、请求通路和发布规则。实现以本文为准；早期文档中 Renderer 烘焙 LOD 或光栅与 RT 共用屏幕可见集的假设不再适用。

## 1. 职责边界

MacroMC 负责：

- 原始 chunk 的生成、修改和持久化。
- 体素简化、LOD 合并、来源版本与失效传播。
- LOD host 数据供给、mesh 生成和 Archive 读写。
- meshing 所需的同层六邻居数据在生成服务内加载或生成。邻居只用于边界剔除和重网格，不注册额外 Renderer 节点，也不影响 Renderer 的覆盖与驻留决策。exact envelope 附近可能同时存在合成 exact-region、同级 LFC 和跨级 LFC 覆盖，这些邻居一起参与接触查询。每种表示内部沿用 any-air 保守规则；空气继续查询其他重叠表示，任一表示形成完整实体接触即可剔除。exact 覆盖不跳过同级 LFC 邻居的数据就绪。只有 `kRaster` 请求参与跨级覆盖判断，RT-only 请求不影响光栅 mesh。邻居有效性进入 remesh fingerprint，覆盖层级变化会触发重网格。
- 根据 Renderer 请求安排工作优先级和背压。

Renderer 负责：

- 节点元数据、Draw／RT 的 TargetPlan 与 PublishedPlan、驻留决策。
- 在稀疏 LODTree 中保存节点描述、host、合法空版本、current、pending 和 revision 状态。
- 向 MacroMC 请求 TargetPlan 和临时 Published fallback 仍缺少的 host 数据。
- host→GPU 流送、设备预算、光栅、BLAS 和 PTLAS。
- stale generation 拒绝及各自覆盖集的原子发布。

`DeviceWorkingChunkSet` 是 LODTree 的索引视图，覆盖待上传、上传中、BLAS 构建、已发布和退出中的设备工作节点。节点状态只保存在 LODTree 中。

Renderer 不读取 `ChunkData`，不简化体素，不生成 LOD。MacroMC 不直接操作 RHI、BLAS 或 PTLAS。

请求与发送之间没有严格 key 对应关系。MacroMC 可以先发送较粗节点或 provisional 数据，再发送同 key 的正式版本。Renderer 不读取 provisional 来源类型，只按节点 key、逻辑 revision 和合法 mesh 版本更新 LODTree。

## 2. 体素与层级

L0 使用现有 `ChunkData`，布局为 32×64×32 个 block、一个 palette 和 16 个 subchunk。每个 LOD 节点沿用相同的 32×64×32 数据布局，只增加 LOD block 的世界尺寸。因此 exact 和 LOD 可以复用 codec、palette 和 mesher 输入布局。

节点键为：

```text
GigaVoxelLFCNodeKey {
    base_leaf_coord: 节点覆盖区域的最小 L0 chunk 坐标
    level: LOD 层级
}
```

近处每个父节点合并 2×2×2 个子节点。L6 已覆盖完整世界高度，L6 及以上节点只使用 `y=0`；L6 拆成 L5 时仍产生上下两层共 8 个儿子，L5 合并到 L6 时 Y 折叠到 0。更高层改为 2×2×1，避免继续扩张垂直范围。Renderer 节点描述包含：

- `child_mask`：父节点的拓扑摘要，bit i 标记几何儿子 i（X/Y/Z 位布局）可能非空。未置位的儿子确定为空，Renderer 不访问、不请求、也不注册它，稀疏树因此不会把空气实体化。合法位由 `GetFullChildMask(level)` 决定（L0 无儿子；full-height 以上只含 Y 位清零的 4 个儿子）。它描述的是儿子，与下面的 `non_empty` 相互独立。
- `mesh_revision`：该节点 meshing 输入（自身数据与跨边界的邻居影响）的版本，来自全世界唯一的持久 64bit 计数器。等号意味着等 mesh；`0` 专指 provisional，`UINT64_MAX` 专指 registry 不持有任何 payload。任何输入变化都必须拿到严格更大的号。
- `source_fingerprint`：用于判断合并输入是否变化，和版本号相互独立。
- `non_empty`：该节点自身逻辑覆盖是否为空，与 mesh 是否包含三角形相互独立。已注册节点可经同 key 更新变空，这种 KnownEmpty 版本是覆盖证明。它不作用于 `child_mask` 未置位的儿子——那些儿子根本不会被注册。

generator、simplifier、registry 身份和来源类型属于 MacroMC 与 Archive 元数据。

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
    priority
    reason_mask: Raster | RT | Fallback
    needs_payload: 是否缺少所需 host mesh 版本
}
```

规则：

- 同 key 请求合并，最高优先级和 reason 并集生效。请求不再携带版本号：节点是否新鲜由 MacroMC 按内容版本决定。
- Render→gameplay 使用独立 SPSC 队列；gameplay 再调度 Archive 或 worker。
- worker 不直接调用 Renderer，结果通过 gameplay→render 命令队列返回。
- 队列满时显式背压，不能静默丢弃。
- `kRaster`／`kRT` 表示对应 TargetPlan 的数据需求，`kFallback` 只表示 PublishedPlan 的临时回退需求。
- `needs_payload` 只报告逻辑或 host 数据缺口。GPU 上传、BLAS building 和设备回收由 Renderer 内部处理，不触发 MacroMC 重发。
- `needs_payload` 是持续状态，outbox 只在状态变化时发送。MacroMC 每 tick 检查仍缺 payload 的 active 节点，可以重发当前合法 mesh 恢复注册或 host；此时允许使用 neighbor fingerprint 较旧的上一版 mesh，后续 remesh 再替换。发送去重读取实际 mesh 的 source revision、neighbor fingerprint 和 source fingerprint，不能只记录最新邻居状态。
- active 节点缺少首版数据时可以先生成 provisional，不等待 Archive 队列中的保存流量。尚未启动的 final job 可转为 provisional-first；同 source revision 下 final 数据优先，迟到的 provisional 不得覆盖 final。
- 节点失去某种需求时清除对应 reason；已完成结果仍可写入 Archive。zero-reason 不表示 Renderer 已删除注册。
- 节点更新只有一种命令：描述和 mesh 一起发布。旧的 desc-only 注册和根节点心跳已删除；Renderer 丢失 payload 时通过 `needs_payload` 请求整份重发。
- Renderer 驱逐 host LOD 时把记住的版本置为 invalid；再次需要时通过 `needs_payload` 重新请求，同版本重发会被接受。
- 节点描述和 mesh 以同一 `mesh_revision` 的版本单元发布。Renderer 只接受严格更新的版本；等于或更低意味着它已经持有这份内容（provisional 0 撞上正式 payload 时静默保留正式内容）。
- 同一节点每 tick 至多发布一次：同 tick 内再次变化合并到下一 tick。因此 MacroMC 每 tick 只推进一次 mesh revision 计数器，tick 内所有变更共享同一个号。

请求所需的节点状态来自 Draw／RT TargetPlan、PublishedPlan 及其依赖闭包。MacroMC 不只根据屏幕可见内容安排生成。

## 5. Draw TargetPlan 与 PublishedPlan

Draw TargetPlan 由节点拓扑、AABB 距离、层级滞回和视锥决定。它只包含理想 LOD cut，每个最细区域在 parent 链上恰有一个节点，不记录 readiness、revision 或 fallback。

PublishedPlan 根据 TargetPlan 和 LODTree 的当前状态生成：

1. 需要细化时检查所有可能非空的子节点，包括视锥外但参与本次细分的儿子。
2. 所有儿子都 ready 后整组切换到子级。KnownEmpty 是有效负覆盖；合法空 mesh 也 ready，但不产生 draw。
3. 任一儿子未就绪时，整个 sibling group 沿 parent 链回退到最近的 ready 祖先。
4. 一个 PublishedSelection 中不能同时出现祖先和后代。
5. dependencies 保留 KnownEmpty、合法空版本、不可见儿子、完全展开祖先和必要的 ready 节点。注册回收不能删除这些覆盖证明。这里的 KnownEmpty 指已注册但自身内容为空的节点（同 key 更新变空或空根），不是 `child_mask` 未置位的儿子——后者确定为空且永不注册，无需保留。

临时 fallback 不改变 TargetPlan，后续帧的滞回读取上一帧 TargetSelection。Draw visible snapshot 只服务绘制，不影响 RT 实例集合。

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

包含 external coverage 的祖先必须继续细化，避免父节点覆盖精确 chunk。混合子树中的 exact 叶子满足自身覆盖，其他 LFC 儿子仍按 sibling-group 规则解析。整组未 ready 时可以发布 ready 祖先，此时最终 PublishedSelection 会将其覆盖的 exact 后代加入 suppression set，避免重叠绘制；儿子全部 ready 后恢复 exact 与 LFC 后代的混合覆盖。suppression set 只从最终 PublishedSelection 计算，临时选择的回滚不会留下无效抑制。精确 payload 被换出后 external coverage 消失，LFC 恢复普通 fallback 规则。

## 7. 流送与发布

LFC 复用现有 DevicePayload、geometry heap、material buffer、AsyncStreamer、partition helper、BLAS 和 delayed destruction。

每个节点维护独立的 host、current、pending、generation 和 stream state：

- host revision 变化使旧 pending 失效；`mesh_revision` 标识 payload 内容，host revision 和传输 generation 是其余的独立版本轴。
- stale generation 可以完成 GPU copy，但不能发布。
- host 与 current 分别有明确有效状态。合法空 mesh 可以满足 Draw 覆盖；RT 对非空 current 额外要求同版本 BLAS。
- Archive final 在 worker 中完成 mesh 后才由 gameplay 原子替换 data＋mesh。final meshing 或邻居准备期间继续保留当前可发布版本；与 provisional 并发的 Archive 结果可以留到后续 tick 重读。
- final child cascade 按每 tick 新增依赖数和节点缓存上限有界展开。provisional 发布、active 新请求和 final 生成本身共享 job 调度，但首版覆盖优先于已有数据的 final 重建和 remesh。
- TargetPlan、PublishedPlan dependencies、pending 目标和驻留 margin 共同决定设备工作。回收只处理依赖闭包之外的节点。
- host cache 驱逐不等于节点元数据删除；重新需要时通过请求通路恢复。
- Renderer 拥有节点注册、host/device 驻留和 LOD 选择。`LFCGenerationService` 只能通过注册和上传命令创建或更新数据，其本地缓存驱逐不得删除 Renderer 节点。
- 请求 reason 表示目标或临时回退覆盖需求，`needs_payload` 单独表示 host payload 缺失或过期。payload 已就绪时保留覆盖 reason，Renderer 自己驱逐 host 后再次触发 payload 请求。
- 光栅 draw snapshot 与 RT instance snapshot 分别更新，互不强制使用相同 LOD。

## 8. 当前范围与后续工作

当前使用硬件光栅、float3 顶点、direct RGB8 和每节点 BLAS。MacroMC 可以提供 provisional 版本，Renderer 只处理同 key 的合法版本序列。以下功能后置：

- 透明与水的特殊合并。
- 软件光栅和 NaN visibility 标记。
- uint16 顶点与 LOD block 直投。
- 柱状 LOD 编码。
- PTLAS partition 局部更新和 BLAS serialization cache。

# GigaVoxel LFC 覆盖与流送重构

## 1. 目标与范围

本文定义 GigaVoxel LFC（LOD Far Chunk）在 Renderer 与 MacroMC 之间的目标模型，以及从现有实现迁移到该模型的顺序。重构要解决的是覆盖选择、节点版本、设备生命周期和数据请求之间的职责混用，使 LOD 切换只由明确的状态转换触发。

本文适用于 `mi/renderer` 中的 LFC 覆盖解析、流送、Raster／RT 发布，以及 MacroMC 的 LFC 数据供给接口。地形生成、Archive 格式、跨 LOD meshing 算法和生成优先级沿用现有实现，不在本次重写。RHI、RDG 和 `AsyncStreamer` 继续复用。

## 2. 核心模型

系统包含两种覆盖选择、一棵节点状态树和一个设备工作集：

```text
TargetPlan                 理想稳态下的 LOD selection
PublishedPlan              当前可发布的最佳 LOD selection
LODTree                    Renderer 持有的节点状态与版本
DeviceWorkingChunkSet      LODTree 中设备工作节点的索引视图
```

Draw 和 RT 分别持有 TargetPlan 与 PublishedPlan。两条路径共享 LODTree，但使用各自的 LOD 选取规则和 readiness 条件。

### 2.1 TargetPlan

TargetPlan 表示理想稳态下每个区域应该使用的 LOD。它只包含 selection set：

```text
DrawTargetSelection
RTTargetSelection
```

覆盖域由 Renderer 的根节点配置和 LODTree 确定。对覆盖域内的每个 finest chunk，selection 中恰有其 parent 链上的一个节点。selection 内不允许同时出现一个区域及其祖先或后代。

TargetPlan 不保存 revision、missing、expanded、fallback、上传状态或 exact suppression。这些信息由 LODTree 保存，或在使用时从 selection 和树结构推导。TargetPlan 的 LOD 选取不依赖某次上传是否完成，也不因 provisional 到达而改变规则。

### 2.2 PublishedPlan

PublishedPlan 表示当前版本实际可以用于渲染的最佳覆盖：

```text
DrawPublishedSelection
RTPublishedSelection
```

它遵循与 TargetPlan 相同的空间不变量：每个 finest chunk 在 parent 链上恰有一个发布节点，同一 selection 内没有祖先和后代重叠。

PublishedPlan 根据 TargetPlan 和 LODTree 中的 readiness 生成。目标节点未 ready 时允许使用祖先 fallback，但不能发布不完整的 sibling group。PublishedPlan 只保存最终 selection；draw、RT instance、exact suppression 和诊断信息都从最终 selection 生成。

### 2.3 LODTree 与 LODTreeNodeState

LODTree 是 Renderer 常驻持有的稀疏节点索引，也是节点逻辑状态和设备状态的唯一来源。每个 `LODTreeNodeState` 按职责保存以下信息：

| 状态类别 | 内容 |
| --- | --- |
| 逻辑状态 | Unknown、KnownEmpty、KnownNonEmpty、`child_mask` |
| 内容版本 | 内容 fingerprint |
| mesh 版本 | 覆盖 meshing 输入的 `mesh_revision`、empty mesh 标记、是否至少拥有一个合法 mesh |
| host 状态 | host 是否持有有效版本、mesh 数据、host 存续信息 |
| 设备传输 | pending payload、上传请求、传输 generation |
| 已发布版本 | current payload、current revision、current source revision |
| RT 状态 | BLAS building、BLAS ready、BLAS 所属版本 |
| 生命周期 | last required frame、distance、延迟卸载和回收所需状态 |

KnownEmpty 是确定的负覆盖信息。它满足覆盖检查，不需要几何 payload，但不能与 Unknown 共用同一种表示。empty mesh 是已经收到的合法 mesh 版本，也不能表示“尚未收到 host 数据”。

LODTree 可以淘汰远离活动区域的逻辑节点。位于目标覆盖、发布覆盖或未完成设备转换依赖闭包内的节点必须保留到依赖解除。

### 2.4 DeviceWorkingChunkSet

`DeviceWorkingChunkSet` 是所有处于设备工作生命周期内的节点集合，包括：

- 已有 host、等待上传；
- 正在上传或等待发布；
- 正在构建 BLAS；
- 正常用于 Raster 或 RT；
- 正在卸载，延迟销毁尚未完成。

LODTreeNodeState 是状态 truth，DeviceWorkingChunkSet 是用于流送调度、预算和诊断的索引视图。它不独立拥有另一份 revision、readiness 或生命周期状态。

## 3. 数据请求契约

Renderer 对照 TargetPlan 和 LODTree，推导目标数据缺口：

```text
TargetDataMissingSet =
    TargetPlan 中缺少可接受逻辑版本或 host mesh 版本的节点
```

Renderer 向 MacroMC 报告的是内容数据缺口。GPU 上传、设备发布和 BLAS 构建属于 Renderer 内部工作，不要求 MacroMC 因这些状态重发数据。

请求至少表达：

- node key；
- 可接受的最低 source revision；
- Draw／RT 需求原因和调度优先级；
- 是否需要逻辑描述或 host payload。

zero-reason 只表示对应覆盖需求取消，不暗示 Renderer 已删除注册。节点注册、host 和设备资源的回收由 Renderer 决定，MacroMC 不根据请求取消推断设备生命周期。

MacroMC 负责生成、加载、简化和更新数据。它可以按照自己的目标安排优先级，也可以提前发送以下数据：

- TargetPlan 请求的节点；
- 更粗层级的 provisional 节点；
- 同一 key 的后续正式版本；
- 世界编辑产生的新 revision。

Renderer 不区分 provisional 的类型名称，只验证节点、版本和 mesh 是否合法，并将可接受版本写入 LODTree。MacroMC 的生成和 Archive 驱逐不直接删除 Renderer 节点。

## 4. 覆盖发布规则

### 4.1 Readiness

Draw 与 RT 分别判断 readiness：

- Draw ready：节点为 KnownEmpty，或所需版本已有可用于 Raster 的 current mesh。
- RT ready：满足 Draw ready，并且同一版本已有可用 BLAS；KnownEmpty 不需要 BLAS。

provisional 和正式版本都可以满足 readiness。后续版本未准备好时，旧发布版本继续服务对应路径。

### 4.2 Sibling-group 原子回退

PublishedPlan 从 TargetPlan 和 readiness 推导：

1. 目标节点 ready 时，发布该目标节点。
2. 目标节点未 ready 时，其所属 sibling group 整体回退，不发布组内部分细粒度结果。
3. 沿 parent 链向上寻找 ready 祖先，用该祖先覆盖整个对应区域。
4. 父级也未 ready 时继续向上。没有 ready 祖先的区域暂不发布，数据请求继续推进。

每次发布仍须满足 PublishedPlan 的空间不变量。不可见儿子不产生 draw，但参与父级细分的 readiness 和依赖闭包。KnownEmpty 儿子同样参与覆盖证明。

### 4.3 Exact VC/TFC

exact VC/TFC 作为 L0 external coverage provider 参与发布解析。Raster 要求 exact current，RT 还要求对应 BLAS。

若最终 PublishedPlan 选择了覆盖 exact 后代的 LFC 祖先，则过滤这些 exact 后代的 draw／RT instance。没有被最终 LFC selection 覆盖的 exact 节点继续由原路径渲染。suppression 只从最终发布结果产生，不在 tentative 遍历中累积。

Raster 与 RT 的 exact 覆盖和 suppression 独立计算。

## 5. 版本与发布

节点版本分为三个层次：

- `mesh_revision`：覆盖 meshing 输入的版本，来自持久 64bit 计数器；0 是 provisional，`UINT64_MAX` 是 registry 无数据。
- 内容 fingerprint：合并输入的身份，和版本号正交。
- 传输 generation：Renderer 用于拒绝过期 pending 的设备传输代际。

节点描述和对应 mesh 作为一个版本单元接收。Renderer 只接受严格更新的 `mesh_revision`；它记住的版本代表"当前可重建的 payload"，清空即置为 invalid，因此同版本重发是合法的恢复路径。

pending 只有在传输完成、generation 相符且仍被需要时才能发布。设备 current 的更新与 LOD selection 的更新分别处理；节点具有可用 current 不代表它必然进入 PublishedPlan。

Raster 与 RT 可以持有不同的发布选择。新版本在对应路径 ready 前，旧发布选择及其必要 payload 必须保持有效。

## 6. 回收规则

回收使用目标覆盖、发布覆盖和未完成设备转换的完整依赖闭包，不使用 draw list 代替依赖集合。依赖闭包包括：

- 目标 selection 和发布 selection；
- 参与细分的不可见儿子；
- KnownEmpty 儿子；
- 已展开的内部祖先；
- 当前 fallback 祖先；
- pending、BLAS building 和延迟卸载节点。

逻辑注册、host mesh、device payload 和 BLAS 可以分别回收。KnownEmpty 没有几何驻留需求，但仍可能需要保留逻辑证明。预算压力优先回收依赖闭包之外的资源，不能通过移除当前覆盖依赖制造空洞。

## 7. 帧内流程

目标帧内流程如下：

```text
接收 MacroMC 节点版本，更新 LODTree
        ↓
推进 AsyncStreamer、设备发布和 BLAS 状态
        ↓
根据相机、根配置和逻辑拓扑更新 TargetPlan
        ↓
推导 TargetDataMissingSet，向 MacroMC 报告
        ↓
根据 TargetPlan 和 readiness 生成 PublishedPlan
        ↓
由最终 PublishedPlan 生成 draw、RT instances 和 exact suppression
        ↓
保留目标与发布依赖，调度上传和闭包外回收
```

实现可以合并没有状态依赖的阶段，但不得颠倒“最终发布选择”和 exact suppression 的顺序。

## 8. 迁移顺序

重构按可验证的小步进行，每个阶段保留可运行版本。

### 阶段 A：固定状态语义和回归用例

- 为 Unknown、KnownEmpty、ready empty mesh、host pending、current、BLAS building 和 evicting 建立纯逻辑用例。
- 覆盖不可见儿子、空儿子、完全展开祖先、sibling-group 回滚、exact suppression、同版本重请求和队列分帧。
- 记录当前字段到目标模型的映射，后续删除字段时逐项核对。

### 阶段 B：建立 LODTree 状态视图

- 在现有 `LFCNodeRecord` 外形成 LODTreeNodeState 语义，先复用当前存储。
- 将 selected／retained／unresolved 派生为 TargetDataMissingSet、发布依赖和 DeviceWorkingChunkSet 索引。
- 分离逻辑 KnownEmpty、合法 empty mesh 和 host 缺失。
- 保持现有 DevicePayload、geometry heap 和 AsyncStreamer。

### 阶段 C：拆分 TargetPlan 与 PublishedPlan

- 将目标 LOD 选择和 readiness fallback 拆成两个纯逻辑步骤。
- Draw 与 RT 分别生成 target 和 published selection。
- 用最终 published selection 派生 expanded、exact suppression 和发布依赖。
- 保证 sibling-group 原子回退及每个 finest chunk 的唯一 parent 链选择。

### 阶段 D：统一版本发布与请求

- 将节点描述和 mesh 作为版本单元发布，消除 placeholder 覆盖正式版本的路径。
- 明确 source revision、mesh revision 和传输 generation 的守卫。
- zero-reason 只取消覆盖需求，不再推断注册已删除。
- MacroMC 使用目标覆盖安排数据生成和跨 LOD meshing，Renderer 内部设备状态不触发无意义重发。

### 阶段 E：清理旧实现

- 删除被 LODTree 和 DeviceWorkingChunkSet 取代的重复状态。
- 合并重复的 retained、host-valid 和 readiness 定义。
- 更新 `LFC_RENDERER_CONTRACT.md` 和相关调试统计。
- 恢复小视距回归后，再执行 64 km 冷热 Archive 压测。

## 9. 验收标准

纯逻辑测试首先验证以下不变量：

- TargetPlan 和 PublishedPlan 对每个 finest chunk 都恰有一个 parent 链节点。
- 空儿子、不可见儿子和展开祖先不会因注册回收使完整覆盖退化为未知。
- sibling group 只整体发布或整体回退。
- exact suppression 始终对应最终 LFC selection。
- host 重请求、队列分帧和版本乱序不会恢复旧描述或旧 mesh。
- 新 mesh 上传和 BLAS 构建期间，旧发布覆盖保持可用。
- Draw 与 RT 可以独立变化，互不消费对方的可见集合。

运行时验收使用固定机位和相同 Archive，检查连续帧中的 selection、mesh revision、host／device revision 和 PTLAS revision。稳定机位下不应出现周期性 fine → coarse → fine 回退或同节点网格版本交替。随后再检查地下内部面、跨 LOD 接缝、长期漫游、远距传送和内存高水位。

## 10. 本次不做的工作

- 不重写地形生成、LOD simplifier 或边界空气位图算法。
- 不调整 MacroMC 生成启发式优先级的具体策略。
- 不重写 RHI、RDG、PTLAS builder 或 AsyncStreamer。
- 不在本次引入 floating origin、透明体素合并或新的 LOD 编码。
- 不使用固定深度 bias 或强制扩大驻留预算掩盖覆盖错误。

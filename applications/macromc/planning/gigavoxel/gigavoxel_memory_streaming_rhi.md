# GigaVoxel 内存—显存流送与异步 RHI 设计草稿

> 状态：讨论稿，2026-11-05。
>
> 本文跟踪当前 RAM→VRAM 流送、BLAS 序列化缓存，以及所需的 RHI/Vulkan 基础设施。Disk→RAM 的长期规划仍由 `gigavoxel_streaming_and_storage.md` 记录。本文不涉及 LFC 实现、自动存储缓存或 MacroMC gameplay/meshing 契约扩展。

## 1. 目标与已确定约束

目标硬件为 RTX 4080 及以上，初始渲染范围为：

- `0–128m`：VC（Vanilla Chunk）。
- `128–512m`：TFC（Textured Far Chunk）。
- `512m` 以外：等待后续 LFC。

当前每个 chunk 只选择一种正式 representation。VC/TFC 使用同一份精确 mesh、逐三角形材质和每 chunk 独立 BLAS；TFC 固定使用 cold geometry，并按 `4×4×4` chunk 共用 PTLAS partition。

第一阶段只流送 cold TFC，近场 VC 保持驻留。这样可以先建立通用的驻留和跨队列基础设施，同时避开 hot VC 编辑数据尚未自动同步回 host mesh 的问题。

流送必须满足：

- GPU copy 与渲染在硬件队列上异步执行。
- 不通过 `WaitForIdle` 推进正常流送。
- 不在 GPU 仍引用资源时释放 geometry、BLAS、staging buffer 或 host 数据。
- 不将 renderer 的 LOD 选择反向耦合到 gameplay、voxel registry 或 meshing 状态。
- 暂时复用现有完整 PTLAS gather，但所有驻留变化按帧合并。

## 2. 数据分层与所有权

### 2.1 Host mesh

`GigaVoxel` asset 保存已完成 mesh 的不可变 host 对象，包含：

- position-only、chunk-local vertices。
- range-local indices。
- subchunk offsets 和 metadata。
- 逐三角形 `triangle_materials`。
- chunk-local AABB。
- 单调递增的 `mesh_revision`。

host mesh 是显存恢复时的源数据。调用方通过移交语义提供对象，renderer 不反查其生产过程。

### 2.2 Device payload

每个 chunk 的 device payload 包含：

- `GigaVoxelChunkHandle` 及 geometry range。
- subchunk metadata 和 material table allocation。
- per-chunk BLAS。
- VC partition 或 TFC group membership。
- 用于跟踪提交完成的 queue checkpoint。

正式可见的 payload 必须同时满足光栅和 RT 要求。BLAS 尚未就绪时，chunk 保持 `Uploading`，旧 representation 继续显示。

### 2.3 Serialized BLAS cache

序列化 BLAS 是从 host mesh 派生的可选缓存，不替代 mesh。光栅和 RT 命中后的材质求值仍需要 geometry、metadata 和 material table。

缓存键至少包含：

- `mesh_revision`。
- subchunk 顺序、geometry 数量、index/vertex 格式和 opaque flags。
- BLAS build flags。
- 生成 blob 时的设备兼容性信息。

host BLAS cache 使用独立 LRU 和 RAM 预算。缓存丢失只导致下次恢复时重新构建 BLAS，不影响正确性。

### 2.4 现有 cold/hot 与流送状态分离

现有 `GigaVoxelChunkResidency::{kCold,kHot}` 继续描述 GPU 几何布局和编辑策略。新增设备流送状态描述显存生命周期：

```text
HostOnly
    ↓ 提交 geometry 上传和 BLAS 准备
Uploading
    ↓ 所需 queue checkpoint 完成
Resident
    ↓ 从光栅列表和 PTLAS 中移除
Evicting
    ↓ 所有相关 queue 完成且延迟释放结束
HostOnly
```

`EvictDevice` 只释放 device payload。`RemoveChunk` 才删除 host mesh 和 chunk record。

## 3. LOD 选择与调度

### 3.1 选择范围

- `GigaVoxelInstance/view` 根据 instance transform 和相机位置产生目标 representation。
- `GigaVoxel` asset 管理 host mesh、device payload 和实际驻留。
- 第一版使用 chunk shell；128m 和 512m 都对齐 TFC group 的 128m 水平边长。
- LOD 边界加入距离滞回，外层再保留一小圈驻留 margin，防止相机来回移动造成抖动。
- 视锥只影响上传优先级，不直接决定卸载；屏外几何仍参与 RT。

### 3.2 TFC group 调度

每 chunk 保留独立 mesh、BLAS 和 RT instance。以下操作按 TFC group 或每帧批次合并：

- H2D/D2H copy。
- BLAS serialization size query、serialize 和 deserialize。
- readback 和完成通知。
- partition 获取与最后一个成员离开后的释放。

group 不要求在一帧内全部就绪。上传由内向外排序，并受每帧 chunk 数、字节数和 BLAS 操作数预算限制。

### 3.3 替换和过期请求

VC/TFC 切换采用以下顺序：

1. 保留旧 payload。
2. 上传并准备新 payload。
3. 新 payload 所需 queue checkpoint 完成后，在一个 render-thread publication point 原子替换。
4. 合并更新光栅列表、partition membership 和 PTLAS instance cache。
5. 延迟退休旧 payload。

相机传送或 record 删除会增加 request generation。晚到的旧 generation 结果可以完成 GPU copy，但不得重新发布。

## 4. BLAS 序列化缓存

### 4.1 Vulkan 能力

使用以下正式 API，不直接复制 acceleration structure 的私有内存：

- `vkCmdWriteAccelerationStructuresPropertiesKHR` 查询 serialization size。
- `vkCmdCopyAccelerationStructureToMemoryKHR` 序列化到由 device address 指向的 buffer。
- `vkCmdCopyMemoryToAccelerationStructureKHR` 从序列化 buffer 反序列化。
- `vkGetDeviceAccelerationStructureCompatibilityKHR` 检查持久缓存与当前设备的兼容性。

普通三角形 BLAS 构建完成后不依赖原 vertex/index buffer 继续存在。恢复时，光栅几何可以重新上传到不同的 heap offset；需要保持一致的是 mesh revision、primitive 顺序和材质表。

当前 RHI 没有上述 copy/query 抽象，需要扩展。

### 4.2 队列能力约束

`VUID-vkCmdCopyAccelerationStructureToMemoryKHR-commandBuffer-cmdpool` 要求 command pool 支持 `VK_QUEUE_COMPUTE_BIT`。deserialize 也有相同约束。

因此：

- 专用 transfer-only queue 只负责普通 buffer copy。
- BLAS build、serialize 和 deserialize 第一阶段继续在支持 compute 的 graphics queue 上执行。
- 后续可增加独立 async compute queue，将 BLAS 工作移出 graphics queue。

### 4.3 首次上传与恢复

首次上传：

```text
Transfer: host staging → geometry/metadata/material buffers
             │ transfer checkpoint
             ▼
Graphics: 等待 transfer → build BLAS → query/serialize
             │ graphics checkpoint
             ▼
Transfer:  等待 graphics → serialized device buffer → host readback
             │ transfer checkpoint
             ▼
Host:      保存 serialized BLAS cache，释放临时 staging/readback
```

恢复：

```text
Transfer: host mesh → geometry buffers
          host BLAS blob → serialized device buffer
             │ transfer checkpoint
             ▼
Graphics: 等待 transfer → deserialize BLAS → PTLAS 使用
```

序列化 size query 是 GPU 异步结果。第一版允许 query、readback、分配 serialized buffer 和正式 serialize 分布在不同批次，不能为了等待 size 阻塞渲染线程。

serialization 前是否 compact 后续单独实测。启用 compaction 需要相应 build flag 和额外 copy，不是正确性前提。

## 5. RHI/Vulkan 扩展草案

### 5.1 现有基础与扩展点

当前实现只有 `RHICommandQueueType::kGraphics`。Vulkan device 只选择第一个 graphics family 并创建一个 queue；`RHICommandQueueBase` 的命令链、双缓冲 allocator 和 `VulkanCommandExecutor::state_chains_` 已按 queue type 参数化，可以复用到 transfer queue。

提交入口集中在 `VulkanCommandExecutor::RHISubmitCommandBuffer`。当前 submit 只携带 command buffer 和可选 host fence，没有 GPU-GPU semaphore。timeline semaphore feature 已在 device 创建时启用，可以直接扩展，不需要新增设备 feature。

现有 `RHISyncPoint` 是 `VkFence` 加 host submission ordering，只负责 CPU 等待 GPU，不能承担跨 queue 依赖。swapchain acquire/present 的 binary semaphore 继续走现有路径。

所有 Vulkan 调用仍由唯一 RHI thread 执行。render thread 通过命令链和 RHI task 提交工作，新增 queue 不改变这一线程所有权。

当前 buffer 固定使用 `VK_SHARING_MODE_EXCLUSIVE`，barrier 的 queue family 字段固定为 `VK_QUEUE_FAMILY_IGNORED`。第一版优先为 streaming buffer 增加 opt-in concurrent sharing，避免改动所有现有资源。

普通 RHI resource 已改为由退休通道和 `cmd_ref_count_` 共同控制销毁，不再按 graphics frame 延迟。renderer 侧 keeper 仍是独立机制；后续 streaming 资源可以直接复用 RHI 的 queue timeline 完成规则。

AS 构建已有 `kAllowCompaction` flag，但没有 compacted-size query、compaction copy、serialization query 或 copy to/from memory。timestamp query pool 是专用实现，AS property query 需要独立抽象。

主要改动位置：

- `mi/rhi/include/rhi/rhi_types.h`：queue type 和同步描述。
- `mi/rhi/include/rhi/rhi_cmd.h`、`mi/rhi/rhi_cmd.cpp`：queue role、命令和提交参数。
- `mi/rhi/vk/vk_rhi.cpp`、`vk_rhi.h`：family 选择、device queue 创建和能力查询。
- `mi/rhi/vk/vk_cmd_exec.cpp`、`vk_cmd_exec_common.cpp`：command pool、submit waits/signals 和跨 queue barrier。
- `mi/rhi/vk/vk_cmd_exec_rt.cpp`：AS property query 和 serialization commands。
- `mi/rhi/vk/vk_buffer.cpp`：streaming buffer sharing mode。
- `mi/rhi/rhi.cpp`、`rhi_cmd.cpp` 与 `vk_cmd_exec.cpp`：命令引用计数、queue timeline 和精确退休。

### 5.2 Acceleration structure memory copy

RHI 提供方向明确的接口，序列化方向固定对应 Vulkan mode：

```cpp
// 仅在 compute-capable queue 上可用。
queue.CopyAccelerationStructureToMemory(
    RHIAccelerationStructure * src,
    RHIBufferSpan serialized_dst);

queue.CopyMemoryToAccelerationStructure(
    RHIBufferSpan serialized_src,
    RHIAccelerationStructure * dst);
```

配套能力：

- acceleration structure property query 和 query result readback。
- 从序列化 header 获取 serialized size 与反序列化所需 AS size。
- 当前设备兼容性查询。
- buffer address、对齐、大小和 queue capability 的 RHI debug validation。
- 与 build/copy stage 对应的 barrier 和访问状态跟踪。

`CopyAccelerationStructureToMemory` 和 `CopyMemoryToAccelerationStructure` 不向调用方暴露 `VkDeviceAddress` 或 Vulkan info struct。第一阶段接口挂在现有 `RHICommandQueueGraphics`；未来真正引入 async compute queue 时，再提取 compute-capable queue 的共同接口。AS property query 先采用窄接口，不顺带重构现有 timestamp query 系统。

### 5.3 Transfer queue

RHI device 创建阶段枚举 queue family：

1. 优先选择支持 `VK_QUEUE_TRANSFER_BIT` 且不含 graphics/compute 的独立 family。
2. 没有专用 family 时回退到现有 graphics queue，并报告 `IsDedicatedTransfer() == false`。
3. device queue create infos 按 family 去重，queue wrapper 缓存实际 `VkQueue` 和 family index。
4. 所有 Vulkan queue/device 调用仍由 RHI thread 发起；异步性来自 GPU copy engine，不新增 CPU 提交线程。

新增 `RHICommandQueueTransfer` 或等价角色，支持 buffer copy、必要的 texture copy、barrier 和提交同步。build、draw、dispatch 及 acceleration-structure copy 不在该角色中暴露。

独立 family 时，transfer 使用自己的 command pool、submission state 和 timeline。回退到 graphics family 时，两个角色必须共享底层 `VkQueue` submission context 和 timeline，或者让 transfer 操作直接复用 graphics queue 的提交路径；不能形成两个独立提交序列。

调用方使用统一 transfer 接口；只有调度策略读取 dedicated capability，正确性代码不根据硬件分支。

### 5.4 Timeline semaphore 与 queue checkpoint

streaming 采用 timeline semaphore。现有 swapchain binary semaphore 路径保持独立。

每个底层 queue submission context 拥有一个单调递增的 timeline。逻辑 queue role 回退到同一 `VkQueue` 时共享这条 timeline。提交返回轻量 checkpoint：

```cpp
struct RHIQueueCheckpoint {
    RHIQueueSubmissionContext * submission_context;
    uint64_t value;
};
```

提交接口支持：

- 等待其他 queue 的 checkpoint，并显式指定 wait stage mask。
- 当前提交完成后自动 signal 下一个 timeline value。
- 非阻塞 `IsComplete(checkpoint)`。
- 仅用于调试或必要 CPU readback 的 `Wait(checkpoint)`。

Vulkan 实现在现有唯一提交入口使用 `vkQueueSubmit2` 和 `VkSemaphoreSubmitInfo`，保留现有 host fence 与 swapchain binary semaphore。不要在各个 renderer 调用点拼接 Vulkan sync structs。

典型依赖：

```text
transfer checkpoint → graphics 在 AS build / vertex input / shader read 前等待
graphics checkpoint → transfer 在 D2H copy 前等待
```

不得用固定延迟帧数推断 copy/readback 已完成。

### 5.5 Buffer sharing 与 memory synchronization

第一阶段对 streaming 共享 buffer 使用 `VK_SHARING_MODE_CONCURRENT`，family 集合包含实际使用它的 graphics 和 transfer family，并在创建前去重；未来增加 async compute 时再加入对应 family。fallback 到同一 family 时继续使用 exclusive sharing。

concurrent sharing 只避免 queue-family ownership transfer，不替代 semaphore、pipeline barrier 或访问状态同步。

非 streaming buffer 继续使用 exclusive sharing，避免无差别改变现有资源创建路径。

### 5.6 跨 queue 资源退休

普通 `RHIResource` 的销毁由宿主 `TRef` 生命周期和 GPU 命令引用共同决定。`TRef` 归零后进入退休通道，退休记录本身就表示删除待处理，不再增加单独的 `deletion_pending_` 状态。RHI thread 只在资源的 `cmd_ref_count_ == 0` 时销毁它。

每个具体 `RHICommand` 必须实现：

```cpp
void GetRetainedResources(std::vector<RHIResource *> & resources);
```

该接口只收集命令直接引用的资源，包括嵌套在 buffer span、descriptor 参数表和 AS geometry 中的引用。`RHIExecute(func, retained_resources)` 允许 lambda 显式声明直接访问的资源；命令持有指针列表的独立副本，因此第二次收集发生在 RHI thread 时也不依赖调用方的 span 存储。raw device address 和 PTLAS instance 指向的 BLAS 等隐式引用继续由 renderer 使用 `TRef` 管理，RHI 不追踪持久资源关系图。

引用按以下顺序流动：

```text
Render thread 记录命令
  → GetRetainedResources → cmd_ref_count_ increment → command 入队

RHI thread 翻译
  → 先遍历完整 command chain 并再次调用 GetRetainedResources
  → 将结果保存到 queue 自有的堆存储
  → 执行并析构命令

实际 submit
  → acquire submission id
  → 将 translation 批次合并为 submission id → retirement metadata
  → 在底层 queue timeline 上 signal 同一个 id

RHI thread 回收
  → vkGetSemaphoreCounterValue 非阻塞轮询
  → 释放所有已完成 submission 的 cmd_ref_count_
  → 销毁退休通道中计数为零的资源
```

同一资源在多条命令中出现时保留多次，完成后按相同次数释放。parameter table 创建时按 table id 登记 descriptor 资源，bind 命令持有对应依赖的独立副本，因此 create 与 draw/dispatch 分属不同 submission 时仍由实际使用 table 的 submission 管理资源寿命。metadata 使用独立于双缓冲 frame allocator 的堆存储，可以存活到滞后的 transfer 完成。多次 translation 后一次 submit 会合并全部批次；没有产生 GPU submission 的空批次直接释放。

PTLAS→BLAS 是 renderer 的专用生命周期约定。`DeviceScene::ptlas_blas_references_` 按真实 BLAS 指针保存当前唯一引用集，覆盖 build 和后续 ray trace。仅在完整 `WRITE_INSTANCE` 可能改变 BLAS 集时 reconcile Map：新增指针获得 `TRef`，未变化条目保持原引用，移除指针移交 `RetiredPTLASBLASReferences`，由 `Scene` 的延迟销毁队列在前帧 GPU fence 后退休。静止帧和 transform-only 更新不比较或复制整份引用数组。chunk 或 mesh 所有者因此可以先行替换自己的 BLAS 引用，而旧 submission 使用的地址仍然有效。当前 Map 直接随 `DeviceScene` 析构，避免在应用最后一次 delayed flush 后重新入队。

核心层的 Vulkan 异常保持 fatal，不增加异常捕获或回滚路径。正常取消和 shutdown 必须显式释放对应 metadata；shutdown 在 device idle 后清空剩余记录。

timeline signal 的完成范围覆盖对应 submission 以及该 queue 上 submission order 更早的命令，因此 retirement 不需要额外的串行 barrier。资源退休只使用非阻塞轮询。双缓冲 `CommandQueueState` 在释放 VkCommandBuffer、重置 descriptor pool 和临时 allocator 前，可以按该 state 的最后 submission value 等待 timeline，以保护后端状态复用；这不作为普通流送的推进方式。

swapchain acquire/present 的 binary semaphore 和特殊资源生命周期保持独立。后续 transfer queue 接入同一 submission context 后，直接复用上述计数和 metadata，不再按固定帧数猜测 copy/readback 是否完成。

## 6. 推荐实施顺序

### M1：同步基础设施

- [ ] 明确 queue role、family 选择和 graphics fallback。
- [ ] 添加 transfer command queue 和独立 command pool。
- [ ] 添加 per-queue timeline、checkpoint、wait/signal submit info。
- [ ] 扩展 streaming buffer concurrent sharing。
- [ ] 扩展跨 queue retirement。
- [ ] 用普通 buffer H2D/D2H 验证重叠执行和生命周期。

### M2：BLAS serialization RHI

- [ ] 添加 AS property query、copy to/from memory 和兼容性检查。
- [ ] 添加 serialized size/readback/deserialized allocation 流程。
- [ ] 在 graphics queue 验证 serialize→destroy→deserialize 的 RT 等价性。
- [ ] 验证新 heap offset 下的光栅与 RT 材质结果。

### M3：TFC 内存—显存流送

- [ ] 引入 immutable host mesh 和独立 device stream state。
- [ ] 实现 `EvictDevice`、按帧预算、距离滞回和 generation。
- [ ] 按 TFC group 批量上传、换出和恢复。
- [ ] 接入可选 host BLAS cache，保留 rebuild fallback。

### M4：后续优化

- [ ] 实测 compact+serialize 的收益。
- [ ] 评估独立 async compute queue。
- [ ] 评估 partition-local PTLAS rebuild。
- [ ] 为未来 Disk→RAM 缓存加入内容 hash、设备兼容检查和 rebuild fallback。

## 7. 当前讨论重点

1. transfer fallback 与独立 queue 如何共享底层 submission context，避免同一 `VkQueue` 被两个包装对象无序提交。
2. AS serialization size query、query result readback 和 buffer 分配的 RHI 抽象边界。
3. 第一版是否只允许 `RHIBuffer` concurrent sharing，将 texture 和 queue-family ownership transfer 留到实际需要时。

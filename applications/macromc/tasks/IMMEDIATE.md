# 最近排期工作

### 动态天空盒渲染
### 验证GigaVoxel TFC逻辑
目前GigaVoxel已有VC逻辑，TFC首轮复用VC的精确几何、逐三角形材质和光栅/RT求值路径。
* TFC固定使用cold geometry，每chunk保留独立BLAS和RT instance。
* TFC按4×4×4 chunk划分PTLAS partition，最多64个chunk共用一个partition，覆盖128×256×128米。
* 后续单独讨论VC/TFC共存、LOD选择、renderer streaming和MacroMC命令契约。

### GigaVoxel 内存—显存流送与异步 RHI 基础设施
设计草稿：[gigavoxel_memory_streaming_rhi.md](../planning/gigavoxel/gigavoxel_memory_streaming_rhi.md)。

当前距离带为VC 0–128m、TFC 128–512m。第一版只流送cold TFC，近场VC保持驻留；host mesh与device payload分离，恢复时重新上传并重建BLAS，不做serialized BLAS缓存。

近期RHI工作：
* 普通资源退休已改为命令直接引用计数与per-queue timeline completion；每个RHICommand强制实现GetRetainedResources，不再按固定帧数销毁。
* RHIExecute支持显式直接资源列表，DLSS-RR的输入输出纹理由对应submission保活到GPU完成。
* PTLAS→BLAS由renderer专用约定管理：DeviceScene持有当前BLAS TRef集合，旧集合经Scene延迟销毁队列在前帧fence后退休，覆盖build和后续trace。
* acceleration structure property query、copy to/from memory与兼容性检查。serialize/deserialize要求compute-capable queue，第一版在graphics queue执行。
* 新增transfer queue角色，优先使用专用copy queue，缺失时回退graphics queue。
* 新增per-queue timeline semaphore、checkpoint waits/signals和跨queue资源退休。
* streaming buffer按需启用concurrent queue-family sharing。

2026-11-22 TFC流送主链路已落地：
* `AsyncStreamer`按checkpoint轮询传输完成，cold geometry/metadata/material/header在Ready后发布；pending payload不可见，替换和过期generation都有独立生命周期保护。正常流送不等待graphics/transfer queue。
* chunk record统一管理host mesh、current/pending payload、representation、generation和驻留状态。VC/TFC切换复用同一几何；hot VC进入TFC前先demote到cold。换出保留host mesh，靠近后异步恢复并重建BLAS。
* MacroMC使用visual范围加一圈mesh-only halo，worldgen在途任务限制为4096并持续按距离投递。静止时8575个registry envelope产生5445个renderer host record，外圈不再卡在`RequestMesh`。
* PTLAS在实例或partition减少时完整重建，空可见集释放旧PTLAS和BLAS引用；partition id通过free list回收。
* 已验证viewer整场景换出/恢复和恢复后的PathTracer；MacroMC跨group移动与远距离传送后均能重新收敛到5445个host record。`mc debug dump`输出VC/TFC、host/resident/pending字节数和逐帧流送计数。
* renderer GPU测试覆盖dedicated/fallback、换入换出、替换、过期上传、在途删除、hot demote和预算恢复；RelWithDebInfo与Debug均2/2通过，Debug RHI resource baseline一致。MacroMC streaming测试14项通过，AsyncStreamer与partition测试分别为2/2和8/8。
* 2026-11-22压力测试先复现了固定任务池耗尽：完成的mesh task被per-chunk `TaskGroup`长期持有。现在消费结果时释放任务句柄，重投递前替换旧group，并将mesh在途数限制为2048；17000次连续mesh回收回归通过。
* 同轮压测发现visual退到mesh-only halo后残留62条renderer host record。现在visual退出会立即排队删除host，registry仍按完整envelope执行grace unload；重新进入visual会标dirty并恢复mesh。
* 最终验证：RelWithDebInfo重复50轮、Debug重复10轮renderer GPU测试全部通过。MacroMC完成240次逐chunk移动、128次边界抖动和8轮远近传送，排空后恰好5445条host record、830条resident record，uploading和各类pending均为0；未出现device-lost、PTLAS、queue-family或上传错误。meshing测试15项通过，应用已关闭。
### 启用Macromc，修复chunk id bug（需要自己分配渲染器上的global chunk id）
如题，因为LFC chunk直接用3d viewer测试估计是吃不住了，得正式启用macromc。
### 为Macromc增加简单 block place / block destroy 功能
测试chunk update streaming全线跑通

### GigaVoxel VC区块光栅迁移至task - mesh shader（per-subchunk culling + subchunk -> multiple meshlets）
这是后面大规模GPU-driven culling的前置
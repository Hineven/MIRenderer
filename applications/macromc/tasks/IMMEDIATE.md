# 最近排期工作

### 动态天空盒渲染
### 验证GigaVoxel TFC逻辑
目前GigaVoxel已有VC逻辑，TFC首轮复用VC的精确几何、逐三角形材质和光栅/RT求值路径。
* TFC固定使用cold geometry，每chunk保留独立BLAS和RT instance。
* TFC按4×4×4 chunk划分PTLAS partition，最多64个chunk共用一个partition，覆盖128×256×128米。
* 后续单独讨论VC/TFC共存、LOD选择、renderer streaming和MacroMC命令契约。

### GigaVoxel 内存—显存流送与异步 RHI 基础设施
设计草稿：[gigavoxel_memory_streaming_rhi.md](../planning/gigavoxel/gigavoxel_memory_streaming_rhi.md)。

当前距离带为VC 0–128m、TFC 128–512m。第一版只流送cold TFC，近场VC保持驻留；host mesh与device payload分离，serialized BLAS作为可丢弃的派生缓存。

近期RHI工作：
* 普通资源退休已改为命令直接引用计数与per-queue timeline completion；每个RHICommand强制实现GetRetainedResources，不再按固定帧数销毁。
* RHIExecute支持显式直接资源列表，DLSS-RR的输入输出纹理由对应submission保活到GPU完成。
* PTLAS→BLAS由renderer专用约定管理：DeviceScene持有当前BLAS TRef集合，旧集合经Scene延迟销毁队列在前帧fence后退休，覆盖build和后续trace。
* acceleration structure property query、copy to/from memory与兼容性检查。serialize/deserialize要求compute-capable queue，第一版在graphics queue执行。
* 新增transfer queue角色，优先使用专用copy queue，缺失时回退graphics queue。
* 新增per-queue timeline semaphore、checkpoint waits/signals和跨queue资源退休。
* streaming buffer按需启用concurrent queue-family sharing。
### 启用Macromc，修复chunk id bug（需要自己分配渲染器上的global chunk id）
如题，因为LFC chunk直接用3d viewer测试估计是吃不住了，得正式启用macromc。
### 为Macromc增加简单 block place / block destroy 功能
测试chunk update streaming全线跑通

### GigaVoxel VC区块光栅迁移至task - mesh shader（per-subchunk culling + subchunk -> multiple meshlets）
这是后面大规模GPU-driven culling的前置
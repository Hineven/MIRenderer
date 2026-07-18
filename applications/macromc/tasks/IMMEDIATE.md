# 最近排期工作

### 动态天空盒渲染
### 验证GigaVoxel TFC逻辑
目前GigaVoxel只有LFC逻辑，接下来需要TFC逻辑。TFC和VC主要区别是分了partition（4x4），其它都差不多。
* 可能需要扩充GigaVoxel的Chunk数据结构，来真正能容纳带LOD的chunk数据。
### 启用Macromc，修复chunk id bug（需要自己分配渲染器上的global chunk id）
如题，因为LFC chunk直接用3d viewer测试估计是吃不住了，得正式启用macromc。
### 为Macromc增加简单 block place / block destroy 功能
测试chunk update streaming全线跑通

### GigaVoxel VC区块光栅迁移至task - mesh shader（per-subchunk culling + subchunk -> multiple meshlets）
这是后面大规模GPU-driven culling的前置
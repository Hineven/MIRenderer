# 最近排期工作

只记当前状态、未解决问题和下一步。已完成的实验与调试记录见 git 历史和 HISTORICAL_LESSONS.md。

### 地形生成管线（qoduck-develop 分支）
设计见 `applications/macromc/planning/TERRAIN_PIPELINE_DESIGN.md`，代码在 `worldgen/`。
* 首要问题：东北 `(150000,-70000)` 的宽高核和两区侧翼的平行细沟。下一个方向是山带尺度的次级构造抬升结构。
* 已否决、不要重复：单调调 K、扩散、routing jitter、平流 stride 和速度、sd8、断层剪切、整段速率差、低收敛带。
* 流程：结构候选先跑主山带 `(-200000,150000)` 和东北两个 100km／100m／stride 2 局部域并目检，两区都改善且水文不回归才改默认，采纳后再跑全域 `--checks`。局部域不能替代部署版水文边界验证，单次耗时不能当成加速比。
* 未开始：低地湖泊的出口问题、离线工具的缓存体积优化、曲流河道、洞穴、植被、矿脉、气象模块；Priority-Flood 仍是单线程。

### GigaVoxel LFC 与 SQLite Archive
设计文档在 `applications/macromc/planning/gigavoxel/`：LFC_RENDERER_CONTRACT.md、CHUNK_ARCHIVE_DESIGN.md。
* 2026-11-26 重写了流送调度和网格规则，热存档下 VC 0.22 s、TFC 1.39 s。测量工具 `tools/macromc_stream_profile.py`。
* 2026-11-26 冷启动：修复了每区块数组扩容被上传循环饿住的问题，app 的 LFC 每帧限额从 64/48 提到 128/128。干净存档下：已发布集里不再有 L10/L11 节点的时刻，修复前六次是 11.2 到 16.0 s，修复后四次是 4.3 到 8.7 s；未就绪节点降到 100 以内的时刻，128/128 四次是 6.6 到 8.7 s，64/48 三次是 10.4 到 10.7 s。过程和测量陷阱见 HISTORICAL_LESSONS.md。
* 未解决：
  * final mesh 等邻居的真值，邻居闭包大时等得久（30 s 内 L5 只建了 76 个）。
  * final LOD 对整格脚印取最大值，provisional 只采格心。平原两者一致，山地 final 更高（东北一次测量：L5 平均高 31 m，L6 高 52 m），同一节点换数据时有台阶。
  * 方块更新只接了一半：读节点会重新比较接触掩码，包含被编辑区块的 LOD 节点没有重新归并（`lfc_generation_service.cpp` 的 `TODO(block update)`）。
  * 冷启动时地面机位的近处仍会闪一小段。修复后逐帧看过一次（干净存档，128/128）：前 21 帧没有几何，随后 4 帧是地面，第 25 到 39 帧里地面和背景交替，其间盖住相机的节点从 L11 逐级降到 L4，第 40 帧起稳定。
  * 冷启动的主上传阶段（约 2.6 到 4.9 s）有 150 到 300 ms 的长帧，三次运行里 64/48 出现 1 到 3 次，128/128 出现 2 到 4 次。来源没有查，候选是每帧的 BLAS 构建、几何堆扩容时的整块拷贝和生成服务的 CPU 占用。
  * 几何堆冷区的初始余量是 2^20 个顶点和 2^21 个索引。这个场景一次冷启动里两者各扩容 4 次（按调试转储里的容量读数）。按代码，每次扩容要求上传会话全部结束，拷贝完成之前新的上传都被挡住。
  * 粗 LOD 的正面命中仍可能与细 LOD 表面不一致，需要 LOD 生成器给出保守的几何误差界。
  * 高机位仍是临时 LOD 的平台状块面（`max_final_level=5`）；长期漫游和完整 final 生成未验收。
  * 世界存档随运行时间增长：请求区域内 L1 到 L5 的 final 节点持续落盘，现在约每分钟 0.5 GB（2026-11-26 重置存档后），没有清理策略。剩余体积主要是两部分：每行 1.28 KB 的边界掩码（空节点也带），以及跨地表节点里未压缩的混合子块（每条约 16 KB）。关闭时的保存背压和内存增长未专门测量。
  * `VulkanSyncPoint::Wait` 超时（代码 2 s，注释写 500 ms）会终止进程。

### 其他
* Debug UI：Console 文本输入和其余按钮未逐项检查；bypass 和 `MACROMC_ENABLE_DEBUG_UI=OFF` 构建在 renderer 编译阶段失败。
* 待讨论：VC/TFC 共存、LOD 选择、renderer streaming 和 MacroMC 命令契约。
* 待做：block place / block destroy（测试 chunk update streaming 全线跑通）；VC 区块光栅迁移到 mesh shader（大规模 GPU-driven culling 的前置）；动态天空盒渲染。

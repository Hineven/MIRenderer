# 最近排期工作

只记当前状态、未解决问题和下一步。已完成的实验与调试记录见 git 历史和 HISTORICAL_LESSONS.md。

### 路线图

按下面的顺序推进。2026-12-05 更新：已经完成的项目不再列在这里，它们的状态记在下面各自的节里。

近期：

0. 远景 GI 增强：
   * a. 已完成（2026-12-06）：GI 和表面漫反射直接光迁到 RenderSpace，世界缓存的 tile 锚在世界坐标上，不需要随 snap 滚动。见「GI 与表面直接光迁到 RenderSpace」，仍留在世界空间的路径列在那一节。
   * b. 然后优化 GI 的 hash grid cache（近场），并改造远场 GI 的辐射缓存。远场现在没有单独的辐射缓存结构。需要讨论。已经定下的远场路线见「远场 GI 路线」，近场缓存的现状和问题见「HashGrid 缓存的可视化与现状检查」，按距离分档的统计见「HashGrid 缓存的分档统计与两处修复」，方向键（默认是六个面加法线均值）和它的两个开关见「方向键的两个开关」，tile 的分区寿命和上限见「分区的 tile 寿命和上限」。
   * c. 已完成（2026-12-06）：GI 命中点的 RIS 里去掉了平行光，太阳单独一项，走级联阴影贴图，可见性是 8 步自适应的 light march。viewer 里 GI 能量与原来的做法一致。macromc 的山地里贴图通路比光追高约 1.2%，一半左右来自深度偏置，原因和数字见「GI 命中点的太阳改走阴影贴图」。表面直接光在 shadow map 通路上已经把太阳拆了出去，RIS 通路没有改，见「太阳阴影降噪通道」。
   * d. 基于 hash grid cache 的光照需要增强到无限次弹射。需要弄清 AMD GI 1.2 / 1.3 是怎么做的，对比差异，作为参考。
1. 流体方块支持。需要新增液体 state、meshing 和相关渲染。
   * 首先修 macromc 侧的流体 meshing 策略。
   * 为 renderer 增加统一的、基于物体距离排序的半透明物体渲染通道：draw command 收集、culling、GPU 排序、alpha 混合光栅化。现在没有这条通道。
   * 流体相关物体动得很快，区块 meshing 可能要和普通的区块几何分通道存储：只有流体流动时不用更新整个子块，只更新流体这部分的子块网格数据。这需要升级 renderer 侧的存储协议和 macromc 与 renderer 之间的区块更新协议。
   * 现状：方块类里已有 `kLiquid`，mesher 把每个子块网格的三角形按类排成连续段。2026-12-07 之前，含非 opaque 三角形的子块（树叶、水）走 alpha 测试的 masked 管线，没有混合和排序，见「GigaVoxel LFC 与 SQLite Archive」。2026-12-07 的代码把水分到了单独的液体层，已经构建并在 app 里跑通，见「半透明管线与水渲染」。更新是整块重新网格化。一次测量里海水区域的三角形有 91% 是液体，见「Jolt 接入」。
   * 2026-12-06：材质分类和 UE、MC 的做法整理在 `planning/gigavoxel/TRANSLUCENT_PIPELINE_PLAN.md`。分类是 opaque、masked、translucent，translucent 分反射型（液体，走类似 deferred 的专门过程）和非反射型（染色玻璃，forward 混色）。按这个分类，上面第二条的排序通道可以缩小。2026-12-07 定下了设计（那份文档的第 2 节），第 1、2 步已经实现并跑通，状态见「半透明管线与水渲染」。

中期：

2. 发光物体增添（萤石、火把等）。需要增强现有管线里基于 RIS 和光网格的直接光照以及它的降噪系统。需要仔细讨论。
3. 方块增添和地形生成算法增强。地形生成现在有两个问题：山脉等结构的尺度过大，重复度太高，可玩性较低；没有 decoration 步骤，生成后的平原地形上没有任何植被。需要增加草方块和一些单格的花朵方块，然后强化地形生成算法：先拿 2D 图快速试验，稳定后开始正式实验。现状见「地形生成管线」。
4. 云渲染大幅增强。现在云只覆盖原点 10 km 的范围，渲染质量也较差。参考 UE 的相关扩展、模拟飞行、GIS 等云渲染算法做全面升级。代码在 `mi/renderer/renderer/r_cloud.cpp` 和 `mi/renderer/shaders/` 下的 `Cloud.hlsl`、`CloudTemporal.hlsl`、`CloudUpscale.hlsl`。

中远期。第 5 到 10 条需要深入讨论，之后再谈：

5. macromc 加入天气系统，并驱动云和大气渲染。
6. 雨水和雪花渲染，降雨和降雪的地表贴花系统。
7. 方块破坏的粒子特效，驱动 renderer 侧增加 GPU 粒子系统。
8. macromc 侧增加 Entity 系统，并增加玩家角色的渲染，用来驱动 renderer 侧增加 SkinnedMesh 支持。
9. 掉落物 Entity 系统，驱动物理引擎和渲染的结合效果测试。
10. BlockEntity 和 Inventory 概念在 macromc 侧的引入。

Jolt 接入（2026-12-04 实现。新增目录 `applications/macromc/physics/` 和 `cmake/vcpkg-overlay/`，新文件 `tests/macromc/voxel_physics_test.cpp`）：

* 范围：视觉包络里已网格化的区块，只做 CPU 射线拾取，没有模拟。`PhysicsSystem::Update` 没有被调用，静态 body 加入后直接查询。
* 方块分类：`registry/types.h` 的 `enum class BlockClass : uint8_t { kOpaque, kMaskedSolid, kLiquid, kCount }`，`BlockDefinition::block_class`，`kSolidBlockClassMask` 和 `BlocksMovement()`。水是 `kLiquid`，橡树叶是 `kMaskedSolid`。`GreedyMesher` 把每个子块网格的三角形按类排成连续段，`VoxelMesh::GetTriangleCount(cls)`、`GetFirstTriangle(cls)` 给出各段，`opaque` 由计数推出。说明在 gigavoxel_transparent_materials.md 第 10.5 节。
* 模块 `macromc_physics`（`include/physics/voxel_physics_world.h`，公开头文件不出现 Jolt 类型）：`VoxelPhysicsWorld::SetChunkMesh / RemoveChunk / RayCast / Maintain`。每个子块的每个类一个 `MeshShape` 静态 body。固态类和其余类各在一棵广相树里，射线带类掩码，只进入点名的树。准星查询只带 `kSolidBlockClassMask`；水要由点名 `kLiquid` 的查询才能到达。所有方法在 gameplay 线程调用。
* 双精度：Jolt 以 `JPH_DOUBLE_PRECISION` 构建，body 位置和射线原点是 double 世界坐标，没有做原点 snap。vcpkg 的官方端口不带这个选项，仓库里放了 overlay 端口 `cmake/vcpkg-overlay/joltphysics`，安装步骤在 AGENTS.md。`physics/CMakeLists.txt` 在配置期检查 `Jolt::Jolt` 的 `INTERFACE_COMPILE_DEFINITIONS`，缺少宏时报错并给出命令。本机 vcpkg 里现在是双精度版本，换回官方版本用 `vcpkg remove joltphysics:x64-windows` 再 `vcpkg install joltphysics:x64-windows`。
* 实现里的几个决定：Windows 上 Jolt 走私有堆（默认分配器是 CRT 堆，其他线程分配时形状构建的尾延迟明显变大）。上一次 `OptimizeBroadPhase()` 之后加入的 body 每次射线都会被线性扫一遍，`Maintain()` 在未优化 body 达到 8,192 个或最旧的等满 5 秒时优化一次，有单独的计时器 `physics.broad_phase`。body 上限 65,536，达到后跳过该区块余下的子块并告警一次。
* app 接入：S2 收到网格结果时放进 `pending_collision_` 并推入 `collision_queue_`（和网格、上传队列同一个 `StreamWorkQueue`，近处优先）；S0 卸载区块时移除 body；S4 按 `r.physics.collision_budget_ms`（默认 1.0）逐 tick 构建，然后发 5 m 的准星射线，结果在 `GetPickSnapshot()`。指令 `mc player pick` 打印命中的方块、面法线、距离、类和放置位置，`payload_json` 给脚本用。`get_streaming_stats` 的 gameplay 段增加 `physics_chunks`、`physics_bodies`、`physics_pending`、`physics_unoptimized`、`physics_slowest_chunk_us`、`physics_slowest_shape_us`。
* 测试：`tests/macromc/voxel_physics_test.cpp` 12 个用例（各个朝向的法线、忽略背面、树叶默认可达、水只能点名到达、250 km 处贴着方块边的射线、跨子块和区块边界的射线、替换和移除、世界反复创建销毁）；`greedy_meshing_test` 增加了按类分段的用例。
* app 里的测量（`%TEMP%\mi_pick_smoke.py`，每个数字来自一次运行，机器共享。测于写入模型改造之前，改造后的排空时间和帧时间见「方块放置和破坏」的「网格派发停滞」）：
  * 出生点：进入世界 0.1 秒后有碰撞几何，队列 1.7 秒排空，1,089 个区块、4,356 个 body，最慢的区块 198 µs。
  * 传送约 8 km 到陆地：0.39 秒后有命中，队列 3.8 秒排空，7,619 个 body。传送后的约 16 秒里 S4 mean 0.31 ms、max 9.3 ms，`physics.broad_phase` max 1.65 ms；帧时间 p50 15.7 / p99 77.0 / max 113.2 ms，1% low 10.3 fps，之后稳定的一段 p50 14.5 / p99 31.6 / max 40.0 ms，1% low 29.3 fps。
  * 海水区域（水深 31 m）：18,490 个 body，队列 10.8 秒排空。独立基准数过同一片（半径 2 个区块）的网格：液体 63,150 个三角形、opaque 6,266 个，液体占 91%，每个液体子块 mean 210、max 410 个三角形。排空时间长和水的三角形多相符，这部分构建目前没有消费者。
  * 准星：出生点往下看命中脚下的草方块，距离 1.16 m，放置位置是眼睛那一列。水深 5.3 m 处，水面以上 2 m 往下看没有命中；水面以下往下命中水底的沙（距离 4.70 m），往上看没有命中。水深 31 m 处潜到水底上方 3 m，往下命中沙，往上看没有命中。
* 未解决：
  * S4 的最大值超出预算（多次运行 1.6 到 12.8 ms）。构建工作本身在预算加一个区块之内，超出部分和 gameplay 线程被打断相符：一次带线程周期计数的运行里，墙钟 1,158 µs 的形状构建只用了约 32 µs 的 CPU 周期。把 gameplay 线程提到 `THREAD_PRIORITY_ABOVE_NORMAL` 的一次运行里，S4 在出生点和传送后的最大值都是 1.1 ms；S0、S2 和整个 tick 的最大值没有变化（S0 max 74 ms，`tick.total` max 78 ms）。这行改动没有留在仓库里，要不要采用待定。
  * S0 在传送后的约 16 秒里 mean 7.4 到 7.7 ms、max 60 到 92 ms，S2 max 13 到 22 ms。预算为 0、不建 body 的运行里也有同量级的最大值（S0 max 77 ms，S2 max 25.5 ms）。来源没有查。
  * 传送后 15 秒内退出会挂在 `RDGShaderLibrary::Deinit()`：物理整条关闭时 6 次里复现 6 次，不传送的 2 次正常退出。来源没有查，记录在 HISTORICAL_LESSONS.md。
  * 广相优化的时机（8,192 个或 5 秒）是经验值，没有按帧时间分布调过。
* 没有做：按子块更新碰撞几何（区块重新网格化后是对整个区块再次 `SetChunkMesh`，重建它全部的 body，改一个方块的代价是整块）；点名液体的查询在游戏逻辑里的使用。放置和破坏见下一节。独立基准的数字移到了 HISTORICAL_LESSONS.md。

方块放置和破坏（2026-12-04 实现最小版本；2026-12-05 加了滚轮切换的手持方块列表）：

* 写入模型：gameplay 线程对驻留区块有读写权，`EditBlock` 原地 `SetBlock`，区块对象在驻留期间身份不变。离开 gameplay 线程的读者读副本，副本由 tick 里的区块读阶段统一产出。
  * 内容版本：`ChunkData::GetContentVersion()`，`SetBlock` 和 `Fill` 每次加一，`Clone()` 带上。副本按「来源对象加内容版本」判断是否仍然有效。
  * `ChunkReadStage`（`world/chunk_read_stage.h`，gameplay 线程专用）：`Request` 登记，下一次 `Publish` 服务；`Acquire` 返回当前副本，没有就登记并返回空；`Refresh` 丢掉副本并重新登记，副本不齐的读者用它把整套再要一遍；`Publish(budget)` 按登记顺序复制，每 tick 最多 budget 个区块，同 tick 的所有派发共用一份；卸载时 `Forget`。区块不驻留或超出预算的请求直接丢掉，读者下次再要。表里最多留 4 倍预算的副本（至少 64 个），超出时丢最早发布的。副本持有来源的 `TRef`，来源的地址不会被别的区块占用。
  * tick 编排：S0（streamer 装卸、`Forget`、LFC tick）→ S1（编辑）→ S1b `StageS1b_ChunkReads`（`QueueMeshRequests` 把脏集变成网格请求，`PlanMeshReads` 登记可派发的网格要读的区块，`Publish`）→ S2（收割网格结果、派发。派发循环由近到远：副本不齐的网格把所需区块整套重新登记，待发布的请求数到网格份额就停止这一轮，后面的条目下一个 tick 再到）。cvar `r.stream.chunk_read_budget` 默认 128，S2 最多登记到其中的四分之三，其余留给下一个 S0 登记的 LFC 单位；S0 没用完的部分由 `PlanMeshReads` 用整个预算补上。`get_streaming_stats` 的 gameplay 段多了 `chunk_snapshots_published`（上一个 S1b 复制的个数）、`chunk_snapshots_pending`、`chunk_snapshots_total`；profiler 里有 `stage.S1b_chunk_reads`。
  * 网格派发停滞（2026-12-05 修正）：写入模型改造之后，出生点的网格派发在进入世界约 2 秒后停住。一次运行里 `mesh_requests` 停在 7,249，在飞的网格是 0，每 tick 照常发布 128 份副本。原因有三个，逐个修掉之后才恢复。
    * 按单个区块到相机的距离由近到远复制。离开相机约 25 个区块以内的一圈只有一百来个区块，能凑齐；以外的 4,770 个网格一直等着。远处一圈有一百五十多个区块，一个网格要的三圈要 6 个 tick 才发得完，而副本表只留 4 个 tick 的量，最早的 inside 邻居先被逐出。现在按登记顺序发布：S2 沿网格队列由近到远，一个网格的七个区块连着登记。
    * S2 登记到份额就停之后，等更远邻居的网格把份额占满。一个区块在遍历到它时才登记进 `ChunkMeshingContext`，排在后面的邻居要到下一轮才轮到。`RequestMesh` 原先边检查边取副本，走到没登记的邻居才返回，前面几个缺的副本已经登记了出去。一次跟踪里是一排 z=176 的网格在等 z=175 的邻居，十几个这样的网格就用完了 96 的份额，遍历每 tick 都停在它们身上，那些邻居永远轮不到。现在邻域没登记齐的网格什么都不登记，这一轮能走到它们等的邻居。
    * 副本年龄错开的网格凑不齐。一个网格的副本跟着别的网格的集合发布，彼此差一个 Publish；表满以后每 tick 逐出最旧的一批，补上缺的那一个时，下一个最旧的又被逐出。现在 `RequestMesh` 发现副本不齐就把七个区块整套重新登记（`ChunkReadStage::Refresh`），下一次 `Publish` 一起复制；`PlanMeshReads` 也只登记邻域登记齐的网格。
    * 回归用例：`world_test` 的 `MeshesOnAWideRingAllGetTheirChunks`、`RefreshAsksForTheChunkAgain`；`greedy_meshing_test` 的 `AMeshWhoseCopiesCameOnePerPublishIsAskedForAsAWhole`、`MeshesWaitingForAFartherNeighborLeaveTheRequestsToOthers`。后两个去掉对应的修正会失败：分别是 8 个 tick 和 80 个 tick 内一个网格也没有派发。
    * 修正后的测量（`%TEMP%\mi_stream_settle.py`，两次启动，数字来自第二次，机器共享）：从连上 app 算起，出生点的网格请求第 1 秒是 4,934，约 5.6 秒归零，第 7.7 秒判定排空（要求队列空 2 秒），物理区块 1,089 个；传送约 8 km 到陆地后 6.8 秒排空，物理区块 1,164 个。帧时间：出生点流送期间 574 帧 p50 3.05 / p99 109.0 / max 148.6 ms，1% low 7.5 fps；传送后的流送期间 325 帧 p50 9.97 / p99 126.6 / max 152.3 ms，1% low 6.9 fps；排空后各取 8 秒，出生点 p50 10.82 / p99 35.88 / max 61.71 ms，1% low 24.1 fps，传送后 p50 9.72 / p99 30.07 / max 42.0 ms，1% low 29.3 fps。流送期间的长帧没有归因。改造前只有物理队列的读数（出生点 1.7 秒、传送后 3.8 秒排空），口径不同，不能直接比较。
* 异步读者：
  * VC/TFC 网格：`ChunkMeshingContext` 不再持有区块的 `TRef`。`RequestMesh` 从阶段取中心和六个面邻区块的副本；中心含液体时再取四个上斜对角区块，因为水平邻居顶格的形状要读它上方的方块。缺任何所需区块就不派发：邻域没登记齐时不登记请求，副本不齐时把所需区块整套重新登记，见上面的「网格派发停滞」。worker 的快照里缺区块时任务显式失败（`ChunkMeshingContext::Failed`），S2 重新请求这个网格。
  * LFC：Chunk 单位对驻留区块 `Acquire` 一个副本，拿不到就留到下一个 tick，所以 LFC 第一次读一个区块晚一个 tick。`HarvestWork` 和 `RequestExactLoad` 交给注册表的是 `Clone()`，节点数据和注册表的区块不再互为别名。接触面的掩码由 gameplay 线程在发射前算好放进 `ExactFaceCache`（`EnsureExactFaceMasks`，每 tick 最多 256 个面，超出的单位推迟一个 tick）；面上有区块不驻留时单位不发射。worker 只读缓存，读不到掩码时这个单位作废（`WorkResult::retry`）并重新规划。编辑时 `RefreshExactChunkMasks` 当场用新内容重算该区块的六个面。缺邻区块或缺掩码时都不按空气算：多出来的面既要 mesh 也要光栅化。
* 一个 tick 内的合并：`tick_edited_chunks_` 是坐标集合，S1 末尾 `CommitBlockEdits()` 对每个编辑过的区块通知 LFC 和存档各一次。脏标记在编辑时插进 `dirty_set_`，重复插入不累计。控制台指令在 gameplay 线程上直接调用 `EditBlock`，和左右键走同一条路径。
* 重新网格化：整块。`ChunkStreamer::MarkBlockEdited` 把方块所在区块插进 `dirty_set_`；方块落在区块面上时，再插那个方向上已就绪的面邻区块。之后是现有的 S2 请求、网格、上传、渲染器同 id 整块替换、S4 重建碰撞。
* 存档：`LFCGenerationService::SaveExactEdit` 用比已有版本高的版本号保存（`content_revision`、从存档装入的版本、本会话上次编辑保存的版本三者取最大再加一），并从 `archive_exact_installs_` 去掉该坐标，绕过「本版本从存档装入，不用再存」的跳过分支。
* 操作：右键在准星方块的前面放手持方块，目标必须是空气；左键把准星方块设成空气。准星取上一个 tick S4 的拾取结果。手持方块是一个固定列表里的一项（`macromc_app.cpp` 的 `kHandBlockNames`，现在是 `grass`、`oak_fence`），滚轮每滚一格走一步，循环，状态栏有 `hand` 一项。指令 `mc world place [x y z] [block]`、`mc world break [x y z]`、`mc world setblock <x y z> <block>` 在 gameplay 线程执行。`place` 和 `break` 不带坐标时用准星，`place` 不带方块名时放手持方块。`setblock` 替换任何方块，`air` 清除，坐标和方块名都要给。`mc player hand [next|prev|block]` 也在 gameplay 线程执行，不带参数时打印手持方块，和滚轮走同一个 `HandSelector`。ZMQ 上的回复只有 queued，结果读 `get_streaming_stats` 的 gameplay 段：`block_edits_applied`、`block_edits_rejected`、`block_edit_commits`、`last_block_edit`、`last_block_edit_tick`、`last_block_edit_reject`、`held_block`。拒绝的理由有四种：超出世界高度、区块没有加载、目标不是空气（只有 `place` 要求）、方块已经是目标方块。
* 脚本要注意的三件事：app 启动时菜单是打开的，gameplay 输入关闭，用鼠标之前先 `mc menu off`；`mc player face` 要下一个 tick 才作用到拾取结果，紧跟着读的 `mc player pick` 是旧视角的；gameplay 线程指令的结果只在日志里。
* 测试：`world_test` 的 `ChunkDataContentVersionAdvancesWithWrites` 和 `ChunkReadStageTest` 的 10 个用例；`streaming_test` 的 `BlockEditMarksTheChunkAndTheTouchedFaceNeighbourDirty`、`EditedChunkRemeshesFromTheEditedChunk`（原地编辑：注册表指针不变、新网格含新方块、编辑前取的副本内容不变）；`greedy_meshing_test` 的夹具带阶段，另有两条派发停滞的回归用例（见上）和上斜对角区块的 `LiquidStripAtAnUpperSideEdgeNeedsTheDiagonalChunk`。`macromc_lfc_headless` 多一个可选参数 `[exact_radius_chunks]`：给出时在开跑 10 拍后通过注册表一次性加载相机周围的精确区块，走到采纳驻留区块、把叶子交给注册表、gameplay 线程填掩码这三条路径；不给时和以前的运行可比。这些路径在 profiler 里有计数器：`lfc.chunk.adopted`、`lfc.chunk.handed_over`、`lfc.exact_masks.computed`、作废重试 `lfc.unit.retried`，计时器 `lfc.exact_masks`。
* app 里的测量（`%TEMP%\mi_edit_smoke.py` 三次启动，`mi_edit_visual.py` 多视角；每个数字来自一次运行，机器共享）。下面的数字测于写入模型改造之前，当时编辑还是写时复制；改造后没有在 app 里重测，只跑了 headless 的 LFC 回归（冷启动所有可见节点 38.3 秒到位，改造前 41.3 秒；`lfc.unit.retried` 为 0），编辑由人工验证：
  * 出生点准星处放置：指令到 `block_edits_applied` 0.013 秒，到准星命中新方块（距离 0.163 m）0.014 秒，到渲染器里该区块的 host 和 device revision 变化 0.012 秒。破坏后准星回到原来的方块 0.015 秒。导出的颜色图里，放置后整幅是新方块的顶面，破坏后回到放置前的样子。
  * 放置前后各约 2 秒的帧时间：之前 168 帧 p50 13.1 / p99 30.0 / max 36.5 ms，1% low 27.4 fps；之后 181 帧 p50 11.6 / p99 31.7 / max 32.8 ms，1% low 30.5 fps。之前那段紧接着进入世界后的流送，不是安静基线。上一次运行是之前 p50 12.7 / p99 47.5 / max 56.6 ms，之后 p50 12.1 / p99 33.7 / max 37.6 ms。
  * 鼠标：`mc menu off` 之后用 PostMessage 投递右键、左键、右键，三下都被读到：到 `block_edits_applied` 0.009 / 0.007 / 0.006 秒，到准星变化 0.012 / 0.013 / 0.013 秒。
  * 区块面：在 local x = 31 的一列放置，本区块的 revision 0.050 秒后变化，+x 邻区块 0.013 秒后变化（1 到 2）；破坏时邻区块再变一次。斜视图里是一个完整的方块和它投在地上的长阴影。放置再破坏之后，和一次没有编辑的启动从同一视角导出的图相比，整幅平均差 0.47/255，只有远处地平线上的 15 个像素超过 24；内部方块的同一比较是 0.34/255。
  * 存档：第一次启动 12 次提交，出生区块的记录从版本 2（973 字节）到版本 14（1,168 字节）。重启后准星命中那块草，`lfc_exact_hits` 4,803。用显式坐标再破坏它，这个从存档装入的区块照常保存；第二次重启后准星回到原来的地面。
  * 传送约 8 km 后 0.24 秒放置，当时队列里有 1,078 个网格在飞、1,385 个网格请求、564 个待上传：0.023 秒生效，0.151 秒后准星命中新方块，流送 11.1 秒排空，之后 5 秒准星一直停在新方块上，导出的图里是完整的方块顶面和阴影。破坏后准星 0.039 秒回到原来的方块。这一次启动在传送后被直接结束，没有走正常退出。
  * 脚本对存档的保护：只读出并写回被编辑的精确区块记录（两个区块），写回后的版本号和字节数与运行前一致。
* 没有做：
  * 每次编辑重新网格化并重传整个区块（32×64×32），面邻区块跟着重传；Jolt 那边同样重建该区块的全部 body。子块级的渲染更新（`UpdateSubchunk_Async`，热区块）留给后续。
  * 被编辑区块自己的 L0 节点和包含它的上级 final 节点不会重新归并，存档里的 LOD 记录也不更新（`lfc_generation_service.cpp` 的 `TODO(block update)`），远处的 LOD 保持改动前的形状。
  * 方块选择只有滚轮切换的手持列表，没有物品栏和 UI；选中框还是整个格子，不跟模型形状。放置只要求目标是空气，没有和玩家体积的检查，没有保护规则和撤销。
  * 网格任务的副本是整块的。mesher 只读面邻区块贴着公共面的一层，邻区块可以只复制这一层；LFC 的采纳同理。先看预算 128 下 S1b 的耗时，有必要再做。
* 未解决：
  * 新方块的阴影要过一会儿才出现。斜视图里放置后按固定间隔取帧，阴影区变暗量占最终变暗量的比例：0.06 秒 0.01，0.46 秒 0.28，0.84 秒 0.55，1.24 秒 0.76，1.61 秒 0.88，2.5 秒 0.98。破坏后阴影消失得快：0.45 秒剩 0.21，0.85 秒剩 0.06。几何、准星和碰撞都是几十毫秒内更新的，只有阴影滞后。这是 denoiser 的问题，暂时不处理。
  * 网格派发的上限是每 tick 的复制预算：128 份副本，一套七个区块，约 18 个网格。流送期间排空的快慢由它决定，这个值没有按帧时间分布和最慢帧调过。

选中框（2026-12-05 实现）：

* 渲染器的接口是 `RendererView::AddForwardPass`。应用在 view 上登记 `RendererViewForwardPass`（参数是 view、builder 和 `RendererViewForwardStage` 的 `std::function`），`Renderer::Render` 在 forward 静态网格之后、overlay 合成之前按登记顺序调用，交出 overlay 的颜色（线性 `kR8G8B8A8_UNORM`，已清空，用 `kLoad` 接着画）和 `G_depth_`（reversed-Z，只测试不写）。这一段在 TAA 和 tonemap 之后，画的内容不进时间累积，尺寸是 film 尺寸。应用着色器用 `SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)` 绑定 view，结构体来自 `shaders/shared/SharedView.hlsl`。游戏自己的效果写在应用里，渲染器只提供这个阶段和这两张图。
* macromc 的实现：`applications/macromc/shaders/SelectionBox.hlsl`、`src/selection_box.h/.cpp`。一次 draw 72 个顶点（12 条边各 6 个），没有顶点缓冲。每条边在屏幕空间挤成固定像素宽的带，clip 空间的偏移乘 `w`；一端在相机后方时，沿这条边的齐次直线把它挪到 `w = 1e-4`，带朝消失点的方向延伸；两端都在后方或者边正对相机时不画。片元按到带中心的距离做解析抗锯齿。深度作为附件做 `kGreater` 测试，不写；alpha 混合进 stage 的颜色。
* 接入：`InitRenderer` 里登记一个 pass，`r.selection.outline`（默认开）打开且拾取有命中才画。盒子是 `hit.block` 到 `hit.block + 1`，每侧外扩 0.002 m；黑色，alpha 0.4；宽 `max(1, round(2 × 短边 / 1080))` 像素，1080p 下是 2。
* 导出图（`%TEMP%\mi_selection_smoke.py`、`mi_selection_turn.py`，只传送和转视角，每个姿态开关 cvar 各导出一帧）：框套在 `mc player pick` 报告的方块上，地形挡住的边不显示；转 10°、30°、−30°、60° 后框跟到新的方块；朝天空和关闭 cvar 时没有框。`color`、`backbuffer` 和 `overlay` 三个通道里都有框，`overlay` 里只有 alpha 变化。贴近地面 0.15 m 向下 45° 看时，顶面的两条近边在画面顶部呈「Λ」，位置和按相机位姿算的投影一致。
* 没有做：拾取在 gameplay tick 的 S4 里算，框落后相机最多一个 tick，快速转视角时晚一拍换格；没有准星；只有盒子，没有通用的线段或调试绘制列表。

方块模型与栅栏（2026-12-05 实现。新文件 `registry/include/registry/block_model.h`、`registry/src/block_model.cpp`、`gameplay/include/gameplay/hand_selector.h`）：

* 机制（通用，不针对栅栏）：`BlockDefinition::shape_set` 非 0 的方块有模型。模型是一组轴对齐的盒子（`BlockModelBox`，1/16 格）。生成器去掉被同模型其他盒子挡住的面，得到 `BlockModel`：一组 `BlockModelQuad`，角点从正面看逆时针。一个形状集（`BlockShapeSet`）有多种变体，由形状键选：`kSingle` 一种；`kHorizontalConnections` 是 4 位连接键（北 1、东 2、南 4、西 8）。`MakeCrossCollisionShapes` 是十字连接这一族的参数化生成器（一根柱子，加上每个连通方向的一组横杆），栅栏、墙、玻璃板共用。
* 连接关系：`BlockDefinition::connection_group`（同组相连）和 `connects_to_solid_faces`（也连接到朝向它的面实心的邻居）。`BlockRegistry::Connects(block, neighbour, face)` 是规则本身，`ComputeShapeKey(block, north, east, south, west)` 由四个水平邻居算键。格子里不存任何东西。编辑的传播用现有机制：`MarkBlockEdited` 把被编辑方块触碰到的边界邻区块一并标脏，重网格是整块的，邻居格子的形状随重网格更新。`streaming_test` 原有的 `BlockEditMarksTheChunkAndTheTouchedFaceNeighbourDirty` 覆盖了这条规则。
* Meshing：`GreedyMesher` 多一个构造参数 `GreedyModelMode`。
  * `kModel`（默认；精确区块和 LFC 的 L0 节点）：立方体扫描跳过有模型的格子，`MeshBlockModels` 按形状键取出四边形，以块内的小数坐标发出，不焊接。落在格子边界面上的面被邻居挡住时不发，等价于原版的 `cullface`（柱子的上下两面、横杆的外端面）。
  * `kUnitCube`（LFC 的 L1 以上）：有模型的方块按实心整格走立方体路径。
  * 子区块的调色板里没有模型方块时整段跳过。
  * 着色器没有改：法线由三角形绕序算，UV 由块内坐标算，原版栅栏模型的 UV 也是按世界坐标取的。
* 橡木栅栏：`oak_fence`，id 11。柱子 [6,0,6]–[10,16,10]，每个连通方向两根横杆 [7,12,0]–[9,15,9] 和 [7,6,0]–[9,9,9]，是原版 26.4 的坐标。不透明类，`face_solid` 全 false（不遮挡邻居的面），`mergeable=false`。三角形数：孤立 12，每个连通方向加 20。贴图是 `AtlasTiles::kOakPlanks`（槽 16，`oak_planks.png` 取自原版资源）。碰撞体就是网格，高 1 格；原版是 1.5 格，现在没有玩家物理。
* LOD：`BlockDefinition::lod_opacity` 是 LFC 折叠的优先级，数值照 Voxy（`Mapper.StateEntry`）：实心整格 15，树叶 15，水 1，栅栏 0。`LodSimplifier::BuildParent` 在非空气的候选里取 `(lod_opacity << 3) | 角点分` 的最大值。空气不参与，所以只含栅栏的折叠保留栅栏。`LodMesher` 持有两个 mesher：L1 以上把栅栏画成不透明整格，L0 节点是没折叠过的精确数据，画真实形状。边界掩码和 `IsSolidThroughout` 都只认 `id == air`，和「按不透明整格存储」一致，没有改。`kLodSimplifierVersion` 5 到 6。
  * 行为变化：水和实心方块落在同一个折叠里时实心方块胜出，以前是平局按角点定。海岸线一带的 L1 以上更实。
  * 栅栏线在 LFC 接管处（约 500 m 外）变成不透明的格子，格子边长随距离从几米涨到十几米，和其它单格薄结构一样。
* 测试：`registry_test` 加 5 条（栅栏的定义、`lod_opacity`、连接规则、形状键、生成器的面数和朝向）；`greedy_meshing_test` 加 6 条（孤立的柱子、被实心邻居挡住的面、跨区块相邻的两根栅栏互相连接、不连树叶和水、整子区块的栅栏不被提前返回跳过、单位立方体模式）；`lod_test` 加 3 条（折叠先比 rank、只含低 rank 方块的折叠、L0 节点画模型而 L1 画立方体）；`player_entity_test` 加 4 条（`HandSelector`）。
* 实机记录（`%TEMP%\mi_fence_visual.py`，一次运行，开着验证层。app 从 `%TEMP%\zcode_scratch\fence_run\work` 启动：世界存档和配置都相对当前目录，所以是一次性世界，没有碰真实存档；ZMQ 端点是 25978）：
  * 一次性世界从头生成宏观地形。连上 RPC 后 225 秒流送排空（`stream_age_ms` 8,002 时队列静默 2 秒），物理区块 1,089 个。
  * 出生点上方搭了 16×12 的石头平台，上面摆了栅栏线、L 形、孤立柱子（上面压一块石头）、两块石头之间的栅栏、贴着树叶的栅栏和贴着原木的栅栏。平台的 192 次和场景的 21 次放置全部生效，没有拒绝。
  * 导出图四张（`fence_run\fence_*.png`）。柱子和两根横杆的形状正确；L 形拐角的格子向两个方向伸臂；贴着实心方块和原木的栅栏伸臂，臂的端面被剔除；贴着树叶的只有柱子；石头下面的柱子和压在柱子上的石头正常；阴影是细柱和横杆的形状。选中框还是整个格子。
  * 手持：启动时 `held_block` 是 `grass`，`mc player hand next` 后是 `oak_fence`，再执行一次回到 `grass`；`mc player hand stone` 被拒绝，保持不变；`mc player hand oak_fence` 选中。准星对着平台，不带方块名的 `mc world place` 放下的是 `oak_fence`；`mc world place pick pick pick stone` 放下石头。
  * 没有确认的：状态栏的 `hand` 一项只确认了数据来源（`held_block`），导出图里没有 UI，没有截图；真实的滚轮事件脚本注入不了，只验证了它调用的 `HandSelector::Scroll`（单元测试）和同一个 `Step`。
  * 验证层：10 条错误全部是 `VUID-VkRayTracingPipelineCreateInfoKHR-layout-07990`，见「其他」；都在启动时，放置栅栏之后（带模型几何的 BLAS 构建）没有验证错误。
  * `mc quit` 后 2.8 秒正常退出，退出码 0。
* 没有做：栅栏门、含水、1.5 格碰撞、按模型画选中框、Voxy 那种按方向烘焙模型贴图的做法、世界生成；编辑传不到远处 LFC 的已有缺口。
* 未解决：
  * L0 LFC 节点边缘的栅栏会朝未加载的邻居伸出臂：`LodVoxelSource` 对缺失的接触按石头算。只在精确区块没覆盖、L0 节点被直接画出来时出现。
  * 塞满栅栏的子区块是 356,352 个三角形、712,704 个顶点，单元测试里网格化约 20 ms。栅栏线不受影响（每个格子 52 个三角形）。

半透明管线与水渲染（2026-12-07 已跑通液体层光栅、折射和均匀散射。第一阶段是液体层的光栅、TAA 和合成，水不带光照。设计和决定见 `planning/gigavoxel/TRANSLUCENT_PIPELINE_PLAN.md`，实现状态记在它的第 11 节）：

* 工具链：VS 2022 在 2026-12-06 被卸载后改用 VS 2026 Insiders（MSVC 14.52）。构建目录的 CMakeCache 和 `%TEMP%\zcode_build_targets.bat` 都指向新工具链。仓库里的 `build_with_msvc.bat` 和 `build_macromc.ps1` 还指向 VS 2022，没有改；构建目录里留有两个 `*.vs2022.bak`。
* 分类（`registry`）：`BlockClass` 加 `kTranslucentSolid`，排在 `kMaskedSolid` 之后、`kLiquid` 之前，计入 `kSolidBlockClassMask`。`IsBinaryBlockClass` 和 `kBinaryBlockClassCount` 给出进深度缓冲的两类。水的 `mergeable` 是 true，水与水相贴的面剔除。新方块 `glass`，id 12，masked，`mergeable=true`，贴图槽 17，`glass.png` 取自 26.4 的资源。`white_stained_glass`，id 13，translucent，贴图槽 18，straight RGBA；translucent 禁止 greedy 扩展，但保留同种方块的内部共面剔除。手持列表是 `grass`、`oak_fence`、`glass`、`white_stained_glass`。
* 海平面 512（`worldgen/include/worldgen/macro_terrain.h` 的 `sea_level_m`，`ui/src/terrain_map.h` 的默认值）。`water_level` 的含义改成水面的高度，格子中心不高于它的格子是水。现有存档要删掉重新生成，我没有动它。
* 网格（`meshing`）：
  * `GreedyMesher::GetMeshClass` 在不透明模式（LFC 的 L1 以上）下把所有类返回成 `kOpaque`。`FlattenLFCMesh` 把 LFC 节点的每个子块整个声明成不透明的，从存档装入的节点也按这个规则上传。
  * 液体格子有两种形状（`LiquidCell`）。上方是同种液体的格子是 `kFull`，填满格子；其余是 `kSurface`，顶面和侧面的上边落在 `BlockDefinition::liquid_surface_height`，底面不动。水取 8/9，是原版 source block 的高度。形状不同的格子不合并。
  * `kFull` 格子的侧面贴着同种液体的 `kSurface` 格子时，从后者的液面到自己格顶的一条要画（`FaceExtent::kStrip`）。`kSurface` 格子贴着 `kFull` 的侧面整面剔除。单位立方体模式下液体格子填满。
  * 焊接键在整数角点之外带方块号，把液面高度的顶点和格子角点分开。surface 格顶面的顶角和上一层 strip 的底角在同一个整数角点上，高度差一格，键的第 19 位把这两者再分开。
  * `IsUniformSubchunkHidden` 认得这两种形状。均匀的液体子区块贴着同种液体的均匀邻居子区块时只查顶行，顶行以下每格的上方都是液体；邻居不均匀、为空或在区块外时逐格查。
* 绘制组（`mi/renderer/`）：`GigaVoxelDrawGroup` 是 opaque、masked、translucent、liquid。子块元数据带 `GigaVoxelSubchunkTriangleGroups`（opaque 之后每类的三角形数），上传时校验（`GigaVoxelSubchunkTriangleGroups::Fits`）。`GigaVoxel::RebuildDrawRanges` 按「子块 × 绘制组」生成绘制范围，不透明的子块是一整个 opaque 范围，其余子块的 opaque 和 masked 三角形合成一个 masked 范围。绑定行的第三个字打包子块下标（低 4 位）和范围的第一个三角形，顶点着色器解包，可见性负载里写回子块内的三角形号。
* BLAS（`GigaVoxel::BuildDirtyChunkBLAS_Async`）：每个子块只放 binary 的前缀，前缀为空的子块不放，整个区块都为空时不建 BLAS、不进 TLAS。光追命中解码按 geometry 下标取子块元数据，所以 `OrderTracedSubchunksFirst` 把有前缀的子块排到元数据列表的前面，解码着色器没有改。LFC 的水由此全部是不透明的 geometry，any-hit 不再运行。改之前 LFC 水所在的子块 `opaque=false`，每条命中水面的射线都进 `TraceVisibilityRaysAnyHit_GigaVoxel`，按贴图 alpha 180/255 做自由路径采样，穿过水面的概率是 1 − 0.706，约三成。
* 液体层的公共契约（`r_composition.cpp` 的 `Render_PrepareLiquidLayer`）：renderer 在 `Render_DecodeVisibility` 之后把 `G_depth_` 和 `G_motion_vector_` 分别拷进 `L_depth_` 和 `L_motion_vector_`，清 `L_layer_` 和 `L_normal_`。各 renderable 随后加载这些目标并写入自己的液体表面。着色、TAA 和合成只依赖公共缓冲，不再读取 GigaVoxel 的液体层有效标志。
* GigaVoxel 的液体光栅（`r_giga_voxel.cpp` 的 `Render_DrawGigaVoxelLiquid`，`DrawGigaVoxel.hlsl` 的 `DrawGigaVoxelLiquidVS/PS`）：只画自己的 liquid 组，双面，带深度测试和写入，法线目标用 `kLoad`。片元着色器输出 `(贴图颜色 × 覆盖, 覆盖)`、运动向量和映射到 0..1 的面法线，运动向量的算法和 `DecodeVisibility` 相同。四条管线的间接命令在同一个缓冲里按组排列，计数缓冲是 4 个 `uint32`。运动向量的片元输出是 `float4`：RHI 只接受四分量的浮点片元输出，DXC 的检查发现不了，写错时应用在启动时中止。
* 水的颜色：`water_still.png` 是灰度图，alpha 均匀为 180/255。烘焙图集时乘平原的生物群系水色 `#3F76E4`（`gigavoxel_bridge.cpp` 的 `kWaterTint`），和草、树叶的染色是同一个做法。液体层的 alpha 就是贴图的覆盖，0.7056。
* 折射和均匀散射（`r_composition.cpp` 的 `Render_LiquidShading`，`LiquidShading.hlsl`）：在二值层的 TAA 之后、液体层的 TAA 之前运行。光栅层的 alpha 作为液体掩码，面法线在 `L_normal_`。三组波的高度场扰动面法线，图案以 4096 米为周期固定在世界上，波矢量和噪声格随周期回绕，默认不随时间运动。`refract` 产生水下方向，再把射线终点投回屏幕取二值层的颜色。偏移上限 256 像素，沿偏移走 8 步并二分 3 次，采样点处必须仍看得到液体且二值表面在水面后方。光程固定取原像素二值底面与水面深度之差，再除以折射方向的轴向分量，不随折射采样点改变；从下方看水面且后面是天空时取 `r.liquid.surface_thickness`。用于偏移的水层距离另受 `r.liquid.refraction_depth_cap` 限制，默认 8 米，吸收仍用未钳制的光程。透射项为 `L_current = T·B(p') + (1−T)·S`，`T=exp(−σ_a·d)`；反射按 Fresnel 权重并入，输出 alpha 为 1，液体层的 TAA 读取这个结果。
* 折射截断的淡出（`LiquidShading.hlsl`）：`r.liquid.refraction_fade_width` 默认 64 像素。折射目标离屏幕边缘的距离和遮挡搜索得到的 reach 分别形成连续权重，再用 `smoothstep` 衰减偏移。TAA 开启时复用 `blue_noise_128x128_`，按帧改变蓝噪，只扰动两个权重的过渡区，由液体层 TAA 累积；TAA 关闭时使用同一套连续权重，不采样蓝噪。淡出只降低截断的相干性，不补回屏幕外或被遮挡的辐射。
  * 共享法线和第一版完美镜面反射：`Render_ResolveLiquidSurface` 在全部液体光栅之后运行，输出 `L_shading_normal_`（RGB 最终波纹法线，A 覆盖），反射和折射共用。液体反射复用 glossy 的射线批次、硬件追踪以及屏幕历史、world cache、direct lighting 三层命中解析。每个液体像素一条单位权重的镜面射线，不走 GGX BSDF 或 screen probe。raw reflection 不预乘 Fresnel，denoiser 目前是原样传递的隔离版本；`LiquidShading` 最后按精确介质 Fresnel 计算 `F·R + (1−F)·(T·B(p') + (1−T)·S)`。仰视水面的旧近似不叠加这项反射，水下全反射未处理。
  * 反射导出和开关：`r.liquid.reflection.enable`、`r.liquid.reflection.strength`。新增 `liquid_shading_normal`、`liquid_reflection_raw`、`liquid_reflection_ray_info`、`liquid_reflection`。这次没有引入反射历史，也没有改现有 glossy 降噪算法；射线分配与共享参数填充抽成了两条反射路径共用的辅助函数。
* 公共 translucent primitive 管线（`r_translucent.cpp`、`Translucent.hlsl`、`EmitGigaVoxelTranslucent.hlsl`）：一个 wave 连续处理 16 个 translucent subchunk ranges，lane 在段内遍历三角形。公共 record 保存 render-space 顶点、图集 UV、颜色和 bindless 纹理；第一轮 radix 按稳定序号排序，第二轮按深度排序，forward 每实例拉取三个顶点。只读 `B_depth`，按 `L_depth` 把预乘片元写入 `T_under` 或 `T_front`。水下层在折射采样处合成，水前层在液体 TAA 后合成。容量初始 16384，requested 高位只用于统计，sort/draw 使用钳制值。三槽 readback 在第 n 帧消费 n-2 的结果，和 HiZ 共用现有 FrameEnd 同步节拍，没有新增 fence 或等待。连续 120 帧低使用后收缩，`r.translucent.capacity_override` 用于溢出检查。
* 参数：`r.liquid.absorption=(0.35,0.07,0.04)` 每米，`r.liquid.scattering=(0.02,0.10,0.16)`，`r.liquid.wave_strength=0.04`，`r.liquid.wave_speed=0`，`r.liquid.refraction_strength=1`，`r.liquid.refraction_max_offset=256`，`r.liquid.refraction_depth_cap=8` 米，`r.liquid.refraction_fade_width=64` 像素，`r.liquid.surface_thickness=1` 米。散射目前是一个 uniform 颜色，乘 `(1−T)` 后进入水的辐射。
* 合成（`r_composition.cpp`，`LiquidShading.hlsl`、`LiquidComposite.hlsl`）：`Render_TemporalAntiAliasing` 从 `Render_DrawToOutput` 里抽成独立的函数，液体层用 `TAAShader` 的 `TAA_PREMULTIPLIED_LAYER` 变体，历史在 `RendererViewPersistentData::prev_liquid_taa_layer_`。液体折射采样先并入 `T_under`，再做吸收和散射；液体层 TAA 后合成 `T_front`。`r.debug.final_output_type` 为 0 时 `Renderer::Render` 先做 binary 的 TAA，再走这条路径，结果在 `GeometryBufferData::L_radiance_`。`r.postprocessing.enable_taa` 关闭时两层都不做 TAA。
* 导出的资源：`liquid_depth`、`liquid_motion_vector`、`liquid_layer`、`liquid_normal`、`liquid_shading_normal`、`liquid_reflection_raw`、`liquid_reflection_ray_info`、`liquid_reflection`、`liquid_shaded`、`liquid_taa_layer`、`liquid_radiance`、`translucent_under`、`translucent_front`，和 `frame_radiance`。计数、排序键和 primitive buffer 通过 `rdg:` 名称导出。应用的 `color` 导出用最终 `frame_radiance`。
* 构建和测试（MSVC 14.52）：`macromc_app`、`3d_viewer`、全部 macromc 测试目标和 `renderer_giga_voxel_streaming_test` 构建通过。`macromc_registry_test` 17 条、`macromc_greedy_meshing_test` 40 条通过；新增 `UtilRadixSortIndirectEmpty` 覆盖间接排序的空输入。当前构建目录没有生成 CTest 注册文件，27 个测试可执行文件改为逐个直接运行，全部通过。全量构建仍会在已有的 `min_capture_test` 缺少 `vma/vk_mem_alloc.h` 处停止，与本次改动无关。
* 实机记录（一次性世界 `%TEMP%\zcode_scratch\water_run\nv2\work`，ZMQ 端点 25978，没有碰真实存档。脚本 `%TEMP%\mi_water_arrange.py <out-dir> [--build] [--clear] [--views ...]` 用 `mc world setblock` 搭场景，导出 `color`、`liquid_layer`、`liquid_depth`、`depth`。每个数字来自一次运行，机器共享）：
  * 海边，从 (−900, 516, 4050) 俯视 18°：液体层的 alpha 只有 0 和 0.7056 两种值，线性的层颜色约 (0.172, 0.319, 0.620)。`frame_radiance` 与 `liquid_radiance` 逐像素相同，等于 `L_taa.rgb + (1 − L_taa.a) · B_taa`，对导出表里第二个 `rdg:TAARadiance` 的最大误差是 0.002。对第一个 `rdg:TAARadiance` 不成立：一次导出请求会得到两个同名的资源，两者在大部分画面上差约半个半精度台阶，原因没有查。`liquid_depth` 不落在 `depth` 后面，没有画水的地方两者相等。
  * 水方块的排列组合：石板上 14 组，单块、水柱、浅池、深池、靠岸、水位差、上方压石头、邻玻璃、只在一角接触、L 形、四周围死、悬空，和两种朝向的水梯田拐角。每组从自由一侧的低角和高角各拍一张，靠岸、玻璃、悬空另有第三个角度。目检了形状、水面和石头之间的凹陷、条带、悬空水块的底面、隔着玻璃的水面，都和预期一致。拼图在 `%TEMP%\zcode_scratch\water_run\arrange\sheets\`。
  * 水梯田拐角是读焊接代码时发现的漏项。两格高的水柱、台阶上一格高的水、台阶脚下一格高的水绕着一个角时，条带的底角和下层水格顶面的顶角焊接键相同，后画的面被拉长一格。最初的 12 组里没有这个摆法。单元测试 `AStripAndTheTopOfALowerSurfaceCellKeepTheirOwnVertices` 覆盖两种绘制顺序，修复前失败，修复后通过。实机搭出这个摆法后目检，四个视角里没有被拉长的面。
  * 验证层（修复后的构建，一次启动）：启动时有 10 条 `VUID-VkRayTracingPipelineCreateInfoKHR` 错误和 20 条警告，见「其他」。之后的 71 次编辑、重网格、BLAS 构建和拍照没有产生新的验证消息。应用日志没有 `[Error]`。`mc quit` 后正常退出，退出码 0。
  * 折射检查：在石板排列外搭了水下棋盘、带水中立柱的两层水池、侧面水墙和架高水层。默认参数下能看到水下棋盘的位移与轻微波纹扭动、立柱在水下的部分和它在沙底上的影子，水墙侧面透出背后的棋盘。从下方看架高水层时水面透出天空，没有退化成纯色。`r.postprocessing.enable_taa=false` 的路径也拍过，没有空洞或黑块。`wave_strength=0` 时水下边缘笔直，0.04 有轻微扭动，0.2 扭曲过强并露出采样边缘，保留 0.04。各次导出的液体像素都没有 NaN/Inf，通道没有被跳过。
  * 公共抽象与淡出的最终对照：DXC（`-Ges -WX`）、`macromc_app` 构建和 CTest 的 `renderer_giga_voxel_streaming` 通过。同一水下棋盘和屏幕边缘机位比较 fade 0/64 与 TAA 开关，最终版本没有第一版固定蓝噪产生的颗粒，液体通道没有 NaN/Inf。TAA 关闭时连取两帧，fade 0 和 64 的液体区平均差分别为 0.1150/0.1214（棋盘）和 0.1259/0.1122（边缘），打开 fade 没有增加这项帧间变化；这些数字只来自本次运行。本次还观察到关闭 TAA 后 `color` 的天空变黑，fade 0 和 64 都出现，而 `frame_radiance` 的天空正常，原因未定位。
  * 最终验证层运行（公共抽象与淡出后的构建）：启动时仍只有那 10 条 `VUID-VkRayTracingPipelineCreateInfoKHR` 错误和 20 条警告。热重载、fade 64 的棋盘视角、TAA 关闭后再开启和屏幕边缘视角之后没有新增验证消息，应用日志没有 `[Error]`，液体通道没有 NaN/Inf。`mc quit` 后 2.3 秒正常退出，退出码 0。此前周期修改后的海面视角跨过 z=4096，没有看到波纹接缝，棋盘和仰视也复查过。
  * 第一版反射检查（同一一次性世界，脚本 `%TEMP%\zcode_scratch\liquid_reflection\capture.py` 和 `extra.py`，每次结果来自一次运行）：低视角、高视角、强度为 0、完整关闭和纯天空机位的 raw 与 pass-through 都逐元素一致，所有反射通道为有限值，非水像素的反射和共享法线为 0。完整关闭后 raw 全 0，纯天空机位也没有液体射线。低视角目检能看到石块、平台和天空的反射，波纹会扭曲反射；高视角的反射贡献减弱。DXC（`-Ges -WX`）、`macromc_app`、`3d_viewer` 构建和 CTest `renderer_giga_voxel_streaming` 通过。验证层仍只有启动时已有的 10 条 `VUID-VkRayTracingPipelineCreateInfoKHR` 错误和 20 条警告，没有新增应用错误或液体着色器警告；实例在 `mc quit` 后 4.6 秒正常退出。远处反射仍有高频锯齿，真实降噪尚未开始。
  * 反射展示场景（同一一次性世界）：`%TEMP%\zcode_scratch\liquid_reflection\showcase.py` 搭了浅水池、石塔、玻璃亭、原木树叶、栅栏和不同高度的立柱，`detail.py` 另取一个较远机位。低机位、默认波纹、反射关闭和高机位全景在 `%TEMP%\zcode_scratch\liquid_reflection\captures\showcase_*.png`，`showcase_on_off.png` 和 `showcase_flat_waves.png` 是并排对照。后续降噪可复用这些机位。此次运行没有新增验证消息、应用错误或邻域 mesh 告警，实例正常退出。
  * 高机位折射伪影修复（用户在高机位全景里标出建筑后方的青色边块）：旧实现用偏移采样点的 `shown_depth` 重算吸收光程，采样被建筑截断时又回到原像素的深水光程，于是同一片水沿轮廓发生颜色跳变。Photon 的 `c1_blend_layers.fsh` 只把用于偏移的 `layer_dist` 钳到 8 米，吸收始终使用原像素的前后深度，失败时仅回退背景 UV。现在 `LiquidShading` 同样固定原像素光程，并用 `r.liquid.refraction_depth_cap=8` 单独限制偏移。只加厚度上限不能消除色块，本次 cap 4 的对照反而扩大了色块，说明关键修正的是采样点光程重算。最终默认波纹与淡出下重拍高机位和低机位，标记处的轮廓色块消失，水体颜色不再随截断跳变。`refraction_before_after.png` 是前后对照；DXC、两个应用的构建和 `renderer_giga_voxel_streaming` 通过，验证层没有新增消息，实例正常退出。
  * 染色玻璃与公共管线检查（同一一次性世界，脚本和图在 `%TEMP%\zcode_scratch\translucent_run\`）：两块 5×4 薄板合计 232 个三角形，CPU sparse、GPU culling 和 legacy 三条路径一致，最终深度键均升序。容量 64 时 requested 232、draw 64、overflow 168，排序索引没有越界；取消 override 后容量扩到 4096，恢复 232。单层图能看到玻璃格和背后的棋盘，双层更浑浊，水墙同时产生水下和水前层。最初版本在顶点对 chunk-local UV 做 `frac()`，把上下端都折成 0，画面呈均匀白色；改为按三个顶点的整数基点重定标后重拍，外观才通过。图是 `single_fixed.color.png`、`double_fixed.color.png`、`water_fixed.color.png`。最终验证层运行仍只有启动时已有的 10 条 `VUID-VkRayTracingPipelineCreateInfoKHR` 错误和 20 条警告，没有应用错误，实例正常退出。
  * 密集玻璃测量（同一一次性世界，机器共享）：实际发出 4814 个三角形。第一次稳定段 p50 9.682 / p99 23.184 / max 27.069 ms，1% low 41.87 fps；UV 修正后的最终二进制复测 p50 9.542 / p99 23.232 / max 122.501 ms，1% low 23.68 fps，最慢帧没有归因。两块板机位另出现 132.979 ms 离群帧。每次数字来自一次运行，不据此计算提升比例。
  * 退出有间歇性挂起：两次实例分别在 2.6 秒和 3.4 秒正常退出，退出码 0，重建的道具能从归档读回；另两次在 `mc quit` 后 60 秒未退出，被看护脚本终止，其中一次做过热重载，另一次没有。挂起时的日志都停在 `ReleaseCompiledShaders` 之后、RHI 销毁日志之前，原因没有定位。结束后没有 macromc 进程残留。
  * 同一机位曾拍到一张缺少排列组合和道具的图，重启后那批道具也不在归档中。重放视角切换和编辑顺序未复现。重建并正常退出后归档内容正确，原因没有定位。
* 下一步，按先后：
  1. 太阳高光并入液体反射的环境 miss：射线方向命中太阳盘时加入太阳辐射，由现有 Fresnel 合成。液体路径另补反射命中的 emission，保持 glossy 的 emission-excluded 契约；不再单列水面直接光 pass，uniform 散射暂时保留。专用反射降噪暂缓，远处高频锯齿作为已知限制。
  2. 液体反射接入混合追踪。当前每个液体像素直接发硬件镜面射线，没有屏幕空间追踪；后续先走现有屏幕空间反射通路，屏幕外、被遮挡或追踪失败时回退硬件射线，并继续复用现有命中解析。太阳盘环境 miss、emission 和 Fresnel 契约保持不变。
  3. 相机浸入水中时的吸收、散射和全反射。
  4. 透明层按实机结果决定是否补运动向量、独立 TAA 或前层 SSR。其他 renderable 继续接入公共 primitive record，现有 forward static mesh 尚未迁移。
  5. 量一次液体层的帧时间分布，看最慢帧。液体层每帧多两次全屏拷贝、一次清屏、一次表面 resolve、一次反射 denoise、一次折射着色、一次 TAA 和一次合成，反射追踪与命中解析的成本也尚未测量。
  6. 后期增加 renderer 公共 HDR bloom 后处理开关，放在液体合成之后、`DrawToOutput` 的曝光和 tonemap 之前。高亮以 HDR 输入形成光晕，阈值和强度随曝光标定。
* 没有做：
  * 反射 denoiser 仍是 pass-through，没有反射历史、时间累积或空间滤波，远处反射保留高频锯齿。太阳盘和反射命中的 emission 尚未接入液体路径，散射目前与场景光照无关。水下全反射未处理。
  * 相机完全在水下时，视线没有经过液体表面的像素没有水体衰减和色调。
  * 折射厚度沿视线取到二值层的距离，没有光栅化液体背面。Photon 和 Complementary 也取第一张不透明深度图，调查后决定沿用这个近似。悬空水体侧面的厚度会受远处地面影响。屏幕边缘和被遮挡的采样仍会截断，当前用连续权重和蓝噪淡出降低相干性，不补回缺失的辐射。
  * 远处水面贴天空的细边缘有 TAA 残留闪动，水面内部稳定。反射加入后边缘对比度会变化，这次没有改 TAA。
  * LFC 的水是不透明的蓝色，近处的水透出水底，两种外观在 LFC 的接缝处切换。
  * 水位差是竖直的台阶加一条条带，原版是斜面。surface 行的侧面和它下面的 full 行不合并。
  * 透明层没有运动向量、独立 TAA 或 SSR，三角形中心排序不能解决所有相交面和循环遮挡。公共 record 目前只有 GigaVoxel producer，现有 forward static mesh 尚未迁移。
  * `BlockDefinition` 的 `transparent` 和 `alpha_mask` 还是手填的。

### 地形生成管线（qoduck-develop 分支）

设计见 `applications/macromc/planning/TERRAIN_PIPELINE_DESIGN.md`，代码在 `worldgen/`。

* 首要问题：东北 `(150000,-70000)` 的宽高核和两区侧翼的平行细沟。下一个方向是山带尺度的次级构造抬升结构。
* 已否决、不要重复：单调调 K、扩散、routing jitter、平流 stride 和速度、sd8、断层剪切、整段速率差、低收敛带。
* 流程：结构候选先跑主山带 `(-200000,150000)` 和东北两个 100km／100m／stride 2 局部域并目检，两区都改善且水文不回归才改默认，采纳后再跑全域 `--checks`。局部域不能替代部署版水文边界验证，单次耗时不能当成加速比。
* 未开始：低地湖泊的出口问题、离线工具的缓存体积优化、曲流河道、洞穴、植被、矿脉、气象模块；Priority-Flood 仍是单线程。

### GigaVoxel LFC 与 SQLite Archive

设计文档在 `applications/macromc/planning/gigavoxel/`：LFC_RENDERER_CONTRACT.md、CHUNK_ARCHIVE_DESIGN.md。

* 现状：
  * 流送调度和网格规则在 2026-11-26 重写，热存档下 VC 0.22 s、TFC 1.39 s。测量工具 `tools/macromc_stream_profile.py`。
  * 存档 payload 按层光栅顺序做游程（codec 版本 1），全量测量见 CHUNK_ARCHIVE_DESIGN.md 第 3 节。
  * VC/TFC 里含非 opaque 三角形的子块走带图集 alpha 测试的管线，不剔除背面；LFC 全 opaque。说明见 gigavoxel_transparent_materials.md 第 10 节。
  * 只有光栅原因的 LFC 请求在 4 km 内拿 final（`LFCGenerationService::Config::raster_final_distance`），RT 请求不限距离。已经展开的子树在请求还在时跑完，因为只有归约出的 final 节点进存档。
  * 每个 domain 维护一个已发布的 coverage cut（`GigaVoxelLFCCoverage`）。只有 cut 节点经环形队列维护，每帧每个 domain 最多访问 1000 个（`max_cut_visits_per_frame`）。macromc 侧拓扑按可渲染几何算：`non_empty` 是自己有面或子掩码非空，`SelectMeshChildren` 去掉没有面的全实体子节点，`kLodSimplifierVersion` 是 6（2026-12-05 起，折叠先比 `lod_opacity`），旧的 LOD 归档记录会失效并重新生成。
  * device 预算的驱逐走增量维护的可驱逐节点列表，每帧最多 256 次（`max_device_evictions_per_frame`）。渲染器侧有 host cache，存 LFC 几何和 BLAS 数据，由 macromc 通过 `GigaVoxelHostCacheConfig` 配置。
  * `set_gigavoxel_lfc_budgets` 可以在运行时改 `max_cut_visits` 和 `max_device_evictions`。
* 基线，各一次运行，机器共享：`slow_gigavoxel_visibility` 冷启动、访问预算 5000 时，raster cut 11,208（空网格 3,319，provisional 4,137），RT cut 4,174，可见节点 raster 1,743、RT 2,161，空洞 0/0；`giga_voxel_lfc_cut_update_ms` mean 3.92 / p50 3.88 / p99 5.22 / max 5.75（每帧 9,174 次访问），`renderer_total_ms` mean 7.09 / p99 9.71，`frame_ms` mean 10.17 / p50 10.2 / p99 12.53 / max 13.06。六机位巡游后这个机位在 17 到 24 s 收敛到空洞 0/0，驻留贴着 2 GiB 上限。访问预算降到 1000 之后的帧时间没有重测。过程和测量陷阱见 HISTORICAL_LESSONS.md 的 2026-12-04 两条。
* 工作区未提交（2026-12-04）：LFC 的清理和整理。删掉了旧 resolver 整套和只写不读的成员，`TickLFCStreaming` 拆成六个阶段函数，统计、调试列表和 RPC 键统一成 cut、visible、unresolved 三个词。RPC 旧键 `raster_fallback_nodes`、`rt_fallback_nodes`、`raster_target_nodes`、`raster_selection`、`rt_selection`、`raster_target_selection`、`rt_target_selection`，以及 `get_status` 里的 `lfc_raster_fallback_nodes`、`lfc_rt_fallback_nodes` 不再提供，仓库里的两个工具脚本和调试面板已经改过。同一天 `mi/core/include/core/refcounted.h` 的 `Create`、`Recreate`、`CreateIfNull` 改成了转发引用，左值参数不再拷贝，可以直接传不可拷贝对象的引用（例如 `BlockRegistry`）。现有调用点的构造函数参数都是按值或 const 引用，行为不变。
* 2026-12-06：删掉 GigaVoxel 资产上的旧包围盒路径。`RecomputeAABB`（`aabb_dirty_` 置脏后在 `TickChunkStreaming` 里全量扫一遍 chunk 记录和 LFC 节点，上传发布、退役、子块替换、删区块都会置脏）、资产上的 `aabb_` 和 `GetAABB()`，以及 `GigaVoxelInstance::Update` 里每帧把它拷进实例 `aabb_` 的那一行都去掉了。它的结果只到 `Renderable::GetAABB()`，使用方是 3d_viewer 的 Selected Renderable 面板和 macromc 的 `DumpDebugInfo`；剔除和 `Scene::UpdateAABB` 读的是 `world_aabb_`，来自 payload bounds（adc0c898）。那一行每帧还把 `RebuildVisibleAABB` 设好的值覆盖回旧来源。现在实例的 `aabb_` 只由 `RebuildVisibleAABB` 维护，值是已驻留 payload 的 LFC key 树包围盒（chunk 的范围，比网格的紧包围盒松）。
* 2026-12-07 host cache 慢帧回归：
  * 观察（默认预算、远距离多机位 navigate）：cache 自然增长到 93,151 entries、geometry/BLAS 约 2.57 GB，`cache_evictions=0`。一次采样有 11 帧 `work_ms` 超过 2 秒，最大 9,910.4 ms，其中 `command_drain_ms` 9,872.2 ms；渲染回调最大 202.1 ms。另一次满 cache 平移的 `command_drain_ms` 最大 909.9 ms。最初的固定高度机位有一部分在地表以下，这些数据用于定位 CPU 路径，不作为地面导航的视觉或严格同场景性能对照。
  * 原因（`mi_giga_voxel_cache.cpp`，引入于 `adc0c89`）：entry 达到 65,536 后，每个 absent-key `Acquire` 都调用 `EvictLRUEntries(1)`。该函数只限制成功驱逐数，pinned 和下载中的 entry 会被跳过但不计入扫描上限，于是一次调用可以扫完整条 LRU；驱逐失败后仍继续插入，后续新 key 又在更大的 cache 上重扫，形成 O（新增 key 数 × cache entry 数）。超过 2 GiB 时的 `TrimToBudget` 也走同一条全扫描路径。普通的 `Touch` 和链表重排是 O(1)，不是问题来源。
  * 修复：每次驱逐最多访问 256 项且最多遍历原链表一次，跳过的 pinned entry 轮换到 MRU，后续调用继续检查其他项。容量不足时 `Acquire` 仍返回调用方可用的 entry，但不把它保留在 cache 中，`Admit` 同样处理；预算和 API 没有改。新增 `FullyPinnedCapacityRejectsRetentionAndRecovers`、`BoundedEvictionScansRotatePinnedEntries` 两个回归用例，最终构建和 `renderer_giga_voxel_streaming` 通过。
  * 修复后验证（修复前实例退出后复制的 7.7 GB 一次性归档，默认预算）：多机位累积后 `cache_entries=65,536`，`cache_evictions=0`，geometry/BLAS 约 2.75 GB，仍是全 pinned 且超过字节预算的状态。最终改为预先采样地形、逐点保持地表以上 300 米的山地路径，移动 400 m。911 个移动样本里 `command_drain_ms` mean 0.350 / p99 6.176 / max 18.819 / 最慢 1% 均值 8.968，没有超过 500 ms 的帧；`work_ms` 最大 199.280 ms。修复前地下机位的对应数字只作单次记录，不作严格同场景提升比例。
  * 未覆盖：这次没有消除其他慢帧。最终移动段 `frame_ms` p99 200.457 / max 478.384 ms，最慢一帧有 RHI wait 424.332 ms；渲染回调最大 199.255 ms。它们属于 RHI 提交等待、BLAS 和其他渲染工作，未在本轮归因。LFC host payload 的独立 2 GiB 预算没有触发，既有的全量候选扫描和排序仍在，见下一条。最终实例在 `mc quit` 后 60 秒未退出，由看护脚本终止；这是已有的间歇性退出问题，本次没有定位，结束后没有进程残留。
* BLAS 缓存的归属待定。原计划是 BLAS 做成不透明的数据块，由渲染器交给 macromc 缓存；现在缓存落在渲染器侧（见现状）。async compute 构建也没有做。
* 未解决：
  * 原点的占位橡树在真实世界里看不到：原点地面在 y=464，水面到 y=500，树在水下约 36 m。真实存档在原点周围已经有 250 个精确区块，是加树之前生成的，生成器身份没有变，这些区块不会重新生成。要在原点看到树，得重新生成这些区块或者重置存档。
  * 非 opaque 子块整个不剔除背面（子块粒度，和 RT 的 BLAS 分组一致）。2026-11-27 一次 12 秒的出生点运行结束时，光栅 draw 有 5689 条 opaque、1261 条 masked，当时流送还在进行，masked 子块里是什么方块没有查。
  * 引入 masked 管线之后的帧时间没有归因：上一版构建在出生点流送稳定后的一次探测是 120 到 140 fps、渲染线程 6.3 到 7 ms，更早的基线是 142 到 182 fps、5.0 到 5.9 ms。关闭背面剔除的这一版只在流送进行中跑过 12 秒，没有稳定状态的读数。混合子块的 opaque 部分单独一条 draw 的拆分没有做，做法见 gigavoxel_transparent_materials.md 第 10.4 节。
  * final mesh 等邻居的真值，邻居闭包大时等得久（30 s 内 L5 只建了 76 个）。
  * final LOD 对整格脚印取最大值，provisional 只采格心。平原两者一致，山地 final 更高（东北一次测量：L5 平均高 31 m，L6 高 52 m），同一节点换数据时有台阶。
  * 方块更新只接了一半：读节点会重新比较接触掩码，包含被编辑区块的 LOD 节点没有重新归并（`lfc_generation_service.cpp` 的 `TODO(block update)`）。
  * 冷启动时地面机位的近处仍会闪一小段。修复后逐帧看过一次（干净存档，限额 128/128）：前 21 帧没有几何，随后 4 帧是地面，第 25 到 39 帧里地面和背景交替，其间盖住相机的节点从 L11 逐级降到 L4，第 40 帧起稳定。
  * 冷启动的主上传阶段（约 2.6 到 4.9 s）有 150 到 300 ms 的长帧，三次运行里限额 64/48 出现 1 到 3 次，128/128 出现 2 到 4 次。来源没有查，候选是每帧的 BLAS 构建、几何堆扩容时的整块拷贝和生成服务的 CPU 占用。
  * 几何堆冷区的初始余量是 2^20 个顶点和 2^21 个索引。这个场景一次冷启动里两者各扩容 4 次（按调试转储里的容量读数）。按代码，每次扩容要求上传会话全部结束，拷贝完成之前新的上传都被挡住。
  * 帧率离 300 fps @ 720p 还有距离，剩下的三块都在 LFC 之外：
    * 绘制列表：每个非空子块一条 indirect draw，每帧重新生成并上传，渲染线程约 1.1 ms（命令条数没有量）。要降下来需要合并子块的绘制（涉及可见性载荷和解码着色器），或者把命令缓冲做成跨帧持久。
    * 渲染器自身每帧约 1.5 ms（RDG 执行 0.56、UI 加图编译 0.58）。
    * LOD 生成占满所有核期间，渲染线程每帧 5.2 ms，工作线程限到 2 个时 3.5 ms。
  * 粗 LOD 的正面命中仍可能与细 LOD 表面不一致，需要 LOD 生成器给出保守的几何误差界。
  * 高机位仍是临时 LOD 的平台状块面（`max_final_level=5`）；长期漫游和完整 final 生成未验收。
  * 世界存档随运行时间增长：请求区域内 L1 到 L5 的 final 节点持续落盘，没有清理策略。2026-11-26 游程编码之后的一次测量（干净存档，出生点闲置 180 s）：存档从 0.40 GB 到 1.31 GB，其中 LOD payload 81 MB（同一批节点按旧编码是 629 MB）、边界掩码 552 MB、宏观地形 397 MB，其余约 276 MB 是行开销和页内空隙。改动前的记录是约每分钟 0.5 GB。现在体积主要在每行 1.28 KB 的边界掩码上（空节点也带），它还让一行达到约 1.4 KB，一个 4 KB 页只放得下两行。掩码没法由节点自己的体素精确重算（131 万行上比较过，最接近的规则仍差 231 个位），所以继续存库；抽样 23,440 个掩码，71% 全空气、22% 全实体，逐字节游程平均 3 字节，压缩掩码没有做。关闭时的保存背压和内存增长未专门测量。
  * 同一组运行里，紧接着的热启动 2 秒时有 880 个 LOD 节点和 4803 个精确区块命中，4 秒时驻留节点数回到冷启动结束时的水平；前 12 秒仍生成了 26.7 万个叶子块和 3.7 万个节点，存档多了 78 MB。原因没有查。
  * `VulkanSyncPoint::Wait` 超时（代码 2 s，注释写 500 ms）会终止进程。
  * 启动时的相机占位位置会让 LFC 围绕原点发请求。宏观地形从存档加载完成之前，流送位置是 `(0, 600, 0)`，之后才跳到地形出生点（当前存档里离原点 6.2 km）。按「已展开的子树跑完」的规则，原点附近在这几个 tick 里开始展开的子树会全部做完并存档。2026-11-27 两次连续的热启动（出生点附近已是 final）：第一次启动后 9 秒已生成 30.5 万个叶子块，39 秒时 60.7 万个，服务节点表先到 9.0 万再回到 1.2 万；第二次前 9 秒生成 20.7 万个。原点 4 km 内多了 24 个 final 的 L5 节点（约 80 万个叶子块，和两次的生成量对得上）。原点 4 km 内成为 final 之后，每次启动会变成围绕原点的一批加载和网格化。没有修；方向是出生点解析之前不发出 LFC 请求，或者启动时直接用上次的玩家位置。
  * 修复后的冷启动生成量没有和带 bug 的基线（89 秒 218 万个叶子块）对比过；连续移动、传送时 4 km 边界两侧的表现没有验收。
  * 离原点约 10 km 以外出现疑似 SSRT 精度不足和几何接缝的问题（2026-11-27 观察，未定位）。之后调试限制在原点 5 km 以内，远机位不作为这轮渲染验收的机位。2026-11-29 的 RenderSpace 改动之后没有复测记录。
  * 2026-11-27 的几项改动之后没有重测的条目：上文「热启动 2 秒时有 880 个 LOD 节点」和「前 12 秒仍生成 26.7 万个叶子块」两组数字。
  * cut 里还剩 3,319 个空网格节点（2026-12-04，`slow_gigavoxel_visibility`，按层级：L1 887、L2 1,070、L3 167、L4 748、L5 447）。L4 和 L5 的那些是 provisional 节点，子掩码完整，判定不了为空。L1 和 L2 的那些是 final 节点，按之前的分析停在了「自己这一级为空、父节点还想细分、子节点没被请求」的状态，没有逐个核对过。
  * host 预算的驱逐还是原来的写法：超过 `host_budget_bytes` 时每帧全量扫描 `lfc_host_payload_keys_` 并排序（`EvictLFCHostPayloads`），也没有「必需的 host 载入放不下」这个触发条件。最近一次运行里 host 用量约 573 MB，离上限还远，没有触发过。
  * 驱逐压测的第一次运行里出现过两帧 124 和 144 ms（预算一次调低 300 MB，当时上限是 1024），其中驱逐自身只占 7 ms；上限改成 128 和 1024 的后两次压测没有复现。来源没有定位。
  * `slow_gigavoxel_visibility` 单独冷启动的那次运行里，`pending_requests` 从 350 s 到 397 s 一直是 1，没有伴随空洞。是哪个节点的请求、为什么挂着，没有查。
  * 测量脚本每 2 s 轮询一次 `get_gigavoxel_lfc_stats`，轮询之后最近 120 帧里的最慢帧在 282 到 554 ms（六个机位各一次运行）。这些帧来自 RPC 处理还是机位切换，没有区分。
  * 设计文档还在描述旧设计：LFC_RENDERER_CONTRACT.md 第 5 节（Draw TargetPlan 与 PublishedPlan）和 gigavoxel_lfc_refactor.md 第 2 节。实现已经换成 coverage cut，这两份没有重写。

### 远场 GI 路线

* 2026-11-27 定下走路线 2：远场走不依赖 RT 的 GI，近远场之间过渡。第一步把太阳光照换成阴影贴图，VSM 在后。设计和已定的约束见 [SUN_SHADOW_MAP_PLAN.md](../planning/gigavoxel/SUN_SHADOW_MAP_PLAN.md)。clipmap 阴影已经有实现（c65b854、421e8b5），实施缺口以该文档第 2 节为准。
* 路线 1（把 RT 的分裂阈值和屏幕尺寸阈值改成和光栅相同）量过一次，代码已改回。脚本 `temp/pq/lfc_cost.py`，数据在 `temp/pq/ui/lfccost_*`。规模：出生点 RT 集从 944 个节点、23 万三角形、24 MB（网格加 BLAS）变成 2903 个、58 万、61 MB；东北从 3451 个、290 万、282 MB 变成 4699 个、727 万、697 MB。稳态 GPU：三段射线合计基线约 0.21 ms，统一后相差 0.01 ms 以内。传送东北后的 60 秒：超过 50 ms 的帧 23 变 52，渲染线程单帧 `work` 最大 72 变 132 ms（BLAS 构建的驱动调用）。
* 阴影贴图实施前记下的验收项，没有逐项记录结果：march 的层级接续和深度穿越判定；每帧采样预算与深度加速结构；视锥外 caster 的枚举和未流送区域的语义；活动图/更新图的跨帧生命周期；太阳方向变化时整套阴影帧的切换（若重建期间仍要使用旧帧，单个 pending 层级不够，需要两套完整帧或接受回退）；大世界坐标下的光空间局部坐标。
* GI 的直接光照和远场缓存还没有按这条路线改，见路线图第 0 条。表面直接光里太阳的降噪通道已经拆出，见下一节。

### 太阳阴影降噪通道（2026-12-05 实现。只针对 shadow map 通路，RIS 通路没有改）

新文件 `mi/renderer/renderer/r_sun_shadow_denoiser.h`、`r_sun_shadow_denoiser.cpp`、`mi/renderer/shaders/DenoiseSunShadow.hlsl`。

* 结构：`Render_SunShadowLighting` 不再把太阳累加进 `diffuse_direct_lighting_->radiance`（删掉了 `AccumulateSunDirectLighting`），输出的清空挪到提前返回之前，pass 没有运行的帧里原始输入是确定的 0。紧跟它的 `Renderer::Render_DenoiseSunShadow` 做时间累积和空间滤波，`LightingComposition` 把结果和 diffuse direct lighting 相加。
* 语义变化：`diffuse_direct`、`denoised_diffuse_direct` 和 `r.debug.final_output_type=5` 在 shadow map 通路上不再含太阳。新增导出 `denoised_sun_direct`（A 是亮度的二阶矩，降噪器内部使用）；`final_output_type` 12 是降噪后的太阳光照，13 是原始的。
* 时间累积：重投影、深度和平面测试照 `r_specular_denoiser`，历史长度上限默认 8 帧。历史值夹取到原始输入 5×5 邻域的逐通道 min/max（`history_clamp`）：全亮和全影区域的原始值逐帧完全不变，落在邻域范围之外的历史是过期的，对应「可见表面上出现或消失的阴影」，重投影测试看不出来。邻域取 3×3 不够：半影像素的 9 个采样碰巧一致的概率在真值接近 0 或 1 时很高（模拟：半影噪声 0.101 变 0.109，偏差翻倍）；5×5 与不夹取没有差别，滞后仍是 1 帧。
* 空间滤波：各向同性 a-trous，默认 1 遍（3×3 十字）。权重是法线、平面距离和由二阶矩得到的亮度方差，容忍度默认 1.0 个标准差。历史不足 4 帧的 tap 按单个 0/1 采样估计方差；tap 的权重不超过它相对中心像素的历史长度比，随 TAA 抖动在两个表面间切换的轮廓像素因此不会把两侧混在一起。
* cvar：`r.sun_shadow.denoiser.enable`（true，关掉时合成用原始的太阳光照）、`.max_history_length`（8）、`.spatial_passes`（1，0 表示只做时间累积）、`.luminance_sigma_scale`（1.0）、`.history_clamp`（true）、`.reset`（false）。显存多两张全分辨率纹理（RGBA16F 和 R8），1080p 约 19 MB。持久数据只在使用它的地方创建，创建这件事就是首帧的重置；整条通路或降噪器关掉时持久数据被丢弃，重新打开时重置。
* 测量（3d_viewer，地面上的 2 m 方块。每个数字来自一次运行，机器共享。脚本在 `%TEMP%`：`mi_sun_lag.py`、`mi_sun_denoise_error.py`、`mi_sun_denoise_move.py`）：
  * 滞后：方块跳到新位置后，新阴影和旧阴影到达 50 / 90 / 98% 的帧数。通用降噪器（32 帧窗口）是 21 / 71 / 122 和 21 / 74 / 145；新通道两者都在第 1 帧。太阳方向跳变也是第 1 帧。相机沿 50° 弧线移动 24 帧后停下，第 1 帧与稳定值相差 0.15%。
  * 边缘和噪声的取舍：阴影边缘的真实半影宽 2 像素。半影像素的亮度偏差均值（相对 48 帧原始值的平均）和残余时间噪声：2 遍、容忍度 1.5 是 0.106 和 2.1%；1 遍、1.0（默认）是 0.042 和 4.2%；1 遍、0.5 是 0.028 和 5.9%。容忍度 1.5 加 2 遍把半影抹到约 7 像素宽。与旧通路同口径的半影噪声（2×2 池化像素上的时间标准差）：通用降噪器 0.73%，新通道默认值 3.3%，p95 5.0%。最终画面上还有 TAA。
  * GPU 时间（1080p，3d_viewer，逐 pass）：时间累积 0.144 ms，空间滤波 0.061 ms；去掉的累加 pass 原来是 0.025 ms。
* macromc 帧时间：这台机器上有别的负载，量不准，不作为验收项。同一状态下把 `r.sun_shadow.denoiser.enable` 开和关交替各跑两轮，p50 开是 11.6 到 11.9 / 12.9 到 13.0 / 11.3 ms，关是 10.9 到 11.3 / 12.9 到 13.0 / 11.3 到 11.9 ms（地平线 / 地面 / 转身），差值在 0.1 到 0.3 ms 之内，与 pass 级别的约 0.2 ms 相符。
* 顺带修正的两处：
  * 阴影边缘的假阴影斑点：近场太阳阴影的屏幕空间追踪把「进入像素时已经落在可见表面之后、但差距在厚度容差带内」的射线也算作命中。被照亮的地面从方块侧面外 0 到 22 cm 掠过的射线因此被判成遮挡，在阴影边缘的亮侧画出成片的斑点。现在只接受在命中像素内到达其可见表面的命中，其余交给硬件射线。测试场景里每帧的假变暗像素从 544 降到 8，硬件阴影射线 pass 从 0.1136 到 0.1149 ms。`DirectLighting.hlsl` 的屏幕空间追踪用同一条判据，没有改。
  * `SunShadowLightingData` 的四张纹理只声明了 `kTransferSrc`，却被 `Helpers::Clear` 清空，验证层报 `VUID-vkCmdClearColorImage-image-00002` 和 `VUID-VkImageMemoryBarrier2-oldLayout-01213`。这是原有问题，改成了 `kTransfer`。
* 未解决：
  * 几何轮廓上随 TAA 抖动在两个表面间切换的像素，历史每帧被拒绝，降噪结果和原始值一样噪（测试场景里远处地平线的两条线各约 1,900 像素，方块轮廓约 800 像素）。通用降噪器也是这样，最终画面靠 TAA。
  * 半影噪声比旧通路高，是窗口从 32 帧缩到 8 帧的直接后果。空间滤波只能用边缘保真度换噪声；要两者都改善需要每像素多于一个采样。
  * pymi 的通道元数据表（`applications/3d_viewer/pymi/zmq_client.py`）没有登记 `sun_direct` 和 `denoised_sun_direct`。那是子模块，导出不受影响。
  * GI 命中点的太阳已经改走阴影贴图（路线图 0c，见那一节）。太阳的镜面直接光没有做。

### GI 漫反射间接光降噪器的防滞后（2026-12-05 实现。不加空间滤波）

改的是 `mi/renderer/shaders/DenoiseDiffuseLighting.hlsl` 的 `PreFilterDiffuseLightingAndTemporalAccumulate` 和 `mi/renderer/renderer/r_denoiser.h/.cpp`。

* 原来的问题：间接光是 32 帧的指数平均，没有历史加速。3d_viewer 里方块跳变后，降噪后的 GI 到达 50 / 90 / 98% 要 24 / 72 / 114 帧（变亮的核心区）和 21 / 70 / 113 帧（变暗的核心区）。
* 结构：
  * 快历史：同一份输入的 8 帧指数平均，存一张新增的全分辨率 RGBA16F 纹理（rgb 是辐亮度，a 是输入亮度的方差），1080p 约 16 MB。
  * 触发：两个历史的亮度之差超过 `sigma` × 噪声模型 + `min_relative` × 亮度。噪声模型按白噪声算两个平均各自的方差和协方差。慢历史的长度不超过快历史时不触发。
  * 跟随：慢历史直接取快历史的值（窗口 8）。快历史安静时计数加一，不安静时减一，计满 `hold_frames` 后释放，慢历史从长度 24 接着累积。跟随状态和计数存在降噪间接光纹理的 alpha 里，形式是（长度 + 64 × 跟随）/ 255；合成只读这张纹理的 rgb。
  * 方差估计：输入新息的 32 帧指数平均。新息超过估计（或 `min_relative` 下限）的 4 倍时这一帧不更新估计，所以跳变不会抬高阈值。
  * 亮度和方差都在 `RadianceToLuminance` 的空间里。它先做 `pow(radiance, 1/2.2)`，相对差值是线性空间的 1/2.2。
  * fp16 写入：写入 rgba16f 存储纹理的 float32 值被截断，`f32tof16` 也一样。每帧写回的平均每帧丢半个 ulp，原来的 32 帧历史稳定在比输入低 1.2% 的位置，快历史低 0.3%，两者相差约 0.9%，变亮和变暗的触发门槛因此不对称。现在两个历史在写入前加上半个 ulp（`RoundToFP16`），都无偏。间接光的输出因此比以前亮约 1.2%。
* cvar（前缀 `r.denoiser.diffuse_indirect.`）：`.anti_lag.enable`（true）、`.anti_lag.sigma`（5.0）、`.anti_lag.min_relative`（0.005，gamma 空间）、`.anti_lag.quiet_sigma`（2.0）、`.anti_lag.hold_frames`（16）、`.max_fast_history_length`（8）、`.max_history_length`（32，原来写死）。
* 测量（3d_viewer，地面上的 2 m 方块跳到 8.5 m 外。每个数字来自一次运行，机器共享。脚本在 `%TEMP%`：`mi_gi_antilag_ab2.py` 调 `mi_gi_antilag_diag.py` 抓帧、`mi_gi_antilag_eval.py` 出表；`mi_gi_fp16_round_test.py` 测写入舍入）：
  * 核心区（降噪后步长最大和最小的 5% 稳定地面）到达 50 / 90 / 98% 的帧数：关闭 24 / 72 / 114 和 21 / 70 / 113；默认 7 / 19 / 33 和 5 / 16 / 36；快历史自身 7 / 19 / 33 和 5 / 16 / 28。
  * 按原始 GI 的步长分档，曾经跟随的块的比例（过半开始跟随的帧，跟随降到 5% 以下的帧）：20% 以上 100%（2 到 3，31 到 46）；10% 到 20% 100%（3 到 7，32 到 35）；6% 到 10% 87% 到 90%（8 到 14，35 到 42）；4% 到 6% 20% 到 32%；2% 到 4% 约 1% 到 3%。慢历史自己也会向新值移动，两个历史的差值最高约为步长的 40%，所以能检测的最小步长约为阈值的 2.5 倍，默认参数下是 6% 到 7%。
  * 静止时的误跟随（块里过半像素跟随）：占块帧的 3.6e-5，每块帧触发 3.2e-6 次，集中在原始噪声超过 8% 的轮廓像素（约 0.6% 的块，那一档里 4.4e-4）。关闭、σ=7、6、5 四个配置的静止输出噪声相同，0.24%。
  * σ 取 7 时 6% 到 10% 的步长只有一半触发，所以默认取 5。拒绝门限取 3σ 时静止误跟随是 3.6e-5 的约 3 倍，最吵一档是 27 倍。
* macromc（一次性世界，平台上放一块石头。单次运行。`%TEMP%\mi_mc_gi_lag3.py`）：
  * 变亮核心区到达 50 / 90 / 98% 的帧数：关闭 27 / 78 / 121，默认 11 / 35 / 78，快历史自身 10 / 35 / 65。步长 10% 以上的块有 63% 到 98% 跟随。快历史的 98% 在 135 帧以后，原始 GI 自己收敛就慢，这部分延迟不在降噪器。
  * 变暗的核心区步长只有 −2.3%，原始 GI 到 90% 要 78 帧，和防滞后无关。
  * 静止时误跟随占块帧的 9.0e-4；原始噪声超过 8% 的块（约 6%）里是 1.3e-2。静止输出噪声和关闭时相同，0.54%。
* 验证层冒烟没有新增消息。GPU 时间没有量。
* 未解决：
  * 同一个 pass 里直接光的历史仍是截断写入。按同一个机理它的稳定值也比输入低约 1.2%（推算，没有单独测），TAA 等 fp16 反馈应该也有。修法相同：写入前调用 `RoundToFP16`。
  * 6% 以下的步长不跟随。要更低需要同时降低 `sigma` 和 `min_relative`，代价是噪声大的像素误跟随变多。
  * 噪声特别大的像素仍有 1% 到 2% 的块帧在跟随，每次 20 帧左右，期间噪声约为慢历史的两倍。
  * 有一次 3d_viewer 在启动阶段退出（0xC0000409，日志停在 `Failed to wait for fence`，等待上限 2 秒），当时 GPU 上有两个 CUDA 进程和一个 Blender。之后的运行没有复现，原因没有查。
  * pymi 的 `rdg:` 导出里，持久纹理在图中出现两次（上一帧的 SRV 和本帧的 UAV 同名），`#2` 是本帧的那张。详见 `HISTORICAL_LESSONS.md`。

### HashGrid 缓存的可视化与现状检查（2026-12-05。路线图 0b 的前置，缓存本身没有改）

改的是 `mi/renderer/shaders/VisualizeWorldCache.hlsl` 和 `mi/renderer/renderer/r_debug_views.cpp`。另外 `r_diffuse_indirect_lighting.h/.cpp` 把屏幕 probe 的更新射线批次存进 `DiffuseIndirectLightingData::update_ray_batch`，`HashGridCacheResources.hlsl` 修了一处越界（见下）。

* 为什么重做：
  * 原 pass 只输出滤波后的辐亮度，找不到条目时静默回退到上一帧的着色结果，分不清命中、没命中和样本不足。
  * 它不受 `r.debug.view_mode` 控制，每帧都跑。着色器对每个像素调用 `HashGrids_TouchTile`，调试视图一直在改 tile 的时间戳和更新列表。
  * 它把 `TraveledDistance` 当 0，查的是「射线起点在同一 tile 内」那一族条目。96% 的样本来自 tile 外，属于另一族。
  * 相机可见的表面不是缓存的用户。命中点能在上一帧屏幕上重投影时直接取屏幕历史，只有上一帧不可见的表面才走缓存。逐像素视图在这些表面上看到的只是旁支信息。
* 现在的结构（`r.debug.view_mode 2`）：
  * 逐像素 pass，只读。`r.debug.world_cache.mode`：0 辐亮度，1 mip，2 样本数，3 相对上一帧着色结果的误差，4 格大小和格边界，5 tile 年龄，6 方向档，7 tile 内外两族条目的有无，8 到 11 同一批量的数值（给脚本用），12 27 个方向档里样本最多的条目。`r.debug.world_cache.population` 选条目族，`.mark_miss`、`.error_scale` 见 cvar 说明。
  * 射线 pass。按 GI 的命中点列表逐条读它实际读到的格子，把当前可见的命中点画在视图上（`r.debug.world_cache.rays` 1 到 4：mip、样本数、tile 内外、读到的值），并统计进缓冲区 `HashGrid Ray Stats`（64 个 uint，布局见着色器头部，`rdg:` 按名字导出）。
  * 三个计数缓冲区起了名字，可以导出：`HashGrid Active Tile Count`、`HashGrid Update Tile Count`、`HashGrid Free Tile Count`。
  * 验证层冒烟：13 个逐像素模式和 4 个射线绘制模式都跑过，只有原有的三类消息。
* 脚本在 `%TEMP%`：`mi_hg_modes.py`（3d_viewer 抓模式、静止统计、相机运动）、`mi_hg_reset.py`（重置后逐帧）、`mi_hg_stats.py`（解码统计表）、`mi_mc_hg.py`（macromc 一次性世界）、`mi_hg_val_smoke.py`。
* 3d_viewer 灯房（每个数字来自一次运行，机器共享）：
  * 静止 150 帧后，每帧 62.4 万条更新射线（每帧一半的 tile 各发一个 probe，每个 64 条），27 万条命中进缓存（43%），其余走屏幕历史或打到天空。读到的 mip 0/1/2/3 占 0.91/0.054/0.019/0.016，87% 的射线读到攒满 128 个样本的格子。再静止 300 帧，mip 0 升到 0.97。
  * 读到的值和当帧样本的均值（辐亮度空间，绿通道）之比是 0.9986。偏差 −0.14%，量级和 fp16 截断对每帧二十几个样本的格子的预期相符，对画面没有影响。
  * 活跃 tile 3.9 万（占 65,536 的 60%），每帧更新 2.07 万个。重置后 26 帧内涨到 4.8 万，第一批到期后回落到 3.9 万。
  * 重置后的收敛：读 mip 0 的射线占比在第 0、11、31、49 帧是 0%、31%、65%、76%。
  * 慢速平移（俯视机位，每帧 2.5 cm）：读 mip 0 的占比从 0.873 降到 0.827，读 mip 3 的从 2.3% 升到 4.6%，停住后约 60 帧恢复。tile 峰值 4.39 万。
  * 逐像素视图在可见表面上：相机方向档里 81% 的像素没有条目；取 27 个方向档里最好的，71% 有条目，其中 68% 读 mip 3。这些数字说明的是可见表面不走缓存，不是缓存的质量。
* macromc（一次性世界，站在平台上。单次运行）：
  * 低头看近处：每帧 98.5 万条射线，9.0 万条进缓存（9.1%）。tile 池用满（65,536，空闲 0），每帧 715 条命中（0.8%）分不到 tile，辐射度保持 0。看地平线时用到 97%。
  * 转身：第一帧 6,196 条命中（10%）分不到 tile，86.5% 的射线读 mip 3。120 帧后读 mip 0 的占 62%，读 mip 3 的 22%。转身前的稳态是 72% 和 11%。
  * 按格大小：63% 的缓存命中在 6.25 cm 的格子里，24% 在 12.5 cm，这两档约 1% 旁路。0.5 m 的格子 8% 旁路，1 m 27%，2 m 42%，4 m 以上 55% 到 76%。
  * 进入缓存的射线占发出射线的 5% 到 9%。
* 修掉的：哈希表探测越界。`HashGrids_Find` 和 `HashGrids_FindAndAllocate` 最多探测 8 个槽，每桶 2 个槽，槽号是桶号×2+序号。最后三个桶溢出时槽号越过缓冲区末尾（最多 6 个 uint），`InterlockedCompareExchange` 写到表外，验证层看不到。现在探测到表尾就停，按表满处理。
* 没有改、留给 0b 的问题：
  * tile 池和寿命对 macromc 的视野不够：65,536 个 tile、30 帧寿命，分配失败的射线得到 0。至少应当在分不到 tile 时退回成旁路，用射线自己的样本。
  * 条目碎片化：一个条目由 tile、层、格大小档、tile 内外和 27 个方向档共同决定。macromc 每个 tile 每帧约 4.5 个样本，3d_viewer 是 13 个，所以收敛更慢、读粗 mip 的更多。漫反射表面的辐亮度几乎和方向无关，方向档是否需要可以讨论。
  * 32 m 以外格子大于 0.5 m，大部分命中离射线起点不到一格，走旁路，得不到滤波。
  * 参数写死（格大小、级联半径、寿命、样本上限、目标样本数）。基础格大小名义上是 0.1 m，经 `floor(log2(0.1))` 之后实际是 0.0625 m。
  * 3d_viewer 里静止时也有每帧十几到两百多次哈希探测失败（热区连续 8 个槽被占），和 tile 不够无关。
  * 其中两处在 2026-12-06 修掉（池空时槽里留着旧的 tile 索引、新 tile 第一帧的样本被清掉），见下一节。

### HashGrid 缓存的分档统计与两处修复（2026-12-06。远场设计的前置）

改的是 `mi/renderer/shaders/resources/HashGridCacheResources.hlsl`、`HashGridWorldCache.hlsl`、`VisualizeWorldCache.hlsl`、`renderer/r_world_radiance_cache.h/.cpp`、`r_diffuse_indirect_lighting.cpp`、`r_debug_views.cpp`。

* 这一节的数字都在旧的方向键下测的（27 档，方向不混法线）。同一天稍后默认键改成了六个面加法线均值，见「方向键的两个开关」。

* 开关 `r.debug.world_cache.tile_stats`（默认关）。开：缓存里每个 tile 多存一个 uint2（位置哈希、词条特征的打包），缓存自己按档记 tile 的分配和丢失。关：带 `HASHGRIDS_TILE_INFO` 宏的着色器变体不编译，统计用的缓冲区不创建，运行时和以前一样。打开时缓存重置。要配合 `r.debug.view_mode 2` 和 `r.debug.world_cache.rays`。

* 导出（`rdg:` 按名字，布局见 `VisualizeWorldCache.hlsl` 头部）：
  
  * `HashGrid Ray Stats` 从 64 个 uint 扩到 256 个。新增：按档的无 tile 命中（64 到 73）、读到错 tile 的命中（74）、各档读各 mip 的命中（80 到 119）、各档读到攒满格子的命中（120 到 129）。
  * `HashGrid Tile Stats`（512 个 uint，每档 32 个）：活跃 tile、年龄、整块 tile 的样本数分布、tile 内外、主轴、在用的方向档、Σlog2(1+样本数)。
  * `HashGrid Tile Events`（每档 16 个），缓存自己记的：请求、分到 tile、池空、哈希表满、过期、重插入时丢失、保留。
  * `HashGrid Tile List`（每个活跃 tile 两个 uint4）、`HashGrid Hit Keys`（每个命中一个 uint4，一帧最多 262,144 个）。

* 档是 log2(格大小)+4，由命中点到相机的距离决定：近场 L0 到 L2（格 0.0625 到 0.25 m，32 m 内），中场 L3 到 L6（0.5 到 4 m，32 到 512 m），远场 L7 起（8 m 起，512 m 起）。射线统计在第 9 档封顶。

* 修掉的两处（原有问题）：
  
  * 池空时哈希槽里留着上一帧的 tile 索引。`HashGrids_AllocateTile` 先抢到槽，再从空闲链表取 tile；取不到时直接返回，`HashGrids_BucketTileIndexBuffer` 从不清空。同一词条在这一帧后面的命中按这个旧索引存样本、读辐射度。现在取不到 tile 时把槽里的索引写成 `INVALID_UINT`，这些命中按无 tile 处理。修前 macromc 低头（池满）每帧 702 条命中读错 tile，3d_viewer 每帧转身 90° 是 2,500 条，修后都是 0。没有辐射度的命中相应从 1,000 升到 1,700（macromc），从 5,121 升到 8,374（3d_viewer）。
  * 新 tile 第一帧的样本被清掉。帧内顺序是采样（分配 tile）、存样本、`Render_UpdateHashGridCache`（清空新 tile、滤波）、读。清空 pass 把格子值和样本暂存区一起清零，暂存区里正是新词条第一帧的样本。修前每个当帧新分配的 tile 在帧末样本数都是 0（3d_viewer 134/134，macromc 978/978），这些命中当帧读到 0；之后没再被命中的 tile 一直空着，macromc 看地平线时占活跃 tile 的 31%。格子值要清，复用的 tile 还带着上一个词条的辐射度。暂存区不用清，滤波在每次更新后把它清空。现在只清格子值。修后空 tile 是 0；各档每个 tile 的平均 log2(1+样本数) 比修前高 0.1 到 0.6。
  * 分不到 tile 的命中辐射度仍然是 0，见上一节留给 0b 的第一条。

* 测量（macromc 一次性世界，站在平台上，视线静止 150 帧后取 32 帧的平均。每个数字来自一次运行，机器共享）：
  
  |        | 命中 / 帧 | 旁路  | 活跃 tile | 占池  | 新分配 / 帧 | 过期 / 帧 | 池空 / 帧 | 表满 / 帧 | 平均 log2(1+样本数) | 换成六个面投影后的条目 |
  | ------ | ------:| ---:| -------:| ---:| -------:| ------:| ------:| ------:| --------------:| -----------:|
  | 低头，近场  | 73,328 | 1%  | 32,560  | 50% | 106     | 109    | 518    | 208    | 5.75           | 50%         |
  | 低头，中场  | 8,364  | 32% | 18,646  | 28% | 168     | 161    | 360    | 36     | 3.90           | 58%         |
  | 低头，远场  | 6,376  | 60% | 10,201  | 16% | 122     | 124    | 268    | 18     | 3.57           | 53%         |
  | 地平线，近场 | 18,789 | 1%  | 23,363  | 36% | 213     | 205    | 0      | 25     | 4.70           | 59%         |
  | 地平线，中场 | 7,103  | 36% | 20,720  | 32% | 305     | 300    | 0      | 18     | 3.33           | 52%         |
  | 地平线，远场 | 4,861  | 65% | 13,790  | 21% | 234     | 234    | 0      | 10     | 2.98           | 51%         |
  
  * 低头：每帧 98.5 万条射线，9.0 万条命中进缓存，池是满的（65,536）。每帧 395 个新词条分到 tile，1,143 个因池空失败，263 个因哈希表连续 8 个槽被占失败。1,700 条命中（1.9%）没有得到辐射度。
  * 地平线：每帧 53.1 万条射线，3.1 万条命中，池用了 97%。
  * 每帧被触碰的 tile：近场 15% 到 45%，中场 9% 到 23%，远场 9% 到 16%。整个生命周期不超过 7 个样本的 tile：中场 30% 到 64%，远场 49% 到 69%。
  * 同一个（tile 位置、层）上平均有几个方向档的条目：近场 1.6 到 4.5 个，中场 1.8 到 3.6 个，远场 2.6 到 3.0 个。每个 tile 位置沿主轴有 2.7 层（远场）到 6.9 层（近场）。

* 请求过的词条（16 个采样帧，跨 31 帧，每 2 帧取 1 帧）：
  
  |        | 请求过的词条 | 只在 1 个采样帧出现 | 它们占的命中 | 按六个面投影计 | 不分方向计  | 六个面且不分层计 |
  | ------ | ------:| -----------:| ------:| -------:| ------:| --------:|
  | 低头，近场  | 39,902 | 28%         | 1.0%   | 17,513  | 10,154 | 3,466    |
  | 低头，中场  | 20,053 | 47%         | 8.2%   | 12,089  | 9,491  | 3,401    |
  | 低头，远场  | 16,971 | 59%         | 11.3%  | 9,592   | 7,186  | 4,114    |
  | 地平线，近场 | 20,442 | 37%         | 2.6%   | 12,042  | 8,437  | 2,640    |
  | 地平线，中场 | 15,231 | 54%         | 9.1%   | 8,234   | 5,943  | 2,920    |
  | 地平线，远场 | 14,202 | 60%         | 14.2%  | 7,589   | 5,382  | 3,579    |
  
  * 命中集中在少数词条上：在中场和远场，40% 到 60% 的命中落在 16 个采样帧里出现 8 次以上的词条上，这类词条只占词条数的 4% 到 7%。

* 视线变化（每帧记录 32 帧）：
  
  * 转身（从地平线转到身后）：第 0 帧 5.8 万条命中，2,451 个新词条分到 tile，7,519 个池空，1,662 个表满，读 mip 0 的占 6%。第 20 帧池里才有空位。之前视角的 tile 分批过期，第 28 帧过期 4,308 个，活跃 51,400。32 帧平均每帧 4,025 条命中没有辐射度。
  * 前进（每帧 0.5 m）：第 12 帧池接近满（剩 2,434），第 16 帧起每帧 3.8K 到 6.7K 个新词条池空。平均每帧 7,453 条命中（16%）没有辐射度。
  * 翻转（低头和地平线逐帧交替）：第 0 帧 15.6 万条命中，16,778 个词条池空，5,987 个表满，读 mip 0 的占 7%。之后每帧 6.7 万到 7.0 万条命中，池 98% 到 100%，读 mip 0 的占比从第 4 帧的 8% 升到第 28 帧的 51%。

* 3d_viewer 灯房（全部在近场）：静止时活跃 tile 40,618（62%），每帧新分配 156、过期 157、表满 14，读 mip 0 的占 88%。同一个（tile 位置、层）平均 9.05 个方向档的条目，按六个面投影计是现在的 26%。每帧转身 90° 时池用到 98%，每帧 2,243 个词条池空、4,979 个表满，8,374 条命中（1.2%）没有辐射度。

* 近场 tile 的去向（`%TEMP%\mi_hg_near.py`，把列表里的位置哈希反解成世界坐标。macromc，第 28 帧，单次运行）：
  
  * 低头：近场 32,434 个 tile 落在 1,435 个世界 tile 上（0.5 m 的 588 个，1 m 的 436 个，2 m 的 411 个）。每个世界 tile 的条目数中位数是 26、10、6，最多 277。75 个世界 tile（5%）各有 65 个以上条目，合起来占条目的 30%、命中的 56%；563 个（39%）不超过 8 个条目，合起来占命中的 0.6%。
  * 位置：4 到 8 m 占 tile 的 60%、命中的 65%；8 到 16 m 占 17% 和 21%；16 到 32 m 占 10% 和 3%。85% 在视线以下 3 到 6 m 的表面上。
  * 键的各部分：主轴水平（从侧面看）的条目占 88%，8 个层各占 11% 到 14%，tile 外一族占 89%。同一（位置、层、主轴、内外）平均 2.2 个方向档，44% 只有一个。方向档 (+1,+1,+1) 独占 tile 的 56%，服务 35% 的命中。没有重复词条（65,536 个 tile 里 65,535 个不同的键）。
  * 这一帧 58% 的近场 tile 一次也没被读，它们平均 7 帧前被读过、攒了 49 个样本。8% 的 tile 服务了 74% 的命中。
  * 分不到 tile 的 828 条命中（近场的 1.1%）落在 604 个词条上，98% 在已有条目的世界 tile 上，缺的是新的方向、层或内外组合。
  * 看地平线：近场 23,376 个 tile 服务 18,885 条命中，78% 这一帧没被读，方向档 (+1,+1,+1) 占 79%。

* 口径：
  
  * 只统计漫反射 GI 的命中。高光通路的次要命中（`Render_ShadeSecondaryHitsWithDirectLighting`）也分配和触碰 tile，不在射线统计和键导出里。地平线视角每帧触碰约 9,800 个 tile，漫反射命中覆盖约 8,900 个。
  * 键每 2 帧取 1 帧，只在没被采样的帧里出现的词条没有计入，"请求过的词条"是下界。
  * 体积通路的命中（`VolumeIndirectLighting.hlsl`）没有编译，不计。
  * 键的比较有一处例外：两个方向的主轴不同、而被丢掉的那两个坐标相等时，哈希和格子偏移都相同，它们是同一个词条。3d_viewer 里 2.7% 的命中属于这种情况，统计时按不同词条计，略微多算。

* 脚本在 `%TEMP%`：`mi_hg_tiles.py`（抓取，`--app viewer|mc`）、`mi_hg_report.py`（分档表）、`mi_hg_keys.py`（词条的复用和方向键）、`mi_hg_off_check.py`。数据在 `%TEMP%\zcode_scratch\hashgrid\`：`tiles_mc2`（修后）、`tiles_mc1`（修前）、`tiles_viewer4`、`tiles_viewer3`。

* 验证：ctest 27 项通过。关着 cvar 启动 3d_viewer，日志里没有统计变体，没有错误。

### 方向键的两个开关（2026-12-06。默认都开：六个面加法线均值）

改的是 `HashGridCacheResources.hlsl`（`HashGrids_GetEntryKey`、`HashGrids_AllocateTile`，新增 `HashGrids_GetEntryDirection`）、`DiffuseIndirectLighting.hlsl` 的调用点、`VisualizeWorldCache.hlsl`、`r_world_radiance_cache.h/.cpp`、`r_debug_views.cpp`。

* `r.world_cache.six_face_direction`（默认开）。开：方向只分主轴和正负，共六个面，`Features1 = uint3(主轴 * 2 + 为负, 0, 0)`。关：27 档。27 档的量化两种情况下都算，写进 tile 信息的方向位。

* `r.world_cache.direction_with_normal`（默认开）。开：选词条的方向是命中点几何法线和 view dir 的均值，`normalize(normalize(N) + V)`，法线先翻到射线来的那一侧。之后的量化（27 档或六个面）、主轴、格子偏移、层数都用这个方向。法线取自命中材质的 `ShadeMaterial.Normal`，`TraceVisibilityRays.hlsl` 填的是几何法线（对着射线翻过，每分量 10 位）。没有表面的命中传 0，方向不变。关：方向就是 view dir。

* 两个开关独立。任一个切换都让每个词条换哈希，缓存重置（`HashGridPersistentData::MakeSureExists` 记着创建词条时用的键）。

* 着色器变体：不带宏的默认变体就是默认键，着色器库启动时预编译的是它，GI 每帧用的也是它。开关关掉时加宏 `HASHGRIDS_27_DIRECTION_BINS`、`HASHGRIDS_DIRECTION_WITHOUT_NORMAL`，这些变体在第一次用到时才编译，`AddHashGridCacheShaderMacros` 按开关状态加。没有用 `GetShaderOptionalMacros` 在启动时枚举排列：那样每次启动多编译三个 GI 着色器，默认路径还落在带宏的变体上。

* 调试视图跟键走：逐像素 pass 多绑了 `G_GeometryNormal`，用像素的几何法线做同样的混合；`Hit Keys` 重算键时传命中材质的法线。Tile 信息里的方向档和主轴是混合后的方向的。体积通路（`VolumeIndirectLighting.hlsl`，未编译）用默认参数，方向不变。

* 冒烟（`%TEMP%\mi_hg_normal_smoke.py`，3d_viewer 灯房，一次运行）：默认启动后的 120 帧里 GI 着色器没有被按需编译（只有 `MakeTileScreenProbeHeaderIndexShader`，和这次改动无关），打开调试视图也没有。四种组合加上统计开关，九个阶段都出图，日志没有错误；关掉开关时对应的变体按需编译，回到默认时没有。活跃 tile：默认 4,341，只关六面 19,223，都关 40,517，只关法线 10,612，回到默认 4,390。逐像素视图里有词条的像素：默认 28% 到 29%，27 档加法线 23%，都关 11% 到 12%，六个面不加法线 25%。macromc 用一次性世界按默认配置抓了两个场景，日志没有错误。

* 键的核对（`Hit Keys`，按词条的位置、档、层、主轴、正负分组，六个面下方向档不进键）：3d_viewer 静止一帧 208,028 条有 tile 的命中分成 2,973 组，没有一组落在两个 tile 上。macromc 低头 32 帧里 3 帧、地平线 32 帧里 0 帧各有一组例外，3d_viewer 72 帧里 2 帧，见下面「核对时看到的两处」。换回旧键的对照：3d_viewer 一帧 7,918 组里 5,876 组有多个 tile。

* 统计（和上一节同口径：macromc 站在平台上静止 150 帧后取 32 帧，3d_viewer 灯房静止 150 帧后取 24 帧。每列来自一次运行，机器共享）：
  
  活跃 tile：
  
  |                    | 27 档   | 六个面    | 法线均值   | 两个都开（默认） |
  | ------------------ | ------:| ------:| ------:| --------:|
  | macromc 低头，近场      | 32,560 | 19,324 | 8,177  | 3,263    |
  | macromc 低头，中场      | 18,646 | 15,098 | 10,129 | 5,256    |
  | macromc 低头，远场      | 10,201 | 8,940  | 7,052  | 3,854    |
  | macromc 地平线，近场     | 23,363 | 14,114 | 5,449  | 2,580    |
  | macromc 地平线，中场     | 20,720 | 11,007 | 8,917  | 4,608    |
  | macromc 地平线，远场     | 13,790 | 7,096  | 6,492  | 3,598    |
  | 3d_viewer 静止       | 40,618 | 10,624 | 19,170 | 4,390    |
  | 3d_viewer 平移       | 41,956 | 11,030 | 19,692 | 4,553    |
  | 3d_viewer 每帧转身 90° | 64,359 | 19,000 | 30,706 | 6,719    |
  
  下面各条的次序都是 27 档、六个面、法线均值、默认。
  
  * 池空和表满：macromc 低头每帧池空 1,145、表满 262；六个面 0 和 38；法线均值 0 和 0；默认 0 和 0。3d_viewer 转身每帧池空 2,243、表满 4,979，三个新键下都是 0。
  * 每帧新词条：macromc 地平线 751，352，244，91。3d_viewer 静止 156，20，108，13。
  * 读 mip 0 的占比：macromc 地平线 74%，84%，85%，92%。3d_viewer 静止 88%，98%，96%，99%。
  * 每个 tile 的平均 log2(1+样本数)：macromc 地平线 3.80，4.55，4.38，5.36；3d_viewer 静止 6.40，8.15，5.79，7.72；macromc 低头近场 5.75，6.10，5.30，6.67。只看法线均值时样本数反而比 27 档少，和六个面同开时比 27 档多。
  * 空闲 tile：macromc 低头 0，17,453，36,806，50,929。
  * 命中数在各键下相差 1% 到 2%。

* 核对时看到的两处（命中的存和读走的是同一次算出的键，两处都不改变命中读到的值）：
  
  * 哈希里的主轴格坐标没有夹。`BucketHash` 用 `DroppedAxisCoord` 的原值，tile 信息里存的是夹到 63 以后的值。macromc 低头 32 帧、46.8 万个活跃 tile 观测里，119 个的信息对不上自己的哈希；按信息重算，差的都是「位置哈希 + 8」。也就是命中落在 tile 沿主轴的远边上时，这个坐标偶尔算成 8（正常 0 到 7），得到一个和邻格不同的词条。都在远场（档 7、8、11），主轴 x、负方向；窗口里新出现 3 个。这一段哈希是原有代码。每帧空闲加活跃都是 65,536，没有 tile 在活跃列表里出现两次。
  * 调试导出重算的键偶尔和生产时的不同。macromc 的 3 组例外里 2 组是这种（另一组是上面坐标为 8 的）：那条命中的 slot 指向的 tile 自己是自洽的，导出算出的位置哈希、方向档和它的不同。约占命中的十万分之一，只影响统计脚本，没有查原因。3d_viewer 的 2 组没有查。

* 没有量的：
  
  * 画面。各键下 GI 通道的差异和噪声对照都没有做，上面的数字只说明条目的数量和样本的集中程度。
  * 六个面的代价。同一个面里不同方向的辐射度被平均。按词条比较出的 31% 混进了位置差异，作废；按格子的版本没有跑。
  * 默认键下 macromc 的转身、前进、翻转三个场景；坐标算成 8 的原因。

* 脚本在 `%TEMP%`：`mi_hg_normal_smoke.py`（3d_viewer 冒烟，含键的核对）、`mi_hg_ab_brief.py`（两个抓取的分档对照，`mi_hg_ab_stats.py` 的精简版）。默认配置直接抓，不用 `--cvar`；要旧键用 `--cvar r.world_cache.six_face_direction=0 --cvar r.world_cache.direction_with_normal=0`。按方向档聚合的脚本在默认键下要掩掉方向位（`mi_hg_report.py --six-face`、`mi_hg_keys.py --six-face`）。数据在 `%TEMP%\zcode_scratch\hashgrid\`：`default_mc`（d1）、`default_viewer`（d1）、`dup_mc`（u1，带 tile 列表）、`default_on_smoke`；上一轮的 `six_mc`（s6）、`six_viewer`（s6）、`normal_mc`（n1）、`normal_viewer`（n1）。

### 中场和远场缓存的寿命：设计前的测量（2026-12-06）

寿命和上限随后实现了，见「分区的 tile 寿命和上限」。

* 现状：`TileLifeSpan = 30` 写死在 `r_world_radiance_cache.h` 的 `FillUniformBufferForHashGridCache`。三个区共用 65,536 个 tile 和一张每帧清空重建的表。`ReInsertHashGridTiles` 在帧首释放超过 30 帧没被读的 tile。

* 静止视角（macromc 一次性世界，默认键，静止 150 帧后记录 100 帧，单次运行。`%TEMP%\mi_hg_ttl.py`，数据在 `%TEMP%\zcode_scratch\hashgrid\ttl_mc`，标签 g1）：
  
  |        | 寿命 30 留下的条目 | 寿命 60 | 寿命 100 | 按对数外推到 600 | 隔了 31 到 100 帧又被要回来的条目 | 这些命中占全区的 |
  | ------ | -----------:| -----:| ------:| ----------:| ---------------------:| --------:|
  | 中场，低头  | 5,199       | 5,968 | 6,485  | 约 8,300    | 1,144 / 6,499         | 0.2%     |
  | 中场，地平线 | 4,537       | 5,346 | 5,927  | 约 8,000    | 1,252 / 5,937         | 0.3%     |
  | 远场，低头  | 5,982       | 7,145 | 7,999  | 约 11,000   | 1,756 / 8,014         | 0.4%     |
  | 远场，地平线 | 5,351       | 6,588 | 7,491  | 约 10,700   | 1,902 / 7,513         | 0.7%     |
  
  * 条目按记录到的命中算，高光通路的命中不在内，缓存里的 tile 略多（地平线视角中场 4,568 个 tile 对 4,537 个条目）。
  * 外推是对寿命取对数以后的线性拟合（30、60、100 三个点），没有实测。
  * 下一帧被读的概率随年龄下降：中场是 31% 到 37%（1 帧）、16% 到 18%（4 帧）、6% 到 7%（15 帧）、3%（29 帧）。远场是 23% 到 27%、13% 到 15%、6% 到 7%、3%。静止视角下每个区有 16% 到 50% 的 tile 当帧被读。

* 运动时的新 tile（默认键，每个场景 32 帧，单次运行。g2）：转身稳定以后中场每帧 27 个、远场 105 个；每帧前进 0.5 m（32 帧共 16 m）是中场 108、远场 146；逐帧翻转是中场 96、远场 126，翻转的第一帧中场 1,229。按这个出生率，600 帧的寿命不加封顶会超出池子。

* 读到的一条代码路径，没有观察到：`ReInsertHashGridTiles` 里，一个 tile 重插入时如果槽里已经是相同的哈希（32 位哈希撞车），这个 tile 既不保留也不释放。各次抓取里空闲加活跃每帧都是 65,536，窗口内没有丢过 tile。驻留的 tile 变多以后更容易碰到。同一天稍后改掉了，见「分区的 tile 寿命和上限」。

* 没有量的：每帧重建哈希表的 GPU 时间，现在的工具导不出单个 pass 的时间。驻留 2 万到 5 万个 tile 时这一项是否可见，决定中场的冷 tile 要不要从每帧重建的表里分出去。

### 分区的 tile 寿命和上限（2026-12-06。中场留在 hash grid 里的做法已经实现）

改的是 `shared/SharedHashGridCache.hlsl`、`resources/HashGridCacheResources.hlsl`、`HashGridWorldCache.hlsl`、`VisualizeWorldCache.hlsl`、`renderer/r_world_radiance_cache.h/.cpp`、`r_diffuse_indirect_lighting.cpp`。

* 三个区：近场是档 0 到 2（32 m 内），中场是档 3 到 6（32 m 到远场），远场是档 7 起（512 m 起）。
* 每个 tile 常驻记着自己的档（`HashGrid Tile Level`，分配时写）。以前只有开着统计时才记。
* 寿命按区取：`r.world_cache.near_tile_life_span`（30）、`mid_tile_life_span`（600）、`far_tile_life_span`（600）。写死的 30 帧常量去掉了。
* 每区的 tile 数上限：`r.world_cache.mid_tile_budget`（24,576）、`far_tile_budget`（16,384），0 是不限。近场没有上限。
* 帧首多两个 pass。`CountHashGridTileAges` 把上一帧的 tile 按区、按 16 帧一档计数。`PickHashGridTileEvictAges` 给每个区定一个保留年龄，通常是寿命，区内 tile 超过上限时降到刚好装进上限的那一档。`ReInsertHashGridTiles` 释放年龄大于保留年龄的 tile。每帧只释放超出的部分，上限会多留最多一档。保留年龄从 `HashGrid Tile Evict Age`（4 个 uint：近、中、远）导出。事件 7 是因上限释放的 tile，按档计数。
* 顺手改的一处：重插入时撞上相同哈希的 tile 以前既不保留也不释放，现在放回池子，记事件 8。
* 调试视图：tile 年龄的颜色按该像素所在区的寿命算。tile 统计里年龄的后两档改成 8 到 31 帧和 32 帧以上。

静止视角（macromc 一次性世界，默认键，静止 700 帧后取 32 帧，单次运行。寿命 30 的对照是 150 帧后的 32 帧。远场这里只算档 7 到 9）：

|        | 活跃 tile：寿命 30 | 寿命 600 | 每帧新 tile：寿命 30 | 寿命 600 | 读 mip 0：寿命 30 | 寿命 600 | 平均 log2(1+样本数)：寿命 30 | 寿命 600 |
| ------ | -------------:| ------:| --------------:| ------:| -------------:| ------:| --------------------:| ------:|
| 低头，中场  | 5,256         | 8,645  | 36             | 2      | 72%           | 78%    | 5.02                 | 5.24   |
| 低头，远场  | 3,854         | 6,293  | 29             | 1      | 65%           | 80%    | 4.54                 | 5.09   |
| 地平线，中场 | 4,608         | 8,257  | 38             | 2      | 86%           | 91%    | 5.03                 | 5.74   |
| 地平线，远场 | 3,598         | 6,217  | 34             | 1      | 67%           | 83%    | 4.50                 | 5.67   |

* 中场的条目数和上一节的外推一致（8,000 到 8,300）。远场算上全部远场档是 11,145 和 10,758，也和外推一致。静止时中场和远场每帧只新出生 2 到 4 个 tile。
* 远场受益最明显：读 mip 0 的占比提高 15 个百分点左右。
* 驻留 21,600 到 23,100，池子空着 65%。空闲加活跃每帧都是 65,536。

上限的行为（单次运行）：

|                                  | 活跃 tile（最小到最大）  | 每帧因上限释放，平均（最大） | 保留年龄的最小值 |
| -------------------------------- | ---------------:| --------------:| --------:|
| 每帧前进 0.5 m，上限压到 5,000 和 6,000：中场 | 4,551 到 5,641   | 107（670）       | 15       |
| 同上，远场                            | 5,644 到 7,065   | 188（720）       | 15       |
| 逐帧翻转，上限压到 5,000 和 6,000：中场       | 4,139 到 6,848   | 122（1,330）     | 15       |
| 同上，远场                            | 4,011 到 7,409   | 253（2,173）     | 15       |
| 每帧前进 0.5 m 共 240 帧，默认上限：中场       | 5,949 到 14,535  | 0              | 600      |
| 同上，远场                            | 12,741 到 16,441 | 9（204）         | 255      |

* 上限会多留一档，压低的上限下最多超出一千多。三种情况下都没有分不到 tile 的命中，没有事件 8。
* 240 帧前进（共 120 m）时远场顶到了默认的 16,384，开始按年龄释放。中场到 14,535，没有碰上限。

验证：构建无警告。3d_viewer 冒烟九个阶段无报错，默认键下活跃 tile 和改动前一致，没有 uniform buffer 大小不匹配的警告。macromc 三次抓取日志没有错误。ctest 没有重跑。

没有量的：画面；每帧重建哈希表的 GPU 时间（驻留从 1.3 万涨到 2.3 万）；真实速度下长时间移动时中场的数量。

脚本在 `%TEMP%`：`mi_hg_zone.py`（按区的 tile 表，读 `mi_hg_tiles.py` 的抓取，抓取现在多导出 `HashGrid Tile Evict Age`）。数据在 `%TEMP%\zcode_scratch\hashgrid\ttl2_mc`：t1（静止 700 帧）、t2（压低上限的运动）、t3（240 帧前进）。

远场的独立索引和 cold atlas 还没有做。

### 通用 DrawRegistry 与 History HiZ（c65b854、421e8b5、bc91ab8）

实现和验收数据见 [GENERAL_CULLING_PLAN.md](../planning/gigavoxel/GENERAL_CULLING_PLAN.md) 第 11 节。

* GigaVoxel 和 StaticMesh 共用持久 DrawRegistry，主光栅可以走 CPU 或 GPU 通用视锥剔除，History HiZ 使用独立的最远深度金字塔。额外的 128×128 m 正交 CullView 验证过独立输出、History 生命周期和 viewport 失效，没有接入实际阴影 pass。材质的 forward/double-sided 变化通过材质反向引用推进 mesh raster revision，adapter 能迁移对应 DrawBatch。
* 默认是 `r.draw_registry.enable=true`，`gpu_culling=false`，`gpu_draw=false`，`history_hiz=false`。同会话性能采样里的流送集合不同，History 后的真实可见数也还没有读回，暂时没有总体收益结论。
* device lost 调查中定位到 cull 在 item/range 上传前执行，compute 因而读到旧 mirror。输入已改为 cull 前显式有序上传，稀疏输出先清零，CPU、GPU 和公共间接发射路径都加了容量及工作量上限。修复后的命令对照和画面回归中没有再出现 device lost，其他触发路径未覆盖。
* 待补：StaticMesh geometry 内容变化和实例删除；GigaVoxel 热子块与整节点删除、ID 复用、冷热迁移和几何堆扩容；实际窗口 resize/disocclusion 的更多全屏时序。GPU 实际可见计数读回和控制流送集合后的性能复测也未做。
* 动态全屏 A/B 受既有 ZMQ 导出不稳定阻塞：多次服务端记录所有 part 已发送，客户端 60 秒内收不到元数据。一次带时间戳的运行里服务端在请求后 26 ms 回复，问题仍未定位。suspended、隐藏窗口和降低分辨率都没有消除该现象，因此动态验收改用小 buffer；一组非 suspended 全屏对照还因两次导出之间视角改变而废弃。
* `mi/rdg/rdg_builder.cpp` 仍从 moved-from 的 `culled_edges` / `culled_pass_heads` 读取前驱计数（`graph->edges_ = std::move(culled_edges)` 之后的循环）。一次全局改动已撤回，需要独立图调度测试后单独修复。

### Debug UI（ImGui，c75f1c8）

代码在 `applications/macromc/ui/`。2026-11-27 按决定拆掉了自制的声明式 UI 抽象层，调试 UI 直接调 ImGui。成品游戏 UI 走单独的 3D 绘制流程和自定义 shader，不经过这一层。调试脚本在 `temp/pq/ui_*.py`，会话类是 `temp/pq/ui_session.py`。

* 结构：一个 `DebugUi` 类，按窗口拆在 `ui/src/*_window.cpp`，对外头文件 `include/ui/debug_ui.h` 不包含 `<imgui.h>`。不依赖 ImGui 的部分是 `TimeSeries`、`UiImage`、指令补全和 `TerrainMap`。UI 跑在主线程，应用每帧交一份 `DebugSnapshot`；`RenderTo` 在渲染线程把绘制数据画进 backbuffer。Profiler 指标由 gameplay 线程每 6 tick 发布，宏观地形在 `StageS0_Registry` 发布，两者都在 `gameplay_debug_mutex_` 下；帧历史和 GPU 分段由 `RenderThreadContext` 在 `frame_timing_mutex_` 下发布。
* 窗口：状态栏显示 FPS、帧时间、渲染线程耗时、GPU 时间、区块、上传和网格数，带 tooltip，右端是 Console、Debug、Overlay 三个开关。Console 有级别过滤、换行的日志、用法行、补全列表和输入框。Debug 窗口有 Performance、Streaming、Renderer、Camera、Profiler、Terrain、Commands 七个标签页。`get_status` 返回 `frame_ms`、`render_thread_ms`、`rhi_wait_ms`、`gpu_wait_ms`、`gpu_ms`；`mc debug dump` 打印上一帧 GPU 时间最长的 24 个图段。
* 控制台：Tab 补全；有多个候选时再按 Tab 逐个循环；候选唯一且在行尾时补一个空格。Up/Down 翻历史。书签名、标签页名、地形图层名和 on/off 都有补全和参数说明。
* 开关语义：Debug 开的是菜单里的调试窗口。Overlay 让调试窗口在菜单关闭后留着，不接收输入。Overlay 跟着窗口走：打开 Overlay 会带上窗口，关掉窗口会关掉 Overlay。菜单关闭时执行 `mc ui debug on` 会打开 Overlay。
* 指令：`mc ui console|debug [on|off|toggle]`、`mc ui tab <tab>`、`mc map view <x> <z> <width_m>`、`mc map layer <layer>`、`mc map sample <x> <z>`（同步回复）、`mc map tp <x> <z> [altitude_m] [pitch_deg]`。
* 地形页有 13 个图层。滚轮绕光标缩放，跟随玩家时绕玩家；拖动平移；单击选传送目标，双击传送；到达高度、俯仰和是否朝北在地图下方设置。
* 显示缩放：UI 用逻辑坐标，`--scale 2` 时窗口和字体都是两倍像素。这台机器的显示器是 200% DPI（`GetDpiForWindow` 返回 192），默认 scale 下字体是 13 物理像素。
* 没有验证：
  * 窗口有焦点时的鼠标路径。ImGui 的 GLFW 后端在窗口有焦点时每帧喂真实光标的像素位置，`DebugUi::BeginFrame` 里补了一个除以 scale 的事件盖过它。这段只有代码推理，测试会话没有拿到前台焦点。
  * 一次运行里 `mc map view` 之后 Follow player 复选框显示勾选而视图停在指定的中心；之后三次运行里没有复现，其中一次是同样的连续发送，原因没有找到。
  * bypass（`MI_BYPASS_RHI_THREAD`）构建没有试。
  * 各标签页只有截图目检，Console 和 Terrain 之外的控件没有逐个操作。scale 取 1 和 2 以外的值没有试。
  * 没有写单元测试。

### RenderSpace 与大世界精度（2026-11-29，bc91ab8）

基线提交为 `421e8b5`。采用 snapped RenderSpace：CPU 保留权威世界状态，GPU 光栅、运动矢量、TAA 和 PTLAS 使用相对当前 render base 的 float 坐标。这是这套设计唯一的文字记录。

* CPU 表示：`Transform` 的世界位置改为 double，新增 double `WorldAABB`，DrawRegistry 和 CPU culling 使用高精度世界 AABB。局部几何和局部 AABB 继续使用 float。
* 变换分解：每个 Renderable 维护 `WorldBaseTransform`，包含 int32 世界 base 和 local-to-base 的 float 矩阵。base 取世界平移的整数部分，矩阵保留线性部分和小数平移。光栅与 PTLAS 通过整数 `base - render_base` 消除大坐标，再转换为 float；不能从 float 世界矩阵反推高精度 base。
* GigaVoxel：区块和 LOD 节点同样保存 `WorldBaseTransform`。持久 DrawItem 记录实例侧变换和实际 `chunk_header_index`，Renderer 以 `DrawItemId` 为行号维护普通 RDG current/previous buffer；光栅 binding 和 visibility payload 携带 DrawItemId，RT 编码保持不变。稳态只上传脏行，历史按行推进，re-snap 不产生变换上传，也不使用 bindless storage buffer。
* RenderSpace：默认 256 m snap，主视图、阴影和 PTLAS 共用当前 render base。新增 RenderToNDC 等矩阵，GI 原有的 WorldToNDC 入口暂时保留。当前和上一帧的 Renderable 变换都用当前 render base 求 motion vector，re-snap 不重置 TAA；需要跨 origin 保存的位置按 origin delta 重定位。
* PTLAS：re-snap 时全量重写 instance transform 和显式 AABB，使用既有 inplace update。集中更新需要单独记录 p99 和最慢帧，不能用平均帧时间掩盖。
* GI 延后（2026-12-06 更新：已完成，见下一节）：HashGrid、WorldRadianceCache 和屏幕 probe 已经迁到 RenderSpace，光栅 decode 保存的 `RenderPosition` 是 G-buffer 里唯一的位置通道。体积 probe 和其他留在世界空间的路径列在下一节。远场辐射缓存的重设计在路线图第 0 条。

### GI 与表面直接光迁到 RenderSpace（2026-12-06）

路线图 0a。GI 和表面漫反射直接光里保存、比较和寻址用的位置，现在都是当前帧 render space 里的位置。范围是漫反射 GI（屏幕 probe、世界缓存）、镜面间接光、世界缓存的键和调试视图、表面漫反射直接光。

约定：

* GI 和表面直接光读 `G_render_position`，相机用 `Camera.RenderPosition` 和 `Camera.RenderToNDC`，重投影用 `PrevC.RenderToNDC`。`PreviousCamera` 本来就表示在当前 render base 里，`Reprojection` 里没有大数，没有动。
* 光源和光网格是世界数据，继续用世界坐标访问，写成 `RenderPosition + View.SnapPosition`。GI 命中点采样光、更新光的可见性记录、表面直接光的 RIS 三处都是这样。
* 世界缓存的 tile 锚在世界坐标上。原点变化时缓存不重置，也不滚动。
* 跨帧保存位置的 GI 状态只有屏幕 probe 缓存（`ScreenProbeCacheData`，每项一个 uint4）。新增 `View.PreviousSnapOffset`，是上一帧的 render 原点在当前 render space 里的位置，等于上一帧的 `SnapPosition` 减去当前的。原点变化的帧，`ReprojectCachedProbes` 把每个活着的项移动这个量并写回，同一帧里后面的读取者不再移动它。第一帧和上一帧无效时它是 0。

键函数。`HashGrids_GetEntryKey` 接收 render 位置。设格边长是 `2^L` 米，L 可以为负：

* `OriginCells = (RenderBase >> max(L,0)) << max(-L,0)` 是原点所在的世界格坐标，只有整数运算。
* 原点在格内的余数是 `RenderBase & ((1 << max(L,0)) - 1)`，换算成格的分数后加到 `RenderPosition / CellSize` 上，再取整并加上 `OriginCells`。余数先加后取整，和留在相机附近，float 保得住格内的小数。

`RenderBase` 为 0 时，它和原来的式子逐位相同。`RenderBase` 是 int3，到 ±2^31 米都精确。

硬件光追的射线原点。`SetupRayDesc(RayIndex, OutRay, bOriginInRenderSpace)` 的默认行为不变：原点是世界坐标，减去 `SnapPosition`。GI 和表面直接光写出的原点已经在 render space 里，调用时传 true。`TraceVisibilityRays` 和 `TraceTransmittanceRays` 通过 UB 里的运行时标志带这个参数，预编译变体的数量没有变（viewer 188 个，macromc 189 个）。

随之改动：

* G-buffer 只保留一个位置通道 `G_render_position`，导出名是 `rdg:GBuffer RenderPosition`。`G_world_position`、导出 `rdg:GBuffer WorldPosition`，以及 `DrawStaticMeshes.hlsl` 和 `r_decode_visibility.cpp` 里对它的写入都删了。
* `r.direct_lighting.use_visibility_world_position` 改名为 `r.direct_lighting.use_visibility_position`，默认值不变（开）。仓库里的 cfg、md、json、py 没有引用旧名字。

仍在世界空间的路径：

* 体积图元的直接光（`DirectLighting.hlsl` 末尾的一段，目前没有编译）和体积网格的直接光（用到相机的世界位置和网格的边界）。
* `VolumeIndirectLighting.hlsl`：没有编译，C++ 里没有引用。
* 降噪器、AO 和云：从深度恢复世界位置，双边权重用世界坐标。
* `ReferencePathTracer`：用 `IntersectionMaterial.WorldPosition` 着色，snap 打开时跳过。
* `VisualizeTracedRays.hlsl` 的调试转储：生产者加回 `SnapPosition`，导出仍是世界坐标。
* `View.SnapPosition` 是 float。世界坐标超过 16,777 km 之后，光源和光网格的寻址精度开始下降。macromc 的世界规模碰不到这一条。

验证，都是单次运行：

* 键函数的 CPU 模拟，float32，每处 400,000 个命中点，随机点和整数平面两种分布，统计落进其他格或 tile 的比例：旧式子在 0 km 是 0.01%～0.07%，100 km 是 0.23%～1.15%，1,000 km 是 1.79%～8.76%，30,000 km 是 35%～48%；新式子在四处都不超过 0.002%。
* 3d_viewer 默认设置，新构建对旧键的抓取：entry 相同的命中占 91.8%～92.3%（静止、平移、跳转），任意两次运行之间的差也是这个水平。
* 3d_viewer 冻结种子，1 m 格子，原点 (0,0,0) 对 (0,3,3)：entry 相同的 tile 占 98.85% / 98.77%（3,486 / 3,489 个，全在第 0 档）。
* 3d_viewer，太阳场景放在 x≈z=6398，256 m 格子，相机每帧跨过格子的边界，原点每帧变 256 m。从第 10 对帧起，两帧都活着的缓存项里有 95.1% 恰好移动了原点的变化量（逐帧 94.1%～95.7%），4.9% 是这一帧重写的，没有不变的。格内做同样抖动的对照里，重写的占 5.7%，其余不变。GI 的帧间变化（均值 1.25）是 0.054，对照是 0.053。
* 表面直接光，3d_viewer 的光照房间，照明的种子全部冻结（同一设置启动两次，估计值纹理逐位相同），原点 (0,0,0) 对 (0,3,3)。用 G-buffer 的位置时，98.3% 的像素差在 0.1% 以内，1.45% 差过 20%，几乎都在发光板自己身上：着色点落在发光体上，位置的舍入决定结果。从深度恢复位置时是 99.93% 和 0.04%。
* macromc 出生点，约 6 km。同一构建两次运行，entry 相同的 tile 占 86%～88%，命中占 83%～84%（俯视）和 72%（远望）。旧键的抓取里有 92%～94% 的 tile 出现在新抓取里。每帧新 tile 25～36 个，没有 tile 的命中不超过 0.01%。
* macromc 在 2,000 km 处，山地，海拔 995 m。snap 开时 GI 的时间标准差除以均值是 5.7%，帧间变化 5.7%，缓存项位置的典型大小是 150 m（render space）。snap 关时是 5.9%、6.7%，位置是 2×10^6 m。GI 在这个距离上两个设置的全局统计量接近；这个场景是大面积的平坦沙地，对细档缓存的误差不敏感，键的精度看键函数的模拟和冻结种子那两项。最终颜色的帧间变化是 0.16 对 0.70（8 bit 单位），差在哪里没有查。
* 最终构建的七次 app 运行（viewer 三次，macromc 四次）和今天的 viewer 运行，日志里没有 `[Error]`。

未解释和没有做完的：

* macromc 出生点的命中和旧抓取的重合率是 55%～64%，低于同构建两次运行的 72%～84%；tile 的重合率没有这个问题。候选原因是旧抓取时 tile 的寿命是 30 帧，重要度采样的历史不同，加上种子没有冻结。没有验证。
* 2,000 km 那次运行在 `mc quit` 之后 60 s 内没有退出，被脚本结束了进程。同一天出生点的运行 3.1 s 退出。原因没有查。
* 原点附近的对照和 macromc 上 16 m 格子的原点变化检查还没有数据。前者在 (0, 0) 的那次运行赶上 GPU 被其他任务占满（`step_frames` 60 s 没有返回，随后一次 `Failed to wait for fence`）。后者的第一次运行没有把格子设成 16 m，原点其实没有变。原点变化本身已经在 viewer 上验过，见上面。

脚本在 `%TEMP%`：`mi_gi_rs_key_emul.py`（键的模拟）、`mi_gi_rs_final.py`（回归抓取的对比）、`mi_gi_rs_resnap_viewer.py`（原点变化）、`mi_gi_rs_di_ab.py`（表面直接光）、`mi_gi_rs_far.py`（远处的 snap 开关）、`mi_gi_rs_resnap.py`（macromc 上的原点变化）、`mi_gi_rs_exit.py`（退出时间）。上面没有数据的三项用 `mi_gi_rs_chain_c.py` 重跑，它等到 GPU 空闲后依次运行。数据在 `%TEMP%\zcode_scratch\hashgrid\gi_rs\final\`。

### GI 命中点的太阳改走阴影贴图（2026-12-06）

路线图 0c。GI 命中点（屏幕 probe 的更新射线和镜面反射的次级射线的落点）的光采样里不再有平行光。表面命中点的太阳单独算一项，过级联阴影贴图，加进命中点的辐射。其他光（环境光、网格灯）照旧走 RIS。开关是 `r.diffuse_indirect_lighting.sun_through_shadow_maps`（默认开），关掉后回到原来的做法。

生效条件与表面的阴影贴图通路相同（`IsSunThroughShadowMaps`）：`r.sun_shadow.enable` 开、`r.direct_lighting.enable_sun_sampling` 关、`r.draw_registry.enable` 开，级联贴图就绪，平行光启用。条件不成立时太阳仍是 RIS 的候选，行为与改动前相同。

计算：

* 每个表面命中点取太阳圆盘上的一个方向（`SunShadow_SampleDiskDirection`，表面通路和这里共用）。可见性用命中点专用的 light march（`SunShadow_LightMarchVisibility`，在 `SharedSunShadow.hlsl`）：沿这个方向取 8 个采样点，步长取「当前级的 8 个纹素」和「已走距离的 2 倍」里较大的一个，第一个采样点落在第一步之内随机抖动。每个采样点取包含它的最细一级就绪的贴图，做一次带偏置的深度比较，任一采样点被挡就判影并提前结束。采样点离开当前级时换到包含它的最细一级。结果是 0 或 1，由世界缓存的累积和降噪平均。太阳不再占光追射线。
* 这是蒙特卡洛近似。盖住命中点所在那一列的遮挡物在第一个采样点就判出来；落在两个采样点之间的遮挡物，按采样点落进它后面的概率被判出来，这是偏差的来源。
* 主视角表面的阴影计算没有改，仍是 `SunShadow_MarchVisibility`（逐纹素，单级最多 48 步）。
* 太阳辐射 = `Irradiance × NoL × 可见性 × BRDF`，BRDF 与光采样的样本用同一个 `EvaluateCachedMaterialBRDF_ColorOnly`。逐着色点存 FP16x4（`RWShadePointSunRadianceBuffer`），在 `ResolveUpdateRayHitsDirectLightingFromTraceResult` 里与光线贡献相加，再写进世界缓存的格子和旁路射线的辐射。
* 体积命中点不变。
* 表面通路只对离相机 128 m 以外的接收点用阴影贴图（`CameraNearDistance` 以内用光追）。命中点没有这个区分，所有距离都走贴图。

随之改动：

* `r_sun_shadow_lighting.h/.cpp`：`IsSunThroughShadowMaps`、`FillSunShadowQueryUniformBuffer`。`Render_SunShadowLighting` 开头的几个提前返回合并成一个判断，条件没有变。
* `DiffuseIndirectLightingParams` 多了 `SunShadow_UB`、`SunShadowDepthArray`、`SunShadowLevels`、`RWSunShadowStats`、`RWShadePointSunRadianceBuffer`。`DiffuseIndirectLightingUB` 多了 `SunThroughShadowMaps`、`SunMarchSteps`、`SunMarchStepTexels`、`SunMarchStepGrowth`，后三个对应 `r.diffuse_indirect_lighting.sun_march_steps`（8）、`.sun_march_step_texels`（8）、`.sun_march_step_growth`（2）。两个调用点（屏幕 probe 的更新射线、镜面的次级命中）各有一份每帧清零的计数器，名字是 `DiffuseIndirectSunShadowStats` 和 `SecondaryHitSunShadowStats`，布局同表面通路的 `SunShadowStats`，可以按名字导出。其中 `TOTAL_STEPS` 是全部 march 的采样点数，`MAP_HIT` 是判影的 march 数。
* 世界缓存的调试视图（`VisualizeWorldCache.hlsl`）里，命中点的样本也加上这一项。

验证。下面的数字每个都来自一次运行，机器上有别的负载。3d_viewer 的场景都建在阴影脚本的「地面」上。这个资产是一个没顶的方槽：box 资源是厚壁盒，顶面只有一圈边框，相机看到的地面在 y = −0.94，GI 射线会打到内壁。

* 表面回归：种子全部冻结，`sun_direct`、`sun_shadow_visibility`、`diffuse_direct` 与改动前的构建逐位相同（只有方槽、太阳、太阳加小灯三个场景）。
* 表面的贴图对光追（`r.sun_shadow.debug_map_near` 加 `debug_dual_rt`，同一帧）：178 万个表面像素里贴图判影 138,221 个，光追判影 137,933 个，两者不一致 747 + 459 个（0.07%）。贴图查询本身在方槽场景里与光追一致。
* GI 能量：32 帧自由运行的亮像素平均亮度，旧通路是同一构建把开关关掉。分段比值是上中下三段和左中右三段的 GI 均值之比。

  | 场景 | 旧通路 | light march | 分段比值 | 时间噪声（旧 / 新） |
  | --- | --- | --- | --- | --- |
  | 只有方槽 | 1.17505 | 1.17534 | 0.9997～1.0007 | 2.24% / 2.24% |
  | 太阳 | 1.24396 | 1.24481 | 0.9991～1.0028 | 2.39% / 2.37% |
  | 太阳 + 小灯 | 1.38568 | 1.38616 | 0.9988～1.0008 | 3.07% / 3.07% |
  | 小灯放大 4 倍 | 1.41831 | 1.41875 | 0.9994～1.0013 | 3.25% / 3.23% |
  | 方块阴影里放灯 | 1.41586 | 1.41571 | 0.9994～1.0003 | 3.15% / 3.14% |

* 小灯：灯贡献最大的 1% 像素（按 GI 的增量选）上，太阳加小灯的场景 GI 旧 5.104、新 5.098，时间噪声 2.29% 对 2.28%；灯放大 4 倍时是 5.107 对 5.104、2.26% 对 2.31%。两条通路在灯旁没有量得出差别。
* 计数器：太阳场景的一帧里有 88.7 万条射线、3.46 万个命中，light march 共 161,535 步，判影 1,848 次，169 次没有落在任何一级里（判受光）。
* 冻结种子的单帧：太阳场景 GI 均值 1.18673 对 1.18676，逐像素比值的 1% 和 99% 分位是 0.982 和 1.015。冻结种子下每个命中点每帧抽到同一组随机数，单个表面会偏离均值，能量对比以自由运行为准。
* 验证层在太阳场景上启动两次，日志没有 `[Error]`，验证消息只有原有的三类（`VUID-VkRayTracingPipelineCreateInfoKHR-layout-07990`、`VkDescriptorSetAllocateInfo-descriptorCount`、天空 LUT 的 `Undefined-Value-StorageImage-FormatMismatch-ImageView`）。ctest 27/27。

macromc，一次性世界：

* 出生点（平原）：32 帧均值 0.44898 对 0.44765（高 0.3%，在单次运行的精度边缘），时间噪声都是 4.39%，日志没有 `[Error]`。每帧 light march 968,668 步、判影 24,448 次，没有用满步数的。改之前命中点走 48 步的 `SunShadow_MarchVisibility`，每帧 569 万步、判影 24,359 次，步数降到 17%。这一组录制时只等了 chunk 的四个队列为空，LFC 细化队列的状态没有记录。之后在出生点上另看了一次：`wait_settled` 报完成时 LFC 队列在 3,000～4,000，4 秒内还有 2.7% 的像素位置在变，所以这一组也是在细化没完成时录的。
* 山地机位：站在 (−9 km, 220.2 km) 的山体上，yaw 200、pitch 8，画面是一排雪峰加近处的岩坡，太阳高度 20.5°。等 chunk 侧的待办清零、raster 和光追要的 LFC 节点全部解析、LFC 的生成任务数归零、raster 节点数不再变之后录（这时 G-buffer 的位置在 2 m 阈值下只有 0.15% 的像素随 TAA 抖动变化，LFC 的细化队列仍停在 4,096）。两种设置交替录了 6 轮，各 192 帧。
  * GI 亮像素均值：光追 0.28335，贴图 0.28671，比值 1.0119。各轮的整幅均值贴图 0.2062～0.2065，光追 0.2038～0.2040。时间噪声光追 7.91%，贴图 7.63%。
  * 按行：画面上部（0～540 行，远山和天空）比值 1.015～1.032，下部近处地面（630 行以下）0.993～1.008。贴图比光追亮超过 3σ 的像素占 31.9%，暗的占 1.4%。
  * 每帧 light march 59 万～63 万步，判影 11.4 万～12.2 万次。
  * 对照，各自和同一次运行里的光追比：

    | 设置 | 贴图 / 光追 | 轮数 |
    | --- | --- | --- |
    | 默认（深度偏置 2.0，8 步） | 1.0119 | 6 |
    | march 加密到 32 步、增长系数 1.25 | 1.0110 | 2 |
    | `r.sun_shadow.depth_bias_scale` 1.0 | 1.0084 | 2 |
    | `r.sun_shadow.depth_bias_scale` 0.5 | 约 1.0067 | 1 |

    光追那一边在四组里是 0.2832～0.2837，不随偏置变。

解释（推断）：命中点离相机几公里时落在粗的级里，纹素是米级的。深度偏置按纹素缩放，山脊背后偏置深度以内的一段会漏光；纹素尺度以下的细阴影同样丢掉。对照的结果和这个解释相符：加密 march 没有改变比值，偏置缩小到一半和四分之一时，多出来的部分从 1.2% 降到 0.8% 和 0.7%。

未解决：

* 山地里贴图通路的 GI 比光追高约 1.2%，画面上有远山的部分高 2%～3%。一半左右可以用更小的深度偏置收回：命中点的查询现在和表面通路共用 `r.sun_shadow.depth_bias_scale`（2.0），可以给它单独一个系数。偏置 1.0 时暗于光追的像素没有增加（1.4% 对 1.4%），但只在这一个机位量过，其他地形上会不会出阴影痤疮没有查。剩下的一半要靠更细的远处级。需要你定。
* 长距离传送之后，LFC 的细化队列长时间停在 4,000 个单元上下（接近上限），`mi_fence_visual.py` 的 `wait_settled` 不看这个队列。这次用的等待办法见下面的脚本。传送之后主线程会忙几秒到几分钟，这期间 RPC 不应答。
* 之前记在这里的「2,000 km 的山地」数据已经删掉。那个位置在宏观地形的域（以原点为中心的 500 km 见方）之外，是平地，传送后也没有等流送。
* 帧时间没有量，机器上有别的 GPU 负载。
* 只开灯、关掉平行光的时候 GI 和直接光都是 0（`light`、`light4`、`shadow_light_only` 三个场景）。`r_sky.cpp` 按平行光的开关决定是否渲染，没有再往下查。按分量相加核对 GI 的办法没有做成。

脚本在 `%TEMP%`：`mi_0c_capture.py`（viewer 抓取，场景定义在里面）、`mi_0c_mc8_surface.py`（表面回归）、`mi_0c_mc8_free.py`（自由运行的对比）、`mi_0c_mc8_light.py`（小灯旁）、`mi_0c_compare.py`（冻结帧和自由运行的对比）、`mi_0c_mapnear.py` 和 `mi_0c_mapnear_analyze.py`（表面的贴图对光追）、`mi_0c_val_scene.py`（验证层）、`mi_0c_mc.py`（macromc 出生点）、`mi_mc_hold.py`（常驻的 macromc 实例，不用的时候要挂起，否则占 GPU）、`mi_mc_iv.py`（传送、转向、拍图、判断流送是否停稳）、`mi_mc_settle.py`（流送状态的读法）、`mi_mc_ab_live.py`（两种设置交替录制并比较）。`mi_0c_mc_far.py` 的数据已作废；`mi_0c_mc_levels.py` 和 `mi_0c_mc_march.py` 是级参数和表面通路 march 的 CPU 模拟，仍然适用。数据在 `%TEMP%\zcode_scratch\hashgrid\sun0c\`。

### GI 命中点着色迁到共享入口（2026-12-06）

`DiffuseIndirectLighting.hlsl` 里命中点的着色分四层。第一层由各批射线自己做（屏幕历史重投影）。后三层是三个共享核：`SampleLightRaysForUpdateRayHits`（光采样、命中点的太阳、分配世界缓存的格子），`ResolveUpdateRayHitsDirectLightingFromTraceResult`（可见性的结果写进世界缓存和旁路射线），`ResolveProbeUpdateRayRadianceFromCells`（从世界缓存取辐射）。迁移前只有镜面走 `Render_ShadeSecondaryHitsWithDirectLighting` 和 `Render_ResolveSecondaryHitsFromWorldCache`，屏幕 probe 的更新射线在 `Render_UpdateDiffuseIndirectLighting` 里内联派发同样三个核。现在两批射线都走这两个函数。

迁移时查出两处缺陷：

* `Render_ShadeSecondaryHitsWithDirectLighting` 在派发前清空 `hit_shading_point_allocator`（eab6f01 起）。镜面第一层排进列表的命中点全被作废，后三层没有处理过一个镜面命中（`SecondaryHitSunShadowStats` 全零），屏幕历史解决不了的反射落点一直是黑的。镜面的第一层还在一个从没清过的缓冲区上做 `InterlockedAdd`（`RDGBuffer::Create` 不清零内存）。
* `FillSecondaryHitResolveParameters` 没有绑 `EnvironmentMap`。把三个核编译成 SPIR-V、列出它们引用的资源之后，两个参数结构的差异里只有这一项被读到。光采样把环境光当作候选之一（`LightGridSampling.hlsl` 的 `EvaluateEnvironmentMap`），贴图为空时读到 0，三个场景的 GI 因此低 0.7%～1.1%。验证层不报，未绑定的资源是空描述符。

改动：

* `SecondaryHitRayBatch` 多了 `sample_seed`（命中点光采样的种子，拥有者决定冻结还是跟帧）和 `sun_shadow_stats_name`。
* `SecondaryHitResolveScratch::Allocate` 在分配时清两个分配器。共享函数不清着色点列表，只清光线分配器。
* 主通路填完整的 batch；它的参数结构里命中点专用的十个资源置空，只留着色点列表和两个分配器；太阳阴影的槽只设 uniform buffer 和标志。然后调两个共享函数，`Render_FinishDiffuseIndirectLighting` 开头调世界缓存那一个。`shading_point_command` 删掉，三个核都按着色点数派发。
* 共享绑定函数绑上环境贴图，种子和统计名取自 batch。
* 镜面给 batch 设种子（跟帧）。
* `VolumeIndirectLighting.hlsl` 里三个核的旧拷贝没有动，这个分支以后可能移除。

验证。每个数字来自一次运行，机器上有别的负载。3d_viewer 的三个场景同上一节。

* 主通路单独看（镜面的两个调用静音时）：
  * `sun`、`sun_light` 冻结种子的 GI 与迁移前逐位相同。
  * 自由运行 32 帧的亮像素均值比（迁移后 / 迁移前）：只有方槽 0.9996，太阳 1.0001，太阳加小灯 1.0007。缺环境贴图时是 0.9926 / 0.9890 / 0.9911。
  * 只有方槽的冻结帧不作为判据。这一帧在同一个二进制的两次启动之间就有 84% 的像素不同。远处沿口的 25 行，均值在同一个二进制的两次启动间稳定（2.034 和 2.042），迁移前后不同（3.05 对 2.04），只在种子冻结时出现；自由运行下这几行是 0.9988。自由运行重复录制同一个二进制：两次之间超过 3σ 的像素 22 个，第三次 75,804 个，均值比 0.9999～1.0001。迁移前后是 46,160～81,907 个，均值比 0.9995～0.9997。原因没有查，按「正常运行里没有偏差」停下。
* 镜面恢复后：
  * `SecondaryHitSunShadowStats` 不再是零。太阳场景的一帧里 142,294 步、判影 941 次，太阳加小灯 125,814 步、248 次；主通路同帧是 159,839 和 93,125 步。
  * 镜面辐射的均值 0.00864 → 0.00903、0.00797 → 0.00831（各约 +4.5%，单帧）。屏幕历史解决不了的落点从黑变成单样本的直接光照加世界缓存，方块右侧在原始的镜面辐射纹理里有看得出的噪点。最终颜色的亮度比是 1.00005 和 1.00002。
  * 验证层在太阳场景启动两次，消息只有原有的三类，日志没有 `[Error]`。
* ctest 26/27，失败的是 `core_task` 的 `TaskExceptionHandling`（见「其他」里记录的竞态）。`renderer_giga_voxel_partition`、`_coverage`、`_bounds_tree` 通过。
* macromc 出生点，一次性世界：贴图通路的 GI 均值 0.44930，光追通路 0.44720，时间噪声 3.87% 对 3.84%。录的最后一帧里 light march 主通路 973,421 步、镜面 0 步（判影 0 次）。日志的 `[Error]` 和 `[Fatal]` 共 0 条。这一组同样录在 LFC 细化完成之前，帧时间没有量。镜面那一批的计数在 macromc 里是零：出生点的画面里镜面辐射纹理的 alpha（追迹部分的权重）逐像素为 0，没有可追的反射（推断：这些材质的粗糙度不低于 `probe_min_roughness`，没有去读材质确认）。

未解决：

* 镜面命中点的着色是第一次真正执行。它的噪点水平和对帧时间的影响没有量；原始镜面辐射纹理里方块旁的噪点经时间累积后是什么样，只看了缩小的整帧图。
* `lfc_payload_bounds_dirty_` 是资产上的一个标志，`RebuildVisibleAABB` 里第一个更新的实例把它清掉。一个资产挂多个实例时（头文件写明支持 1:N），其余实例的 `world_aabb_` 会停在旧值，直到自己的变换变脏。仓库里现在每个实例各有一个资产（macromc 的每个 shell 一个，3d_viewer 的两处各一个），所以没有触发。

### 其他

* 待讨论：VC/TFC 共存、LOD 选择、renderer streaming 和 MacroMC 命令契约。
* 待做：方块编辑的后续（子块级渲染更新、被编辑区块的 LOD 重新归并，见上面的「方块放置和破坏」）；VC 区块光栅迁移到 mesh shader（大规模 GPU-driven culling 的前置）；动态天空盒渲染。
* 未解决（2026-12-04 发现，没有改）：`core_task` 测试有竞态。`mi/core/task.cpp` 的 `Task::Execute` 先 `promise_.set_value()` 再写 `state_ = kFinished`，测试在 `WaitForTask` 之后读状态会读到 `kRunning`。`TaskExceptionHandling`、`CancellationTokenCooperative`、`TaskPriority` 都出现过；一次会话末尾统计的 33 次运行里失败 3 次，成簇出现。把状态写入挪到 `set_value()` 之前可以消除这个窗口。
* 未解决（2026-12-05 在 macromc 上开着验证层看到的，没有改）：启动建立光追管线时报 10 次 `VUID-VkRayTracingPipelineCreateInfoKHR-layout-07990`。着色器（例如 `VisualizeRayTracingSceneRaygen`）把 `PTLAS` 声明成普通加速结构，管线布局里绑的是 `VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV`。发生在任何区块几何上传之前，放置带模型的方块之后没有新的验证错误。同一轮还有 20 条警告（`VkDescriptorSetAllocateInfo-descriptorCount`、`Undefined-Value-StorageImage-FormatMismatch-ImageView`），没有逐条看。
* 阴影改造配套：主光栅和阴影共用持久 draw slot。subchunk 删除先写 0 index/0 instance 的 tombstone，采用稳定 slot allocator 和延迟回收，空项积累后集中压缩并原子交换；不为每次删除即时压缩。通用 culling 之后单独讨论。
* 通用 culling 前置计划已写在 [GENERAL_CULLING_PLAN.md](../planning/gigavoxel/GENERAL_CULLING_PLAN.md)：renderer 级 DrawRegistry，DrawItem 可表示 GigaVoxel LOD Node，DrawRange 表示 subchunk/geometry，CullView 跨帧保存 History HiZ 和视图状态。先固定容量稀疏输出，暂不做历史可见列表和 GPU count。
* `mi/renderer/shaders/Sky.hlsl` 的 aerial perspective 透射率修复（c65b854）只在 StaticMesh light room 的 legacy 和 registry CPU 两条路径上验证过。ReferencePathTracer 与 MacroMC 没有针对这项共享 shader 修改重跑。

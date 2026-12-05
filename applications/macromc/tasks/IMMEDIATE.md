# 最近排期工作

只记当前状态、未解决问题和下一步。已完成的实验与调试记录见 git 历史和 HISTORICAL_LESSONS.md。

### 路线图

按下面的顺序推进。

1. macromc 侧接入物理引擎 Jolt。模拟范围只覆盖 VC 区块，和游戏内的模拟区域一致；暂不增加任何物理特性，要用的只有 Jolt 的 CPU 端射线追踪。现在只有一个 WorldShell（世界 Shell，纯静态），所以可以直接把 Meshing 好的非凸几何交给 Jolt。2026-12-04 已实现，状态见下面的「Jolt 接入」。
2. macromc 内增加简单的第一人称方块放置和破坏，用来驱动开发下面这些需要支撑的新机制：
   * a. macromc 端区块的主动更新，和 LOD 的异步更新节拍。
   * b. macromc 端向渲染器增加自定义 forward pass，或者加 forward geometry，用来渲染当前鼠标选中的方块或物体的高亮框。
   * c. 用 Jolt 的 CPU 端射线追踪确定鼠标选中的方块。只依赖物理 shape 选取，不考虑半透明等情况。
   2026-12-04 实现了最小版本：只放草方块，没有 UI，状态见下面的「方块放置和破坏」。c 已随 Jolt 接入完成；a 的近处更新走整块重新网格化，LOD 的异步更新没有做；b 是选中框，2026-12-05 完成，见下面的「选中框」。
3. 加入栅栏。它依赖「非 1m×1m×1m 方块」和「复杂变体方块」两项支持。需要增加 BlockState 来标记一个方块的不同状态；Meshing 时对这类方块做特殊处理，LOD 里也要特别处理。2026-12-05 实现第一步：橡木栅栏和它背后的通用方块模型机制。连接关系没有存进 `BlockData.state`，meshing 时从邻居派生；state 留给以后推不出来的属性（栅栏门的开关和朝向）。见下面的「方块模型与栅栏」。
4. 改进 GI：
   * a. 无限平行光的阴影仍然走通用的直接光照降噪通路，这条通路会产生较严重的拖影，需要拆分出去。2026-12-05 完成，只针对 shadow map 通路，见下面的「太阳阴影降噪通道」。
   * a1. 近距离 RT 的无限平行光没有考虑太阳的角大小，需要按太阳角大小采样方向，并走独立的降噪通道。按太阳角大小采样已在 shadow map 通路里实现（`r.sun_shadow.angular_radius`）；独立降噪通道 2026-12-05 完成，见「太阳阴影降噪通道」。
   * b. GI 的实现没有考虑大坐标下的精度问题，远距离的 GI 质量很差。
   * c. GI 的直接光照部分还是老版本的统一逻辑，没有接入「无限平行光与其他直接光分离」，需要接入。
   * d. GI 没有单独的远场辐射缓存结构，需要重新设计。

Jolt 接入（路线图第 1 条，2026-12-04 实现。新增目录 `applications/macromc/physics/` 和 `cmake/vcpkg-overlay/`，新文件 `tests/macromc/voxel_physics_test.cpp`）：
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

方块放置和破坏（路线图第 2 条，2026-12-04 实现最小版本；2026-12-05 加了滚轮切换的手持方块列表）：
* 写入模型：gameplay 线程对驻留区块有读写权，`EditBlock` 原地 `SetBlock`，区块对象在驻留期间身份不变。离开 gameplay 线程的读者读副本，副本由 tick 里的区块读阶段统一产出。
  * 内容版本：`ChunkData::GetContentVersion()`，`SetBlock` 和 `Fill` 每次加一，`Clone()` 带上。副本按「来源对象加内容版本」判断是否仍然有效。
  * `ChunkReadStage`（`world/chunk_read_stage.h`，gameplay 线程专用）：`Request` 登记，下一次 `Publish` 服务；`Acquire` 返回当前副本，没有就登记并返回空；`Refresh` 丢掉副本并重新登记，副本不齐的读者用它把整套再要一遍；`Publish(budget)` 按登记顺序复制，每 tick 最多 budget 个区块，同 tick 的所有派发共用一份；卸载时 `Forget`。区块不驻留或超出预算的请求直接丢掉，读者下次再要。表里最多留 4 倍预算的副本（至少 64 个），超出时丢最早发布的。副本持有来源的 `TRef`，来源的地址不会被别的区块占用。
  * tick 编排：S0（streamer 装卸、`Forget`、LFC tick）→ S1（编辑）→ S1b `StageS1b_ChunkReads`（`QueueMeshRequests` 把脏集变成网格请求，`PlanMeshReads` 登记可派发的网格要读的区块，`Publish`）→ S2（收割网格结果、派发。派发循环由近到远：副本不齐的网格把七个区块整套重新登记，待发布的请求数到网格份额就停止这一轮，后面的条目下一个 tick 再到）。cvar `r.stream.chunk_read_budget` 默认 128，S2 最多登记到其中的四分之三，其余留给下一个 S0 登记的 LFC 单位；S0 没用完的部分由 `PlanMeshReads` 用整个预算补上。`get_streaming_stats` 的 gameplay 段多了 `chunk_snapshots_published`（上一个 S1b 复制的个数）、`chunk_snapshots_pending`、`chunk_snapshots_total`；profiler 里有 `stage.S1b_chunk_reads`。
  * 网格派发停滞（2026-12-05 修正）：写入模型改造之后，出生点的网格派发在进入世界约 2 秒后停住。一次运行里 `mesh_requests` 停在 7,249，在飞的网格是 0，每 tick 照常发布 128 份副本。原因有三个，逐个修掉之后才恢复。
    * 按单个区块到相机的距离由近到远复制。离开相机约 25 个区块以内的一圈只有一百来个区块，能凑齐；以外的 4,770 个网格一直等着。远处一圈有一百五十多个区块，一个网格要的三圈要 6 个 tick 才发得完，而副本表只留 4 个 tick 的量，最早的 inside 邻居先被逐出。现在按登记顺序发布：S2 沿网格队列由近到远，一个网格的七个区块连着登记。
    * S2 登记到份额就停之后，等更远邻居的网格把份额占满。一个区块在遍历到它时才登记进 `ChunkMeshingContext`，排在后面的邻居要到下一轮才轮到。`RequestMesh` 原先边检查边取副本，走到没登记的邻居才返回，前面几个缺的副本已经登记了出去。一次跟踪里是一排 z=176 的网格在等 z=175 的邻居，十几个这样的网格就用完了 96 的份额，遍历每 tick 都停在它们身上，那些邻居永远轮不到。现在邻域没登记齐的网格什么都不登记，这一轮能走到它们等的邻居。
    * 副本年龄错开的网格凑不齐。一个网格的副本跟着别的网格的集合发布，彼此差一个 Publish；表满以后每 tick 逐出最旧的一批，补上缺的那一个时，下一个最旧的又被逐出。现在 `RequestMesh` 发现副本不齐就把七个区块整套重新登记（`ChunkReadStage::Refresh`），下一次 `Publish` 一起复制；`PlanMeshReads` 也只登记邻域登记齐的网格。
    * 回归用例：`world_test` 的 `MeshesOnAWideRingAllGetTheirChunks`、`RefreshAsksForTheChunkAgain`；`greedy_meshing_test` 的 `AMeshWhoseCopiesCameOnePerPublishIsAskedForAsAWhole`、`MeshesWaitingForAFartherNeighborLeaveTheRequestsToOthers`。后两个去掉对应的修正会失败：分别是 8 个 tick 和 80 个 tick 内一个网格也没有派发。
    * 修正后的测量（`%TEMP%\mi_stream_settle.py`，两次启动，数字来自第二次，机器共享）：从连上 app 算起，出生点的网格请求第 1 秒是 4,934，约 5.6 秒归零，第 7.7 秒判定排空（要求队列空 2 秒），物理区块 1,089 个；传送约 8 km 到陆地后 6.8 秒排空，物理区块 1,164 个。帧时间：出生点流送期间 574 帧 p50 3.05 / p99 109.0 / max 148.6 ms，1% low 7.5 fps；传送后的流送期间 325 帧 p50 9.97 / p99 126.6 / max 152.3 ms，1% low 6.9 fps；排空后各取 8 秒，出生点 p50 10.82 / p99 35.88 / max 61.71 ms，1% low 24.1 fps，传送后 p50 9.72 / p99 30.07 / max 42.0 ms，1% low 29.3 fps。流送期间的长帧没有归因。改造前只有物理队列的读数（出生点 1.7 秒、传送后 3.8 秒排空），口径不同，不能直接比较。
* 异步读者：
  * VC/TFC 网格：`ChunkMeshingContext` 不再持有区块的 `TRef`。`RequestMesh` 从阶段取中心和六个面邻区块的副本，缺任何一个就不派发：邻域没登记齐时不登记请求，副本不齐时整套重新登记，见上面的「网格派发停滞」。worker 的快照里缺区块时任务显式失败（`ChunkMeshingContext::Failed`），S2 重新请求这个网格。
  * LFC：Chunk 单位对驻留区块 `Acquire` 一个副本，拿不到就留到下一个 tick，所以 LFC 第一次读一个区块晚一个 tick。`HarvestWork` 和 `RequestExactLoad` 交给注册表的是 `Clone()`，节点数据和注册表的区块不再互为别名。接触面的掩码由 gameplay 线程在发射前算好放进 `ExactFaceCache`（`EnsureExactFaceMasks`，每 tick 最多 256 个面，超出的单位推迟一个 tick）；面上有区块不驻留时单位不发射。worker 只读缓存，读不到掩码时这个单位作废（`WorkResult::retry`）并重新规划。编辑时 `RefreshExactChunkMasks` 当场用新内容重算该区块的六个面。缺邻区块或缺掩码时都不按空气算：多出来的面既要 mesh 也要光栅化。
* 一个 tick 内的合并：`tick_edited_chunks_` 是坐标集合，S1 末尾 `CommitBlockEdits()` 对每个编辑过的区块通知 LFC 和存档各一次。脏标记在编辑时插进 `dirty_set_`，重复插入不累计。控制台指令在 gameplay 线程上直接调用 `EditBlock`，和左右键走同一条路径。
* 重新网格化：整块。`ChunkStreamer::MarkBlockEdited` 把方块所在区块插进 `dirty_set_`；方块落在区块面上时，再插那个方向上已就绪的面邻区块。之后是现有的 S2 请求、网格、上传、渲染器同 id 整块替换、S4 重建碰撞。
* 存档：`LFCGenerationService::SaveExactEdit` 用比已有版本高的版本号保存（`content_revision`、从存档装入的版本、本会话上次编辑保存的版本三者取最大再加一），并从 `archive_exact_installs_` 去掉该坐标，绕过「本版本从存档装入，不用再存」的跳过分支。
* 操作：右键在准星方块的前面放手持方块，目标必须是空气；左键把准星方块设成空气。准星取上一个 tick S4 的拾取结果。手持方块是一个固定列表里的一项（`macromc_app.cpp` 的 `kHandBlockNames`，现在是 `grass`、`oak_fence`），滚轮每滚一格走一步，循环，状态栏有 `hand` 一项。指令 `mc world place [x y z] [block]`、`mc world break [x y z]` 在 gameplay 线程执行，不带坐标时用准星，不带方块名时放手持方块。`mc player hand [next|prev|block]` 也在 gameplay 线程执行，不带参数时打印手持方块，和滚轮走同一个 `HandSelector`。ZMQ 上的回复只有 queued，结果读 `get_streaming_stats` 的 gameplay 段：`block_edits_applied`、`block_edits_rejected`、`block_edit_commits`、`last_block_edit`、`last_block_edit_tick`、`last_block_edit_reject`、`held_block`。拒绝的理由有四种：超出世界高度、区块没有加载、目标不是空气、方块已经是目标方块。
* 脚本要注意的三件事：app 启动时菜单是打开的，gameplay 输入关闭，用鼠标之前先 `mc menu off`；`mc player face` 要下一个 tick 才作用到拾取结果，紧跟着读的 `mc player pick` 是旧视角的；gameplay 线程指令的结果只在日志里。
* 测试：`world_test` 的 `ChunkDataContentVersionAdvancesWithWrites` 和 `ChunkReadStageTest` 的 10 个用例；`streaming_test` 的 `BlockEditMarksTheChunkAndTheTouchedFaceNeighbourDirty`、`EditedChunkRemeshesFromTheEditedChunk`（原地编辑：注册表指针不变、新网格含新方块、编辑前取的副本内容不变）；`greedy_meshing_test` 的夹具带阶段，另有两条派发停滞的回归用例（见上）。`macromc_lfc_headless` 多一个可选参数 `[exact_radius_chunks]`：给出时在开跑 10 拍后通过注册表一次性加载相机周围的精确区块，走到采纳驻留区块、把叶子交给注册表、gameplay 线程填掩码这三条路径；不给时和以前的运行可比。这些路径在 profiler 里有计数器：`lfc.chunk.adopted`、`lfc.chunk.handed_over`、`lfc.exact_masks.computed`、作废重试 `lfc.unit.retried`，计时器 `lfc.exact_masks`。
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

选中框（路线图第 2 条 b，2026-12-05 实现）：
* 渲染器的接口是 `RendererView::AddForwardPass`。应用在 view 上登记 `RendererViewForwardPass`（参数是 view、builder 和 `RendererViewForwardStage` 的 `std::function`），`Renderer::Render` 在 forward 静态网格之后、overlay 合成之前按登记顺序调用，交出 overlay 的颜色（线性 `kR8G8B8A8_UNORM`，已清空，用 `kLoad` 接着画）和 `G_depth_`（reversed-Z，只测试不写）。这一段在 TAA 和 tonemap 之后，画的内容不进时间累积，尺寸是 film 尺寸。应用着色器用 `SHADER_UNIFORM_BUFFER(ViewCommonShaderParameters, View)` 绑定 view，结构体来自 `shaders/shared/SharedView.hlsl`。游戏自己的效果写在应用里，渲染器只提供这个阶段和这两张图。
* macromc 的实现：`applications/macromc/shaders/SelectionBox.hlsl`、`src/selection_box.h/.cpp`。一次 draw 72 个顶点（12 条边各 6 个），没有顶点缓冲。每条边在屏幕空间挤成固定像素宽的带，clip 空间的偏移乘 `w`；一端在相机后方时，沿这条边的齐次直线把它挪到 `w = 1e-4`，带朝消失点的方向延伸；两端都在后方或者边正对相机时不画。片元按到带中心的距离做解析抗锯齿。深度作为附件做 `kGreater` 测试，不写；alpha 混合进 stage 的颜色。
* 接入：`InitRenderer` 里登记一个 pass，`r.selection.outline`（默认开）打开且拾取有命中才画。盒子是 `hit.block` 到 `hit.block + 1`，每侧外扩 0.002 m；黑色，alpha 0.4；宽 `max(1, round(2 × 短边 / 1080))` 像素，1080p 下是 2。
* 导出图（`%TEMP%\mi_selection_smoke.py`、`mi_selection_turn.py`，只传送和转视角，每个姿态开关 cvar 各导出一帧）：框套在 `mc player pick` 报告的方块上，地形挡住的边不显示；转 10°、30°、−30°、60° 后框跟到新的方块；朝天空和关闭 cvar 时没有框。`color`、`backbuffer` 和 `overlay` 三个通道里都有框，`overlay` 里只有 alpha 变化。贴近地面 0.15 m 向下 45° 看时，顶面的两条近边在画面顶部呈「Λ」，位置和按相机位姿算的投影一致。
* 没有做：拾取在 gameplay tick 的 S4 里算，框落后相机最多一个 tick，快速转视角时晚一拍换格；没有准星；只有盒子，没有通用的线段或调试绘制列表。

方块模型与栅栏（路线图第 3 条第一步，2026-12-05 实现。新文件 `registry/include/registry/block_model.h`、`registry/src/block_model.cpp`、`gameplay/include/gameplay/hand_selector.h`）：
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
* GI 的直接光照和远场缓存还没有按这条路线改，见路线图第 4 条。表面直接光里太阳的降噪通道已经拆出，见下一节。

### 太阳阴影降噪通道（路线图第 4 条的 a 和 a1，2026-12-05 实现。只针对 shadow map 通路，RIS 通路没有改）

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
  * GI 命中点的直接光（路线图 4c）和太阳的镜面直接光没有做。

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
* GI 延后：HashGrid、WorldRadianceCache、屏幕/体积 probe 和其他持久 GI 世界坐标索引的迁移、重定位与精度增强不在这一轮。GI 暂时保留绝对 WorldPosition 和原 WorldToNDC 路径；光栅 decode 额外保存精确 RenderPosition 供 RenderSpace 路径使用。后续需要单独审计跨 re-snap 的缓存身份和混合版本行为。大坐标精度和远场辐射缓存的重设计在路线图第 4 条。

### 其他
* 待讨论：VC/TFC 共存、LOD 选择、renderer streaming 和 MacroMC 命令契约。
* 待做：方块编辑的后续（子块级渲染更新、被编辑区块的 LOD 重新归并，见上面的「方块放置和破坏」）；VC 区块光栅迁移到 mesh shader（大规模 GPU-driven culling 的前置）；动态天空盒渲染。
* 未解决（2026-12-04 发现，没有改）：`core_task` 测试有竞态。`mi/core/task.cpp` 的 `Task::Execute` 先 `promise_.set_value()` 再写 `state_ = kFinished`，测试在 `WaitForTask` 之后读状态会读到 `kRunning`。`TaskExceptionHandling`、`CancellationTokenCooperative`、`TaskPriority` 都出现过；一次会话末尾统计的 33 次运行里失败 3 次，成簇出现。把状态写入挪到 `set_value()` 之前可以消除这个窗口。
* 未解决（2026-12-05 在 macromc 上开着验证层看到的，没有改）：启动建立光追管线时报 10 次 `VUID-VkRayTracingPipelineCreateInfoKHR-layout-07990`。着色器（例如 `VisualizeRayTracingSceneRaygen`）把 `PTLAS` 声明成普通加速结构，管线布局里绑的是 `VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV`。发生在任何区块几何上传之前，放置带模型的方块之后没有新的验证错误。同一轮还有 20 条警告（`VkDescriptorSetAllocateInfo-descriptorCount`、`Undefined-Value-StorageImage-FormatMismatch-ImageView`），没有逐条看。
* 阴影改造配套：主光栅和阴影共用持久 draw slot。subchunk 删除先写 0 index/0 instance 的 tombstone，采用稳定 slot allocator 和延迟回收，空项积累后集中压缩并原子交换；不为每次删除即时压缩。通用 culling 之后单独讨论。
* 通用 culling 前置计划已写在 [GENERAL_CULLING_PLAN.md](../planning/gigavoxel/GENERAL_CULLING_PLAN.md)：renderer 级 DrawRegistry，DrawItem 可表示 GigaVoxel LOD Node，DrawRange 表示 subchunk/geometry，CullView 跨帧保存 History HiZ 和视图状态。先固定容量稀疏输出，暂不做历史可见列表和 GPU count。
* `mi/renderer/shaders/Sky.hlsl` 的 aerial perspective 透射率修复（c65b854）只在 StaticMesh light room 的 legacy 和 registry CPU 两条路径上验证过。ReferencePathTracer 与 MacroMC 没有针对这项共享 shader 修改重跑。

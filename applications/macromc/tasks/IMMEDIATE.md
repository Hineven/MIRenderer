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
* 2026-11-26 帧率显示：状态栏原来显示的是主线程循环的间隔，主线程按显示器刷新率限速，所以恒为 60。现在状态栏和调试面板显示渲染线程的帧率，调试面板另有渲染线程自身耗时、等 RHI 线程、等 GPU 和 GPU 时间四项；`get_status` 返回 `frame_ms`、`render_thread_ms`、`rhi_wait_ms`、`gpu_wait_ms`、`gpu_ms`；`mc debug dump` 打印上一帧 GPU 时间最长的 24 个图段。
* 2026-11-26 渲染线程每帧遍历全部节点的问题：出生点机位下基线是渲染线程每帧 55 到 60 ms、16 到 19 fps，GPU 0.94 ms。改动后四次是 142 到 182 fps，渲染线程每帧 5.0 到 5.9 ms（LOD 生成占约 14 个核时）；一次运行里把工作线程限到 2 个，稳定后是 224 到 248 fps。改动：可见性判断不再线性查找；LFC resolve 和流送 tick 按下标工作，节点存连续数组；已知为空的登记单独存表，resolve 不访问它们，隔 64 帧扫一遍；相机、节点、精确区块都没变且没有传输完成时跳过 LFC tick；精确区块的 tick 合并成一遍。过程和测量陷阱见 HISTORICAL_LESSONS.md，测量脚本 `temp/pq/perf_probe.py`。
* 2026-11-26 存档 payload 编码：混合子块按层光栅顺序做游程（索引位加 4 位的段长减一，codec 版本 1），schema 不变，接触掩码照旧存库。全量测量见 CHUNK_ARCHIVE_DESIGN.md 第 3 节。同一个改动里修了两处存档写入：`format_ver` 原来是 SQL 里写死的 0，现在写 `kChunkCodecVersion`；另一格式的记录在保存时无条件覆盖，旧存档打开后旧记录会随重新生成被替换。
* 2026-11-27 alpha mask 方块和有朝向方块：`BlockDefinition` 加了 `alpha_mask`、`mergeable`、`axis_oriented`，新增橡木原木和橡树树叶，贴图取自 Minecraft 1.20.4。VC 和 TFC 里含非 opaque 三角形的子块走带图集 alpha 测试的管线，不剔除背面；LFC 全 opaque。世界生成器在原点地面生成一棵占位橡树。实现说明见 gigavoxel_transparent_materials.md 第 10 节。
* 2026-11-27 修了 LFC 请求在节点注册的那个 tick 被取消的问题：`TickLFCStreaming` 清扫未注册请求表时，跳过逐节点循环在这一 tick 已经重新请求的键。回归用例 `LFCRequestAfterRegistration*`（旧写法下失败）。修后出生点一次热启动，光栅选择里的 788 个节点在生成服务里全部是激活请求。过程见 HISTORICAL_LESSONS.md。
* 2026-11-27 光栅请求的 final 限制在 4 km 内（`LFCGenerationService::Config::raster_final_distance`）。只有光栅原因的请求在 4 km 外拿 provisional 和存档里已有的 final；RT 请求不限距离。已经展开的子树在请求还在时跑完，因为只有归约出的 final 节点进存档，叶子块不进。相机把节点带进 4 km 时它会被重新规划。出生点一次热启动的读数：4 km 内光栅专属节点 3633 个全部是 final，4 km 外 956 个 provisional、159 个 final、264 个没有服务信息（没有查是什么）。
* 2026-11-27 `Expand` 时子节点已经全部是 final 的，父节点会被标脏。原来这时没有任何路径去排 Reduce；请求在 60 tick 的退休宽限内来回变化时会卡住。这个缺口没有单独复现过。
* 2026-11-27 修了 PTLAS 写入记录的 512 KB 暂存上限（原来取自 RDG builder 的线性分配器，每条 104 字节，最多 5041 个实例；现在放在渲染函数里的 vector）。超过 5041 个实例的机位没有重新跑过。
* 2026-12-04 cut 规模和 cut 维护的每帧开销（未提交）。cut 指已发布的覆盖节点集。`slow_gigavoxel_visibility` 机位（1920×1080）改动前 raster cut 有 39,802 个节点，其中 26,893 个的网格是空的，RT cut 有 9,824 个。空网格节点来自 macromc 的判定：体素里有实体格子就登记为非空，而 `LodSimplifier` 会去掉内部面，地下实心节点因此网格为空又留在 cut 里。改动分两侧：
  * macromc 侧，拓扑按可渲染几何算。`non_empty` 改为「自己有面」或「子掩码非空」。`BuildParent` 记录 `solid_child_mask`（内部没有空气格子的子节点）。`SelectMeshChildren` 用父节点六个方向的接触掩码判断全实体子节点在父节点边界上有没有面，没有面的不进 `child_mask`；接触至少是 `kNeighbour` 才算真值，provisional 节点保留完整子掩码。归约时判一次，每次网格任务再判一次。`solid_child_mask` 随 `child_mask` 的高字节存档，`kLodSimplifierVersion` 提到 5，旧的 LOD 归档记录会失效并重新生成。
  * 渲染器侧，登记为空的子节点不进 cut；网格为空且列出的子节点全部登记为空的节点离开 cut，内容出现时从最上层带标记的祖先重新进 cut。cut 节点的驻留、视锥可见性和统计改到环形队列的访问和脏节点循环里维护，删掉了每帧对 raster 和 RT 两个 domain 的整表扫描。`max_cut_visits_per_frame` 是每个 domain 每帧访问 cut 节点的上限，实现时取 5000，同一天为了帧率更稳降到 1000；下面两组读数都是 5000 时取的，1000 下的帧时间没有重测。`set_gigavoxel_lfc_budgets` 的 `max_cut_visits` 可以改。顺带修了 `RegisterLFCNode` 的一处问题：节点在空和非空之间切换时会生成第二条记录，旧记录的状态留在原处。
  * device 预算的驱逐改成增量列表（同一天）。可驱逐节点指有 device payload、既不在 cut 里也没被请求的节点，它们放在一个无序稠密数组里，位置记在节点记录上。payload 的出现和消失只经过 `PublishDevicePayload` 和 `RetireDevicePayload` 两处，LFC 节点的 `residency_required` 每次写入后都调一次 `SyncLFCEvictable`，列表靠这些点保持准确。必需的上传在预算下放不下时从这个列表驱逐，超预算时也从同一个列表驱逐，两条路径共用每帧上限 `max_device_evictions_per_frame`（默认 256，`set_gigavoxel_lfc_budgets` 的 `max_device_evictions` 可以改）。受害者取轮转样本（16 个）里离相机最远的一个，不再做全量扫描和排序。统计加了 `evictable_nodes` 和 `device_evictions`。回归用例 `LFCDeviceEviction*`：预算刚好满时上传自己腾位置、没有可驱逐节点时等待、每帧上限、超预算时必需节点不被驱逐、节点移除时离开列表，每一步用 `CountLFCEvictableMismatches` 对照全量扫描。
  * 驱逐改动的实测（各一次运行，机器共享）。同一轮巡游后 `slow_gigavoxel_visibility` 在 17 到 24 s 收敛到空洞 0/0，驻留 2047.9 MB，贴着上限；改动前同一路径停在 13 个空洞。稳定后 240 帧里 `giga_voxel_lfc_upload_ms` 的 p99 是 0，驱逐和平时的列表维护不占帧时间；`frame_ms` 的 p50 约 20、p99 在 33 到 51 之间，改动前巡游后同一机位的一次读数是 p50 18.1、p99 22.7，两者的差异没有归因。把预算一次调低 300 MB 做压测：每帧驱逐约 256 个节点时，驱逐本身占 1.4 到 4.5 ms，这些帧的帧时间在 27 到 43 ms 之间。
  * 一次运行（冷启动，稳定 401 s 后取 240 帧，机器共享）：raster cut 11,208（空网格 3,319，provisional 4,137），RT cut 4,174；可见节点 raster 1,743、RT 2,161，改动前是 1,755 和 2,077；空洞 0/0。`giga_voxel_lfc_cut_update_ms` mean 3.92 / p50 3.88 / p99 5.22 / max 5.75（每帧 9,174 次访问），`giga_voxel_lfc_visibility_ms` 0.003，`renderer_total_ms` mean 7.09 / p99 9.71，`frame_ms` mean 10.17 / p50 10.2 / p99 12.53 / max 13.06。改动前这个机位的耗时没有存下来。
  * cut_update 的耗时随访问数线性增长：预算 2000 时 2.06 ms（4,000 次），50000 时 6.34 ms（15,382 次，等于整个 cut）。遮挡查询开关对这个耗时没有影响（每帧约 1,000 次查询，0 个被遮挡）。
  * 回归用例：`lod_test` 三个（`solid_child_mask`、`SelectMeshChildren` 的侧面接触和全高以上的竖向接触），`test_giga_voxel_streaming` 的滚动维护（预算 1）、已知空子节点、空子树三个场景。
* 待细想（2026-11-27）：BLAS 做成不透明的数据块，由渲染器交给 macromc 缓存。缓存职责在 macromc 侧，现在还没有内存内的缓存；原计划里 BLAS 在渲染器侧也有 cache。渲染器侧的 BLAS cache 和 async compute 构建排在这之后。
* 未解决：
  * 原点的占位橡树在真实世界里看不到：原点地面在 y=464，水面到 y=500，树在水下约 36 m。真实存档在原点周围已经有 250 个精确区块，是加树之前生成的，生成器身份没有变，这些区块不会重新生成。要在原点看到树，得重新生成这些区块或者重置存档。
  * 非 opaque 子块整个不剔除背面（子块粒度，和 RT 的 BLAS 分组一致）。2026-11-27 一次 12 秒的出生点运行结束时，光栅 draw 有 5689 条 opaque、1261 条 masked，当时流送还在进行，masked 子块里是什么方块没有查。混合子块的 opaque 部分单独一条 draw 的拆分没有做，做法见 gigavoxel_transparent_materials.md 第 10.4 节。
  * 引入 masked 管线之后的帧时间没有归因：上一版构建在出生点流送稳定后的一次探测是 120 到 140 fps、渲染线程 6.3 到 7 ms，上文的基线是 142 到 182 fps、5.0 到 5.9 ms。关闭背面剔除这一版只在流送进行中跑过 12 秒，没有稳定状态的读数。
  * final mesh 等邻居的真值，邻居闭包大时等得久（30 s 内 L5 只建了 76 个）。
  * final LOD 对整格脚印取最大值，provisional 只采格心。平原两者一致，山地 final 更高（东北一次测量：L5 平均高 31 m，L6 高 52 m），同一节点换数据时有台阶。
  * 方块更新只接了一半：读节点会重新比较接触掩码，包含被编辑区块的 LOD 节点没有重新归并（`lfc_generation_service.cpp` 的 `TODO(block update)`）。
  * 冷启动时地面机位的近处仍会闪一小段。修复后逐帧看过一次（干净存档，128/128）：前 21 帧没有几何，随后 4 帧是地面，第 25 到 39 帧里地面和背景交替，其间盖住相机的节点从 L11 逐级降到 L4，第 40 帧起稳定。
  * 冷启动的主上传阶段（约 2.6 到 4.9 s）有 150 到 300 ms 的长帧，三次运行里 64/48 出现 1 到 3 次，128/128 出现 2 到 4 次。来源没有查，候选是每帧的 BLAS 构建、几何堆扩容时的整块拷贝和生成服务的 CPU 占用。
  * 几何堆冷区的初始余量是 2^20 个顶点和 2^21 个索引。这个场景一次冷启动里两者各扩容 4 次（按调试转储里的容量读数）。按代码，每次扩容要求上传会话全部结束，拷贝完成之前新的上传都被挡住。
  * 帧率离 300 fps @ 720p 还有距离，剩下的三块都在这次的改动之外：
    * 绘制列表：每个非空子块一条 indirect draw，每帧重新生成并上传，渲染线程约 1.1 ms（命令条数没有量）。要降下来需要合并子块的绘制（涉及可见性载荷和解码着色器），或者把命令缓冲做成跨帧持久。
    * 渲染器自身每帧约 1.5 ms（RDG 执行 0.56、UI 加图编译 0.58）。
    * LOD 生成占满所有核期间，渲染线程每帧 5.2 ms，工作线程限到 2 个时 3.5 ms。
  * LFC tick 跑一次约 2.4 ms（一次运行，流送进行中的时间窗里 67% 的帧在跑，平均 1.6 ms）。现在只在相机和状态不变时跳过，相机移动时每帧都会跑；「只重算变化的那棵子树」没有做。
  * 粗 LOD 的正面命中仍可能与细 LOD 表面不一致，需要 LOD 生成器给出保守的几何误差界。
  * 高机位仍是临时 LOD 的平台状块面（`max_final_level=5`）；长期漫游和完整 final 生成未验收。
  * 世界存档随运行时间增长：请求区域内 L1 到 L5 的 final 节点持续落盘，没有清理策略。2026-11-26 游程编码之后的一次测量（干净存档，出生点闲置 180 s）：存档从 0.40 GB 到 1.31 GB，其中 LOD payload 81 MB（同一批节点按旧编码是 629 MB）、边界掩码 552 MB、宏观地形 397 MB，其余约 276 MB 是行开销和页内空隙。改动前的记录是约每分钟 0.5 GB。现在体积主要在每行 1.28 KB 的边界掩码上（空节点也带），它还让一行达到约 1.4 KB，一个 4 KB 页只放得下两行。掩码没法由节点自己的体素精确重算（131 万行上比较过，最接近的规则仍差 231 个位），所以继续存库；抽样 23,440 个掩码，71% 全空气、22% 全实体，逐字节游程平均 3 字节，压缩掩码没有做。关闭时的保存背压和内存增长未专门测量。
  * 同一组运行里，紧接着的热启动 2 秒时有 880 个 LOD 节点和 4803 个精确区块命中，4 秒时驻留节点数回到冷启动结束时的水平；前 12 秒仍生成了 26.7 万个叶子块和 3.7 万个节点，存档多了 78 MB。原因没有查。
  * `VulkanSyncPoint::Wait` 超时（代码 2 s，注释写 500 ms）会终止进程。
  * 启动时的相机占位位置会让 LFC 围绕原点发请求。宏观地形从存档加载完成之前，流送位置是 `(0, 600, 0)`，之后才跳到地形出生点（当前存档里离原点 6.2 km）。按「已展开的子树跑完」的规则，原点附近在这几个 tick 里开始展开的子树会全部做完并存档。2026-11-27 两次连续的热启动（出生点附近已是 final）：第一次启动后 9 秒已生成 30.5 万个叶子块，39 秒时 60.7 万个，服务节点表先到 9.0 万再回到 1.2 万；第二次前 9 秒生成 20.7 万个。出生点周围各节点的状态和之前相同。查临时存档：原点 4 km 内多了 24 个 final 的 L5 节点（约 80 万个叶子块，和两次的生成量对得上）。原点 4 km 内成为 final 之后，每次启动会变成围绕原点的一批加载和网格化。没有修；方向是出生点解析之前不发出 LFC 请求，或者启动时直接用上次的玩家位置。
  * 修复后的冷启动生成量没有和带 bug 的基线（89 秒 218 万个叶子块）对比过；连续移动、传送时 4 km 边界两侧的表现没有验收。
  * 离原点约 10 km 以外出现疑似 SSRT 精度不足和几何接缝的问题（2026-11-27 观察，未定位）。之后调试限制在原点 5 km 以内，远机位不作为这轮渲染验收的机位。
  * 2026-11-27 的几项改动之后没有重测的条目：上文「热启动 2 秒时有 880 个 LOD 节点」和「前 12 秒仍生成 26.7 万个叶子块」两组数字。
  * cut 里还剩 3,319 个空网格节点（2026-12-04，`slow_gigavoxel_visibility`，按层级：L1 887、L2 1,070、L3 167、L4 748、L5 447）。L4 和 L5 的那些是 provisional 节点，子掩码完整，判定不了为空。L1 和 L2 的那些是 final 节点，按之前的分析停在了「自己这一级为空、父节点还想细分、子节点没被请求」的状态，没有逐个核对过。
  * host 预算的驱逐还是原来的写法：超过 `host_budget_bytes` 时每帧全量扫描 `lfc_host_payload_keys_` 并排序。device 侧改成增量列表时没有动它，它也没有「必需的 host 载入放不下」这个触发条件。这次的运行里 host 用量约 573 MB，离上限还远，没有触发过。
  * 驱逐压测的第一次运行里出现过两帧 124 和 144 ms（预算一次调低 300 MB，当时上限是 1024），其中驱逐自身只占 7 ms；上限改成 128 和 1024 的后两次压测没有复现。来源没有定位。
  * `slow_gigavoxel_visibility` 单独冷启动的那次运行里，`pending_requests` 从 350 s 到 397 s 一直是 1，没有伴随空洞。是哪个节点的请求、为什么挂着，没有查。
  * 测量脚本每 2 s 轮询一次 `get_gigavoxel_lfc_stats`，各机位稳定后最近 120 帧里的最慢帧是 282 到 554 ms（`home` 322.9、`underground` 304.3、`bug_3` 287.0、`bug_far_camera` 554.3、`low_frame_rate` 442.3、`slow_gigavoxel_visibility` 281.6，各一次运行）。这些帧来自 RPC 处理还是机位切换，没有区分。

### RT 与光栅覆盖统一的开销（2026-11-27 分析，没有改产品代码）

把 RT 的分裂阈值和屏幕尺寸阈值改成和光栅相同，量了一次，代码已改回。脚本 `temp/pq/lfc_cost.py`，数据在 `temp/pq/ui/lfccost_*`。
* 规模：出生点 RT 集从 944 个节点、23 万三角形、24 MB（网格加 BLAS）变成 2903 个、58 万、61 MB；东北从 3451 个、290 万、282 MB 变成 4699 个、727 万、697 MB。
* 稳态 GPU：三段射线合计基线约 0.21 ms，统一后相差 0.01 ms 以内；`BuildPartitionedTLAS` 各只取到一个样本（0.39 对 0.45 ms）。
* 传送东北后的 60 秒：超过 50 ms 的帧 23 变 52，渲染线程单帧 `work` 最大 72 变 132 ms（BLAS 构建的驱动调用）；RT 集收敛时间都是约 11 秒。
* 统一后 PTLAS 实例超过 5041，撞上一条的上限；实验里临时绕过后才量到东北的数据。
* 统一后 final 级联停摆（服务节点表只剩 21 个种子根），是上面请求取消问题的结果：RT 集和光栅目标重合后没有 RT 专属节点。
* 2026-11-27 定下走路线 2：远场走不依赖 RT 的 GI，近远场之间过渡。第一步把太阳光照换成阴影贴图，计划见 [SUN_SHADOW_MAP_PLAN.md](../planning/gigavoxel/SUN_SHADOW_MAP_PLAN.md)；VSM 在后。
* 2026-11-27 阴影贴图讨论中已定的约束：光空间 clipmap，层级每层 2048²，最细层覆盖 128×128 m（1/16 m/texel），逐级覆盖到最远视距；近场 fallback 用单独的 RT 阴影 pass，不走 DI 管线；直接光先切到阴影图并关闭 DI 对太阳的采样，GI 和体积光照以后切；直接光采样采用沿光方向的 march，不用 PCSS，RT hit point 可以单点采样加 bias jitter；云阴影单独做 XZ 透射率图，暂不做；不做远场高度场步进；月亮阴影暂不做，只增加太阳方向变化功能。
* 阴影贴图实施前的设计验收项：march 的层级接续和深度穿越判定；每帧采样预算与深度加速结构；视锥外 caster 的枚举和未流送区域的语义；活动图/更新图的跨帧生命周期；太阳方向变化时整套阴影帧的切换（若重建期间仍要使用旧帧，单个 pending 层级不够，需要两套完整帧或接受回退）；大世界坐标下的光空间局部坐标。

### 通用 DrawRegistry 与 History HiZ（2026-11-28，未提交）

实现和验收数据见 [GENERAL_CULLING_PLAN.md](../planning/gigavoxel/GENERAL_CULLING_PLAN.md) 第 11 节。
* 阶段 0 到 4 的主体实现已经落地：GigaVoxel 和 StaticMesh 共用持久 DrawRegistry，主光栅可以走 CPU 或 GPU 通用视锥剔除，History HiZ 使用独立的最远深度金字塔。额外的 128×128 m 正交 CullView smoke 已验证独立输出、History 生命周期和 viewport 失效，没有接入实际阴影 pass。材质的 forward/double-sided 变化现在通过材质反向引用推进 mesh raster revision，adapter 能迁移对应 DrawBatch。
* 默认仍是 `r.draw_registry.enable=true`，`gpu_culling=false`，`gpu_draw=false`，`history_hiz=false`。同会话性能采样里的流送集合不同，History 后的真实可见数也还没有读回，暂时没有总体收益结论。
* 本轮 device lost 调查中定位到 cull 在 item/range 上传前执行，compute 因而读到旧 mirror。输入已改为 cull 前显式有序上传，稀疏输出先清零，CPU、GPU 和公共间接发射路径都加了容量及工作量上限。修复后的命令对照和画面回归中没有再出现 device lost，其他触发路径未覆盖。
* 已跑：MacroMC 14,984 条非零 GPU 命令与 range 五字段一致；StaticMesh 和 MacroMC 的真实 indirect draw、History、100 m 移动及重新收敛对照均为 visibility/depth 零差异；2 个多视图 smoke 和 12 个 GigaVoxel streaming cases 通过。`temp/pq/viewer_culling_dynamic_cmd.py` 的 baseline、两次 transform、hide/reveal、material 切换和恢复共 7 组小 buffer 对照全部一致；forward/double-sided 时 deferred 从 11 降为 9、forward 从 0 增为 2，恢复后回到 11/0。
* 待补：StaticMesh geometry 内容变化和实例删除；GigaVoxel 热子块与整节点删除、ID 复用、冷热迁移和几何堆扩容；实际窗口 resize/disocclusion 的更多全屏时序。GPU 实际可见计数读回和控制流送集合后的性能复测也未做。
* 动态全屏 A/B 受既有 ZMQ 导出不稳定阻塞：多次服务端记录所有 part 已发送，客户端 60 秒内收不到元数据。一次带时间戳的运行里服务端在请求后 26 ms 回复，问题仍未定位。suspended、隐藏窗口和降低分辨率都没有消除该现象，因此动态验收改用小 buffer；一组非 suspended 全屏对照还因两次导出之间视角改变而废弃。
* `mi/rdg/rdg_builder.cpp` 仍从 moved-from 的 `culled_edges` / `culled_pass_heads` 读取前驱计数。一次全局改动已撤回，需要独立图调度测试后单独修复，不能算作本轮已解决。

### StaticMesh 地面黑线（2026-11-28，未提交）

* 已定位到 aerial perspective composition，不是 DrawRegistry 或 diffuse indirect。`BakeAerialPerspective` 在地面截断积分后又把 ground-hit texel 的透射率强制清零，导致地表网格的 direct、indirect 和 specular 都被乘没。现在保留同一截断段的 `exp(-ViewOpticalDepth)`，修复在 `mi/renderer/shaders/Sky.hlsl`。
* 同一 suspended 64 帧机位下，legacy 和 registry CPU 的矩形黑条都消失。LUT 零值 RGB 分量从 34,260 降为 0，地面区域纯黑像素从 1,845 降为 271，两个原黑线中心的 radiance 恢复到 2.83 和 3.32；两条路径的 color MAE 为 0.050。详细证据见 HISTORICAL_LESSONS.md，通道和脚本在 `temp/pq/viewer_gi_probe.py`、`temp/pq/ui/viewer_gi_probe/`。
* 本次只验证了 StaticMesh light room 的 legacy 和 registry CPU；ReferencePathTracer 与 MacroMC 尚未针对这项共享 shader 修改重跑。

### Debug UI（ImGui，未提交）

代码在 `applications/macromc/ui/`。2026-11-27 按决定拆掉了自制的声明式 UI 抽象层，调试 UI 直接调 ImGui。成品游戏 UI 走单独的 3D 绘制流程和自定义 shader，不经过这一层。调试脚本在 `temp/pq/ui_*.py`，会话类是 `temp/pq/ui_session.py`。
* 结构：一个 `DebugUi` 类，按窗口拆在 `ui/src/*_window.cpp`，对外头文件 `include/ui/debug_ui.h` 不包含 `<imgui.h>`。不依赖 ImGui 的部分是 `TimeSeries`、`UiImage`、指令补全和 `TerrainMap`。UI 跑在主线程，应用每帧交一份 `DebugSnapshot`；`RenderTo` 在渲染线程把绘制数据画进 backbuffer。Profiler 指标由 gameplay 线程每 6 tick 发布，宏观地形在 `StageS0_Registry` 发布，两者都在 `gameplay_debug_mutex_` 下；帧历史和 GPU 分段由 `RenderThreadContext` 在 `frame_timing_mutex_` 下发布。
* 窗口：状态栏显示 FPS、帧时间、渲染线程耗时、GPU 时间、区块、上传和网格数，带 tooltip，右端是 Console、Debug、Overlay 三个开关。Console 有级别过滤、换行的日志、用法行、补全列表和输入框。Debug 窗口有 Performance、Streaming、Renderer、Camera、Profiler、Terrain、Commands 七个标签页。
* 控制台：Tab 补全；有多个候选时再按 Tab 逐个循环；候选唯一且在行尾时补一个空格。Up/Down 翻历史。书签名、标签页名、地形图层名和 on/off 都有补全和参数说明。
* 开关语义：Debug 开的是菜单里的调试窗口。Overlay 让调试窗口在菜单关闭后留着，不接收输入。Overlay 跟着窗口走：打开 Overlay 会带上窗口，关掉窗口会关掉 Overlay。菜单关闭时执行 `mc ui debug on` 会打开 Overlay。
* 指令：`mc ui console|debug [on|off|toggle]`、`mc ui tab <tab>`、`mc map view <x> <z> <width_m>`、`mc map layer <layer>`、`mc map sample <x> <z>`（同步回复）、`mc map tp <x> <z> [altitude_m] [pitch_deg]`。
* 地形页有 13 个图层。滚轮绕光标缩放，跟随玩家时绕玩家；拖动平移；单击选传送目标，双击传送；到达高度、俯仰和是否朝北在地图下方设置。
* 显示缩放：UI 用逻辑坐标，`--scale 2` 时窗口和字体都是两倍像素。这台机器的显示器是 200% DPI（`GetDpiForWindow` 返回 192），默认 scale 下字体是 13 物理像素。
* 2026-11-27 验证（RelWithDebInfo，1280×720，appcheck 目录的临时存档，脚本驱动）：
  * 控制台键盘路径，用 `PostMessage` 投递键盘消息，逐张截图核对：补全列表、Tab 补全与循环、Enter、历史、书签名补全。窗口不在前台时通过了一次。
  * 地形页鼠标，移动真实光标并在结束后放回：滚轮 500 到 320 到 256 km，缩放前后光标下的世界坐标相同；拖动后按下点的内容跟到松开点；单击选点；双击传送，日志里的 `Teleported to` 与选点读数一致；Zoom in、Zoom out、Player、Whole domain 按钮和图层下拉。
  * 状态栏的三个开关。Console 显隐；Debug 在 Overlay 开着时能关掉窗口；Overlay 开关。
  * 从控制台回车执行 `mc ui tab terrain` 后切到 Terrain 页。`mc map view`、`mc map tp`、`mc map sample` 的回复与地图读数一致。
  * `MACROMC_ENABLE_DEBUG_UI=OFF` 时 `macromc_app` 能编译链接。验证时临时改了 `cmake-build-relwithdebinfo` 的选项，之后改回 ON。
  * `--scale 2`（2560×1440）：布局与 scale 1 相同，地图悬停读数和按钮点击位置正确。
* 没有验证：
  * 窗口有焦点时的鼠标路径。ImGui 的 GLFW 后端在窗口有焦点时每帧喂真实光标的像素位置，`DebugUi::BeginFrame` 里补了一个除以 scale 的事件盖过它。这段只有代码推理，测试会话没有拿到前台焦点。
  * 一次运行里 `mc map view` 之后 Follow player 复选框显示勾选而视图停在指定的中心；之后三次运行里没有复现，其中一次是同样的连续发送，原因没有找到。
  * bypass（`MI_BYPASS_RHI_THREAD`）构建没有试。
  * 各标签页只有截图目检，Console 和 Terrain 之外的控件没有逐个操作。scale 取 1 和 2 以外的值没有试。
  * 没有写单元测试。

### RenderSpace 与大世界精度（2026-11-29，实施中）

基线提交为 `421e8b5`。本轮采用 snapped RenderSpace：CPU 保留权威世界状态，GPU 光栅、运动矢量、TAA 和 PTLAS 使用相对当前 render base 的 float 坐标。
* CPU 表示：`Transform` 的世界位置改为 double，新增 double `WorldAABB`，DrawRegistry 和 CPU culling 使用高精度世界 AABB。局部几何和局部 AABB 继续使用 float。
* 变换分解：每个 Renderable 维护 `WorldBaseTransform`，包含 int32 世界 base 和 local-to-base 的 float 矩阵。base 取世界平移的整数部分，矩阵保留线性部分和小数平移。光栅与 PTLAS 通过整数 `base - render_base` 消除大坐标，再转换为 float；不能从 float 世界矩阵反推高精度 base。
* GigaVoxel：区块和 LOD 节点同样保存 `WorldBaseTransform`。持久 DrawItem 记录实例侧变换和实际 `chunk_header_index`，Renderer 以 `DrawItemId` 为行号维护普通 RDG current/previous buffer；光栅 binding 和 visibility payload 携带 DrawItemId，RT 编码保持不变。稳态只上传脏行，历史按行推进，re-snap 不产生变换上传，也不使用 bindless storage buffer。
* RenderSpace：默认 256 m snap，主视图、阴影和 PTLAS 共用当前 render base。新增 RenderToNDC 等矩阵，GI 原有的 WorldToNDC 入口暂时保留。当前和上一帧的 Renderable 变换都用当前 render base 求 motion vector，re-snap 不重置 TAA；需要跨 origin 保存的位置按 origin delta 重定位。
* PTLAS：re-snap 时全量重写 instance transform 和显式 AABB，使用既有 inplace update。集中更新需要单独记录 p99 和最慢帧，不能用平均帧时间掩盖。
* GI 延后：HashGrid、WorldRadianceCache、屏幕/体积 probe 和其他持久 GI 世界坐标索引的迁移、重定位与精度增强不在本轮。GI 暂时保留绝对 WorldPosition 和原 WorldToNDC 路径；光栅 decode 额外保存精确 RenderPosition 供 RenderSpace 路径使用。后续需要单独审计跨 re-snap 的缓存身份和混合版本行为。

### 其他
* 待讨论：VC/TFC 共存、LOD 选择、renderer streaming 和 MacroMC 命令契约。
* 待做：block place / block destroy（测试 chunk update streaming 全线跑通）；VC 区块光栅迁移到 mesh shader（大规模 GPU-driven culling 的前置）；动态天空盒渲染。
* 阴影改造配套：主光栅和阴影共用持久 draw slot。subchunk 删除先写 0 index/0 instance 的 tombstone，采用稳定 slot allocator 和延迟回收，空项积累后集中压缩并原子交换；不为每次删除即时压缩。通用 culling 之后单独讨论。
* 通用 culling 前置计划已写在 [GENERAL_CULLING_PLAN.md](../planning/gigavoxel/GENERAL_CULLING_PLAN.md)：renderer 级 DrawRegistry，DrawItem 可表示 GigaVoxel LOD Node，DrawRange 表示 subchunk/geometry，CullView 跨帧保存 History HiZ 和视图状态。先固定容量稀疏输出，暂不做历史可见列表和 GPU count。

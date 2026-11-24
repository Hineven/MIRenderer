# MacroMC 线程模型：gameplay / render 分离

> 状态：三线程与 bypass 通路已落地；本文记录稳定线程契约。
> 关联：`TICK_PACING.md`（stage 契约）、`CHUNK_REGISTRY_DESIGN.md`（registry/streaming）、`PROFILER_DESIGN.md`。

## 0. 为什么要分离

S3 即将从 stub 变成真正的 GPU upload（GigaVoxel）。单线程下 S3 的 GPU upload 会阻塞 gameplay 的固定时间步长（当前 60 Hz）。而且 GigaVoxel 的 LOD streaming 是 render 侧的自主行为（见 §2），它和 gameplay tick 是两种不同频率、不同数据的工作，强行串在一个线程里会互相拖累。

核心原则：**gameplay 线程永远不碰 RHI**。这绕开了 mi/renderer 核心层的所有跨线程风险（RHIResource 非原子 refcount、SPSC 删除队列、owner_thread_ 断言）——因为只有 render 线程碰 RHIResource，那套单线程假设全部成立，不用改。

> 核心层改动评估：**极小**。不需要改 RHIResource refcount / 删除队列 / frame index。
> 唯一可能要动的是 `mi/core/include/core/thr.h` 加一个 `ThreadType::kGameplayThread` 枚举值。
> 真正的改动全在 macromc 层（三线程启动 + 命令队列 + bypass 宏）。

## 1. 三线程模型 + bypass 宏

```
frame 线程 (main): glfw + 窗口 + Debug UI + 玩家输入控制器（每帧求值 action、驱动本地玩家/相机）
              → 投递动作事件（PlayerActionEvents）给 gameplay（typed SPSC ring）+ 相机快照给 render
gameplay 线程: 固定 60 Hz（统一速率；多速率以后再加）, S0→S1→S2→boundary→S4, 纯 host 计算
render 线程:   自由 FPS, drain gameplay 命令 + GigaVoxel 自主 streaming/LOD + RenderFrame + AdvanceFrame
```

- glfw 必须在创建 window 的线程（frame 线程），无法移走。
- gameplay 和 render 各自独立循环，靠命令队列通信，无锁等待（除队列本身的并发原语）。
- **`MACROMC_BYPASS_RENDER_THREAD`**（CMake 宏，调试用）：开启时三线程合并成单线程——frame 线程串行跑 glfw + gameplay tick + render（就是现在的样子）。调试渲染 bug 时回归单线程，避免并发干扰。

> 参考：UE 的 GameThread / RenderThread 分离，以及 `ENQUEUE_RENDER_COMMAND` 的命令 marshaling 模式。

### 1.1 本地玩家的权威归属（2026-11-02）

本地玩家（相机实体）由 **frame 线程权威模拟**，不把同一个玩家再交给 gameplay 线程做第二套积分：

- **朝向**：每渲染帧应用鼠标增量（`PlayerEntity::ApplyLook`），不等 tick。
- **位置**：frame 线程上的固定 60 Hz client tick（`TickLocalPlayer`）积分；每帧最多补 10 步，掉帧时移动速度仍按墙钟走。
- **渲染**：相机位置在上一 / 当前 client tick 之间按 accumulator 的 alpha 插值；朝向直接用当前值（与 MC 的 `Entity.turn` + partial-tick 相机同构）。
- **gameplay 线程**：只接收 `PlayerActionEvents`（动作边沿 + scroll），**不**接收 held 状态或玩家姿态；不得对本地玩家做移动积分。位置通过 `GetStreamPosition()` 的发布快照读取。
- 以后接服务器时按 MC 的客户端权威模型：客户端发 pose + input，服务器校验并接受，不重算本地玩家移动。

## 2. 两套完全独立的 streaming（核心洞察）

gameplay 的 chunk streaming 和 GigaVoxel 的 LOD streaming 是**两套独立数据、独立范围、独立驱动**，不要混淆。

|  | gameplay streaming | GigaVoxel streaming |
|---|---|---|
| **数据** | ChunkData（精确 voxel，sim 用） | TFC + LFC（渲染专用 LOD：octree node、brick） |
| **范围** | sim envelope（R=8 active） | render distance（远大于 sim） |
| **驱动** | gameplay 线程先查 Archive，miss 后交给 TaskGraph worker worldgen | render 线程选择 LOD 并发送请求，gameplay 的 `LFCGenerationService` 调度 Archive 和 worker |
| **目的** | gameplay tick（物理/红石/事件） | 画面 |
| **谁管** | gameplay | render |

**关键推论**：
- 远处一个 chunk 在 gameplay 层根本没加载（超出 sim envelope），render 仍可向 MacroMC 请求该区域的 LFC 节点。
- gameplay chunk unload **不影响** render——render 的 GigaVoxel 数据是独立的，有自己的生命周期（render-distance、fade）。gameplay 只需告知 GigaVoxel"哪些 chunk 更新后渲染数据如何"。
- **LOD stream worker 用同一个 TaskGraph 池子**（不是 render 独立池子），由 gameplay 的 `LFCGenerationService` 按 active 状态、请求优先级和 LOD 层级调度。Renderer 不直接提交生成任务。

## 3. GigaVoxel renderable：自给自足的渲染实体

- **一个 shell 对应一个 GigaVoxel renderable**。
- renderable **不是 gameplay registry 的镜像**。它是自给自足的渲染实体，自己维护：
  - TFC/LFC cache、page table、brick allocator
  - LOD 选择（按相机距离）
  - visibility culling
  - render-distance streaming（向 gameplay 请求所需 LFC host 数据）
- gameplay 的 voxel 更新只是 renderable 的**一个数据源**（近处高精度数据来源）；远处低 LOD 由 MacroMC 生成并持久化，renderable 负责选择、流送和驻留。

## 4. gameplay → render 通信：命令队列

- **MPSC 命令队列**（main/gameplay/ZMQ 等多生产者，每条队列只有一个消费者）。`ThreadCommandQueue` 用 mutex 保护投递和单消费者 drain。
- payload 是 `std::variant`：`UploadChunkMesh`、`DestroyChunkMesh` 等。相机不走命令队列，
  改用 frame 线程发布的 latest-wins 快照（`RenderThreadContext::PublishView`），
  这样 gameplay tick 变慢时视角不会冻结。
- **移交语义**：gameplay 把 meshing 产出移交给 render，之后不再持有。render 是该数据的唯一持有者（GPU buffer + CPU mirror）。
- `ExecuteOnRenderThread(lambda)` 作为 escape hatch（任意 lambda 排队到 render 线程执行）。
- render 命令按序处理，保证最终一致。render 画"稍微旧一点"的状态完全可接受（最多差一帧）。
- 渲染 bug 时开 bypass 宏回归单线程。

### 4.1 Debug UI 与命令路由

`MACROMC_ENABLE_DEBUG_UI` 默认开启。frame 线程执行完整 ImGui 生命周期，`EndFrame()` 把绘制数据复制为 latest-wins 的 `UiDrawSnapshot`；render 线程只消费快照并记录 RDG pass，不读取 ImGui context 或 IO。关闭编译选项时不编译 ImGui 后端，ZMQ 和远程日志保留。

`--scale` 只放大窗口、backbuffer 和 UI，scene film 保持基础分辨率。ImGui 使用未缩放的逻辑坐标，快照携带 `FramebufferScale` 供 render 线程换算裁剪区域。frame 线程的 GLFW 回调在鼠标未捕获时把窗口坐标转换为逻辑坐标；gameplay 捕获鼠标后仍使用原始增量。

反引号键由 app 统一处理。Console 打开时释放鼠标并禁止 gameplay 输入，关闭后按菜单状态恢复。UI 读取的 camera、gameplay 和 Renderer/LFC 统计都来自 POD 快照，避免访问其他线程拥有的容器。

`MacroMCApp::ExecuteConsoleCommand` 是 UI 与 ZMQ 共用的入口：player/UI/camera 命令交给 frame 线程，profiler 命令交给 gameplay，cvar 和 renderer 命令交给 render；bypass 直接执行。跨线程命令的完成结果经日志返回。

## 5. gameplay → render 的数据形态（per subchunk，移交）

- greedy mesher 产出：per-subchunk 的 mesh 数据（`VoxelMeshJobResult`，256 个 subchunk 槽）。
- 命令 `UploadChunkMesh{shell, coord, VoxelMeshJobResult}` 带 shell category 路由到对应 GigaVoxel renderable。
- 移交后 gameplay 侧 `pending_uploads_` 清掉该 entry。

### LFC 与 Archive 通路

LFC 使用独立的 `RegisterLFCNodeCmd` 和 `UploadLFCHostCmd`，只负责注册或更新 Renderer 数据。MacroMC worker 负责体素简化，并复用 greedy mesher 生成节点网格；bridge 把 atlas tile 转换为 direct RGB8。Renderer 不读取 `ChunkData`，也不在 render 线程生成 LOD。`LFCGenerationService` 的缓存驱逐只清理服务自己的状态，节点注册、host/device 驻留和 LOD 选择由 Renderer 管理。

`RenderThreadContext` 另持有一条 render→gameplay 的 SPSC 请求队列。render 在场景更新后收集 Raster、RT 和 fallback 请求，gameplay 在下一轮 S0 消费。队列满时请求保留在 `deferred_lfc_requests_`，后续帧继续投递。

`ChunkArchive` 使用专属 archive 线程，SQLite 连接只归该线程所有。`LFCGenerationService` 和 exact-chunk 请求都从 gameplay 线程提交，worker 不等待数据库。每次 exact 加载携带 `ChunkRegistry` entry 的 `load_generation`，卸载后重新加载的 entry 会拒绝旧 completion。关闭时先停止 gameplay/render 并等待 registry、meshing 和 LOD worker，再由服务通过 FIFO `Flush()` 排空保存及重试队列，最后释放 world data 和 Infra。

## 6. 与 TICK_PACING 的关系

TICK_PACING 的 stage 契约（S0→S1→S2→S3→boundary→S4）在分离后按线程归属重组：

| Stage | 线程 | 说明 |
|---|---|---|
| S0 Registry | gameplay | streamer tick（envelope/grace/advance） |
| S1 Simulation | gameplay | event drain + chunk tick |
| S2 Derivation | gameplay | mesh 派发（worker 跑）→ 产出 host 数据 |
| **boundary** | gameplay→render | gameplay 把本 tick 的渲染命令（UploadChunkMesh 等）推入命令队列 |
| S3 Upload | render | drain 命令队列，在 render 线程创建 GPU 资源 + upload |
| S4 LoosePhysics | gameplay | 跨 tick 物理 |

原来 S3 在 gameplay 线程，现在移到 render 线程。⊥ boundary 从"同线程的 stage 分隔"变成"gameplay→render 的真实跨线程命令投递点"。sync gate A/B/C 在单线程下是空操作（bypass 模式），分离后 boundary 成为真正的同步点（命令队列 drain）。

## 7. 风险与待定点

- **命令队列积压**：gameplay 60 TPS × 每次 N 条命令，render 60 FPS drain。如果 render 帧率掉到 gameplay 以下，队列积压。需要监控（profiler gauge）+ 可能的限流。SPSC ring 满了要处理（丢/等/动态扩容）。
- **bypass 宏的覆盖度**：所有跨线程代码路径都要被 bypass 短路。漏一处，bypass 模式下仍并发 = 失去调试意义。需要一个清晰的抽象（命令队列本身在 bypass 下变成直接执行）。
- ~~**GigaVoxel 的数据入口**~~ **[已确认 2026-06-17]**：mesh 数据移交（路径 A）。`UploadChunkMeshCmd` 携带扁平化后的 `{vector<GigaVoxelVertex>, vector<uint32_t>}`，indices chunk-local。`GigaVoxelVertex` 作为跨层数据契约（renderer 层类型对 game 层可见，符合 mirenderer "下层对上层可见"的分层约定）。LFC/TFC 需要的"表面块 + 颜色旁路"是 macromc mesher 的另一个输出，以后作为另一条命令（非同一 payload）。gameplay 线程完成任务簿记、领取 meshing result 并 flatten，随后经 SPSC 队列移交完整命令。render 线程只调用 `GigaVoxelShellRegistry` 执行上传，不读取 `ChunkMeshingContext` 或 `ChunkRegistry`；GigaVoxel 接收后自主管理驻留和流送。

### 7.1 已实现的结论（2026-06-17 第一轮 GigaVoxel 接入）

第一轮 GigaVoxel renderer 侧接入已完成并编译/回归通过（streaming_test 7/7），核心结论：

- **WorldData 接管 ChunkData 所有权**：WorldShellData 是唯一 owning 容器，ChunkRegistry 改非拥有（`Entry::chunk` 是 `ChunkData*`，`Find` 返回非拥有指针）。worldgen 产物通过 `ChunkInstallSink` 装入 WorldShellData，unload 通过 `ChunkRemoveSink` 清除。meshing 的 owning TRef lease 从 WorldShellData 取（`GetChunk`），不再从 registry。
- **GigaVoxel asset = per-chunk BLAS**：`map<ChunkId, TRef<AS>>` + `blas_dirty_` set。indices chunk-local（无 rebias）。atlas 全局共享（`GigaVoxel::SetGlobalAtlas`）。
- **asset 持 instance**：GigaVoxel 持 `TRef<GigaVoxelInstance>`，instance 持非拥有 `GigaVoxel*` 裸指针（避免 refcount cycle）。
- **BLAS build 时机**：UploadChunk mark dirty → `GigaVoxelInstance::Update` 内 build（第一轮塞进 RDG pass，后续大改改为 renderer 直接碰 RHI——见 GIGAVOXEL_RT_DESIGN.md）。
- **game-side**：`GigaVoxelShellHandle`（per shell，逻辑态，ShellId tag）+ `GigaVoxelShellRegistry`（挂 RenderThreadContext，`map<ShellId, TRef<GigaVoxel>>`）。
- **shell 创建**：显式 `CreateGigaVoxelShellCmd{ShellId, ShellCategory}`，atlas 全局不入命令。
- **暂未接入 TLAS**：第一轮 `GigaVoxelInstance::GetBLAS()` 返回 null，GigaVoxel 不参与 RT。per-chunk BLAS 已 build（验证正确性）但没喂给 TLAS。下一轮 renderer TLAS/BLAS 大改接入（见 GIGAVOXEL_RT_DESIGN.md）。

## 8. 实现顺序建议

1. **本文档**（固化决策）✓
2. **marshaling 骨架**：命令队列 + ExecuteOnRenderThread + bypass 宏 + 三线程启动。命令 payload 先放最小集（UploadChunkMesh 等），不依赖 GigaVoxel 具体结构；相机走独立的快照通道。
3. **把 S3 从 gameplay 移到 render**：StageS3 的逻辑（drain pending）变成 render 线程 drain 命令队列。
4. **GigaVoxel renderable**：实现 render 侧的 GigaVoxel renderable（shell = 1 个），接收 UploadChunkMesh 命令，建 GPU 资源。此时才确定 §7 的数据入口问题。
5. **GigaVoxel 自主 LOD streaming**：render 选择并请求远处 TFC/LFC，gameplay 服务生成和返回数据。

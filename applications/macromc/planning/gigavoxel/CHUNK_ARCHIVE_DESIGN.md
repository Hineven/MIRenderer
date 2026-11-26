# MacroMC Chunk Archive 设计

本文定义 MacroMC 整个世界归档的存储 contract。原始 chunk 是唯一事实来源，LOD 是可重建的派生缓存；SQLite 是首个后端实现，数据库细节不进入 gameplay、LOD worker 或 Renderer 的公共接口。

## 1. 模块与所有权

`macromc_archive` 位于 `applications/macromc/archive/`，依赖 world、core、prof、xxHash 和 SQLite。`ChunkData` codec 位于 world 模块，供 exact 和 LOD 共用，不要求 worldgen、mesher 或测试工具链接数据库。

一个数据库文件对应一个世界。Archive 负责：

- 世界元数据、宏观地形、原始 chunk、LOD 体素和持久化 dirty work。
- 异步读写、批事务、校验和与错误报告。
- 保存期间 payload 的所有权或引用生命周期。
- 有界队列、背压、Flush 和关闭。

Archive 不负责 LOD 简化、mesh 生成、显存流送或 Renderer 请求选择。

## 2. 数据表

首个 schema 包含三张表。

### `archive_meta`

世界元数据 KV，包括：

- schema version、world seed。
- generator identity、registry identity。
- 宏观地形缓存的文件路径、大小和内容哈希。

宏观地形缓存保持独立文件，不作为 GB 级单行 BLOB 写入数据库。

### `chunk_exact`

主键为 `(cx, cy, cz)`，记录：

- 逻辑 revision。
- generator identity、registry identity。
- format version、codec、payload length 和内容 hash。
- 原始 chunk payload。
- 可扩展的游戏状态段。

原始 chunk 的损坏或版本错误必须显式上报，不能转换为空 chunk。

### `lod_node`

主键为 `(level, nx, ny, nz)`，记录：

- source kind、source revision 和来源指纹。
- child mask，记录哪些子节点含有几何。
- generator identity、simplifier version、registry identity。
- format version、codec、payload length 和内容 hash。
- LOD 体素 payload。
- dirty／propagation 状态。
- `boundary_air_valid`：六个边界面各自的有效位。
- `boundary_air_hash`：有效位与位图内容的独立校验。
- `boundary_air`：六面接触层的空气位图 BLOB，共 10240 bit、1280 字节。

接触面的每个 bit 对应一个最细后代单元。bit 为 1 表示该单元包含空气或数据未知，meshing 必须保留对应表面；完全没有空气时才允许剔除。父级只归并同方向边界面，因此同级、跨级和沿 LOD 链的查询使用同一规则。exact envelope 附近可能同时存在 exact-region 与 LFC 覆盖，接触查询会合并这些重叠来源：空气继续向细层查询，任一层明确为实体就按实体处理。位图校验与体素 payload 校验分别执行，损坏或长度不符按 LOD 缓存失效处理。

LOD miss、损坏或版本不匹配可以删除并重建。旧 LOD 不得覆盖来源更新的记录。

## 3. Codec 与身份

codec（版本 1）直接保存 `ChunkData` 的 palette 和 subchunk 状态。空和均质的 subchunk 只存类型和索引。混合 subchunk 的 4096 个格子做游程编码：一段游程是一个 palette 索引加上沿 subchunk 存储顺序（x 最快，y 最慢）连续持有它的格子。一段写成「索引位」加「4 位的段长减一」，索引占 `bit_width(palette size - 1)` 位，所以一段最多 16 格，正好是一整行。位按低位在前打包，游程流的字节数以 u16 存在流的前面。游程编码不比 4096 字节的原始格子短时，subchunk 的 flags 第 0 位置 1，后面跟原始格子。

选这个顺序的依据是 2026-11-26 对当时存档（5.4 GB，55.3 万个混合子块）的全量测量，一段按「索引位加 4 位」计：混合子块的原始格子共 2266 MB，沿 y 轴逐列游程是 359 MB，3D Morton 序沿曲线游程是 175 到 242 MB，列按 2D Morton 排再沿 y 轴游程是 125 MB，按层光栅是 123 MB。九种顺序逐子块取最优是 122 MB，只比按层光栅少 0.4%。地形以水平分层为主，光栅序是一条不断的路径，均质区域保持连续。

解码时必须验证：

- 数据长度、版本和 trailing bytes。
- palette 数量和 slot 0 的 air 约定。
- 所有 subchunk index 小于 palette size。
- uniform／mixed 状态与 payload 长度一致。
- 游程里的索引都属于 palette，各段格子数之和正好 4096，最后一段结束在声明长度的最后一个字节之内。
- 内容 hash 与实际 payload 一致。

BlockId 由注册顺序分配，因此数据库必须同时记录 registry identity。身份不匹配时返回 `kVersionMismatch`，不能按当前注册表静默解释旧 ID。`format_ver`／`codec` 与当前构建不同的记录同样返回 `kVersionMismatch`，由调用方重新生成；重新生成后的保存会覆盖这条旧格式的记录（见第 6 节）。

## 4. SQLite 后端

打开流程：

1. `sqlite3_open_v2`。
2. 设置 WAL、`synchronous=NORMAL` 和 busy timeout。
3. 校验 `application_id`。
4. 空库（`user_version=0`）新建当前 schema。
5. schema version 与当前构建不一致时拒绝打开。不做前向兼容：旧库直接判非法，由调用方重建。

批写使用 `BEGIN IMMEDIATE`，同一批中的 upsert 和 dirty work 更新属于同一事务。任何失败都回滚并向该批所有请求返回错误。Flush 是 FIFO 栅栏，保证之前接受的写入已经提交，并保证对应 completion 在返回前可被 `Advance()` 收割。

首版不实现压缩和 shard。记录保留 codec 字段，后续可以逐条升级压缩格式。

当前 schema version 为 3，建表即包含 `child_mask` 与 `boundary_air_valid`／`boundary_air_hash`／`boundary_air`。不做 schema 迁移：非当前版本的数据库一律判非法，由调用方删除重建。记录层面同样只接受现况格式——`format_ver`／`codec` 不等于当前的 `kChunkCodecVersion`（现为 1，写入 `format_ver`）、或 `simplifier_ver` 不等于当前 `kLodSimplifierVersion`（现为 4）的 LOD 记录按版本不匹配处理并重新生成。接触掩码继续存库：L1 及以上节点的掩码是子节点掩码的折叠，记录的是最细分辨率下接触面有没有空气，无法由节点自己的体素重算（2026-11-26 在 131 万行上比较过）。

宏观地形（`MacroTerrainData`）作为世界生成的依赖数据随 archive 持久化：`macro_terrain_header` 单行存 config hash／seed／尺寸／格式版本／codec／平面数，`macro_terrain_plane` 按 `VisitPlanes` 顺序每平面一行 BLOB。原始约 1.3GB 超过 SQLite 单 BLOB 上限，故 worldgen 侧用 zstd 逐平面压缩后交给 archive 存 opaque 字节（archive 不依赖 worldgen 类型，也不碰压缩）。`SaveMacroTerrain`／`LoadMacroTerrain` 是同步接口（仿 `Flush` 用 promise 阻塞 writer 线程），供控制线程在 init/close 一次性调用；加载按 config hash 校验，不匹配返回空，调用方重新生成。离线 terrain_tool 仍用独立的 raw `.bin` 缓存（`MacroTerrainGenerator::Save`/`Load`），格式不变。

## 5. 线程与队列

Archive 使用专属线程，SQLite 连接只由该线程持有。当前 FIO 的错误语义、句柄缓存和单线程 FIFO 不适合承担数据库事务，因此不经过 FIO。

调用方通过有界 MPSC 队列提交请求：

- gameplay 的 `LFCGenerationService` 统一提交 exact、LOD 和 metadata 请求，worker 只生成体素与网格。
- completion 在约定的控制线程通过 `Advance` 非阻塞收割。
- 队列满时请求失败并显式返回背压。未完成请求计数同时覆盖等待队列、在途批次和未收割 completion，因此调用方长期不 `Advance` 也不会让完成队列无限增长。
- 异常不能跨线程传播。
- `Close` 停止接收新请求，排空已接受请求后关闭连接。

关闭顺序位于 world data 和 Infra 销毁之前。app 先停止 registry、meshing 和 LOD worker，再由 `LFCGenerationService::Close` 排空已接受及重试队列中的保存项。

## 6. 请求与结果

当前公共操作：

```text
RequestExactLoad / RequestExactSave
RequestLodLoad / RequestLodSave
RequestMetadataLoad / RequestMetadataSave
Advance / Flush / Close
```

`RequestLodSaveBatch`、`MarkSourceDirty` 和 `QueryDirtyWork` 留待真实 LOD 生成接入时实现。

结果包含 request id、key、generation、status 和 payload。状态至少包括：

- `kOk`
- `kNotFound`
- `kVersionMismatch`
- `kCorrupt`
- `kCancelled`
- `kIoError`

同 key 写入由 writer 顺序和 revision 守卫保证新旧关系。较大 revision 可以覆盖旧值；同 revision 仅允许相同内容 hash 的重复保存，冲突 payload 返回 `kStale`。写入期间出现更新 revision 时必须再次保存，不能清除新版本的 dirty 状态。守卫不保护对当前世界永远读不出来的记录：`chunk_exact` 里生成器或注册表身份不同的行、两张表里 `format_ver` 不同的行，任何 revision 的写入都会覆盖。

## 7. 保存与加载生命周期

保存请求必须携带不可变字节或 owning `TRef<ChunkData>`。Archive 在接受请求后持有 payload，直到数据库事务完成。

原始 chunk 在 Archive 接管前不得释放。写盘失败时 truth 仍由上层或失败结果持有，不能按已保存处理。

真实世界接入遵循以下生命周期：

- `ChunkRegistry::RequestLoad` 先通过 external-load sink 请求 Archive，miss 后在 gameplay 线程恢复原 worldgen task。completion 必须匹配 entry 的 `load_generation`，避免卸载并重新加载后安装旧数据。
- 生成结果安装和卸载时通过 owning `TRef` 保存 exact chunk。
- LOD worker 在有限的在途 job 中生成目标子树，同时完成简化和父级合并；结果由 gameplay 收割后写入 Archive。
- active 节点的首版 provisional 不等待 Archive 保存队列排空，final 记录仍在后续读取和重建流程中生效。读取到 final voxel 后先完成对应 mesh，gameplay 再原子替换 data＋mesh；当前版本在 final meshing 期间保持可发布。
- 原始 chunk 与 LOD 体素接受入队后才离开 worker 的在途集合；Archive 队列满时保存项继续留在 gameplay 重试队列。

## 8. 首阶段验证

- 空、uniform 和 mixed chunk codec 往返。
- 越界 palette index 和损坏输入返回 `kCorrupt`。
- exact 保存、关闭、重开和读取。
- not found、同键顺序和旧 revision 拒绝。
- payload 篡改被内容 hash 检出。
- Close 排空写入。
- `lod_node` schema 和 dirty 状态可用。

阶段 A 不接真实 worldgen 流送，不实现 LOD 简化、压缩、shard 或游戏状态迁移。

2026-11-23 验证结果：`macromc_world_test` 为 29/29，`macromc_archive_test` 为 7/7，`macromc_streaming_test` 为 18/18。新增覆盖包括 MFD 累加顺序、同 revision 冲突 payload、Flush completion 可见性和 exact 加载代际。真实 app 首轮写入 57,733 条 exact 和 62,010 条 LOD 记录，第二轮诊断采样为 exact 7,449 hits／0 misses、LOD 812 hits。绑定真实地形配置 hash 后的复测采样为 exact 9,357 hits／186 misses、LOD 577 hits，两轮均 orderly shutdown。数据库打开失败路径和队列背压尚无专项测试。

2026-11-26 游程编码的验证：`macromc_world_test` 36/36，`macromc_archive_test` 11/11，`macromc_lod_test` 25/25。`macromc_lfc_headless` 在一份只含 schema 和宏观地形的临时存档上跑两遍：第一遍请求的 166 个节点在 1.0 s 内全部 final，写入 1,314 条 LOD 记录和 125 条 exact 记录；第二遍 166 个 LOD 节点和 125 个 exact 区块全部从存档加载，生成 0 个。两份测试存档里的全部记录（headless 的 1,439 条，app 的 439,953 条）由 codec 的 Python 移植逐条解码、重算 hash 并重新编码，与 C++ 写出的字节一致。app 在干净存档上于出生点闲置 180 s 的一次运行：存档从 0.40 GB 到 1.31 GB，其中 LOD payload 81 MB（同一批节点按旧编码是 629 MB），边界掩码 552 MB，宏观地形 397 MB，其余约 276 MB 是行开销和页内空隙。

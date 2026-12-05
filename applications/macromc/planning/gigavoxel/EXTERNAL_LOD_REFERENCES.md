# Voxy 与 Distant Horizons 存储及 LOD 参考调查

本文整理 Voxy 和 Distant Horizons（DH）的存储与 LOD 实现，用于收敛 MacroMC 的 `ChunkArchive` contract 和 LFC 数据通路。调查基于静态源码阅读，没有构建或运行参考项目；性能和视觉判断需要在 MacroMC 中另行验证。

## 参考范围

- Voxy：`MCRcortex/voxy`，commit `5bf3335`。默认存储为 RocksDB，另有 LMDB、Redis 和内存后端。许可证为 All Rights Reserved / Do not redistribute，只参考设计，不复制源码。
- Distant Horizons Core：commit `88beae7`。持久层使用 SQLite，许可证为 GPL-3.0。MacroMC 采用独立实现，不直接复制源码。
- 本地只读源码位于 `temp/lod_archive_reference_20261123/`。该目录是调查材料，不属于项目实现。

## 核心结论

1. Archive 是对上层提供的异步语义和版本 contract，数据库只是后端实现。Voxy 的可替换后端和 DH 的 schema 演进分别证明了这两点。
2. 原始 chunk 是 truth，简化体素和 LFC 是可重建的派生数据。任何一级 mesh、颜色或 BLAS 都不应成为下一级 LOD 的输入。
3. LOD 切换需要保留父级数据，子级完整就绪后原子替换；临时数据只能补洞，不能覆盖更新的 chunk-derived 数据。
4. 第一版存储建议使用 SQLite + WAL，以固定 writer 和 region 批事务实现。自研 region 文件格式和 RocksDB 都留作后续替换选项。

## 存储实现对比

| 项目 | Voxy | Distant Horizons |
| --- | --- | --- |
| 默认后端 | RocksDB | SQLite |
| 主键 | 64 位打包 key，含 LOD、x/y/z | 数值复合主键，含 detail、x/z |
| 数据 | 各层统一的 32³ 体素 section | 各层独立的 64×64 柱状 run section |
| 压缩 | 后端外置 ZSTD/LZ4 | 每行记录 compression mode，支持渐进升级 |
| 格式版本 | 声明了版本常量但记录未使用 | 行内 data format version + SQL 增量迁移 |
| 校验 | 内嵌 key 比对，无内容 checksum | 有 checksum 列但读取路径未验证 |
| 写入 | section 引用归零后排队，单记录写 | 内存合并后 upsert；部分辅表支持批事务 |
| 失效 | 子盒变化向上传播，重启后主要靠保存的数据 | 持久化 parent/children/regenerate 标志，可恢复轮询 |
| 背压 | 保存队列深度、生产者内联消费、导入限流 | 有界 chunk 队列、延迟合并、传播任务上限 |

### Voxy 值得借鉴的部分

- `StorageBackend` 将存储引擎与 section 序列化分离，压缩、缓存和分片通过适配器组合。
- 同一 section 同时最多一个保存排队项；处理开始时清除排队标志，写入期间的新修改可以再次入队。
- 只有引用归零且已保存的 section 才进入 LRU，脏数据不能直接释放。
- 保存优先级高于导入和远景生成，防止生产端无限领先于落盘。

### Voxy 不应照搬的部分

- 记录缺少实际的格式版本、codec 和内容校验。
- 一次更新写多层记录但没有批事务或 per-key 写序，旧快照可能覆盖新快照。
- 只在卸载时保存，长期活跃的脏数据可能迟迟不落盘。
- 损坏数据直接删除，没有完整的重建来源和版本语义。

### DH 值得借鉴的部分

- 使用数值复合主键，支持点查、范围查询和失效扫描，不使用序列化字符串作为主键。
- 每条记录携带 `DataFormatVersion` 和 `CompressionMode`，旧数据可以逐条读取和渐进重写。
- schema 通过只执行一次的增量脚本迁移，版本表记录脚本名。
- `ApplyToParent`、`ApplyToChildren` 和 `Regenerate` 是持久化工作状态，崩溃后仍能继续传播。
- 原始 chunk hash 与派生 LOD 分开提交，顺序上宁可重复生成，也不漏掉更新。
- WAL + `synchronous=NORMAL` 面向游戏运行时的频繁小写入；region 级批量写仍应使用显式事务。

### DH 不应照搬的部分

- checksum 写入后不校验。MacroMC 应在读取路径真正验证内容 hash。
- 每线程一条连接扩大了连接和 writer 管理范围。MacroMC 应集中固定 writer，避免 worker 各自写库。
- 主 LOD 表单条 autocommit upsert 不适合 region 批处理。
- 时间戳不能代替逻辑 revision。
- LOD 可删除重建的策略不能直接用于原始 truth。

## LOD 实现对比

| 项目 | Voxy | Distant Horizons |
| --- | --- | --- |
| 层级结构 | 5 层各向同性八叉树 | 多层四叉 section 树 |
| 节点数据 | 每节点 32³ 体素，体素边长为 2^L | 每 section 64×64 列，每列多个垂直 run |
| 降采样 | 8 个子体素先比较 block state opacity，再按 +Y/+Z/+X 角点顺序选择 | 2×2 列逐 Y 切片合并，材质多数投票，空气不计票 |
| 网格 | 从当前层体素即时提取，所有层共用算法 | full data 转 render data，再生成 quad |
| 颜色 | 胜出的 block state 查烘焙模型颜色 | 转为 render data 时烘焙颜色 |
| 切换 | 父网格保留到已存在的子网格全部就绪，整批发布 | 子节点不全时渲染父节点 |
| 缺失数据 | 保留父级或临时下钻 | 父级向下填充，低优先级数据不能覆盖真实生成 |
| 接缝 | 同级读取邻居边界，未专门解决跨层接缝 | 持久化邻接边界用于几何和水面 |
| RT | 无 | 本文不涉及 |

## Voxy 对 MacroMC 的主要启发

### 保留体素中间表示

Voxy 的每一级 LOD 仍然是体素，面提取只发生在渲染之前。这样同一层数据可以服务于网格重建、邻面剔除和后续更新。

MacroMC 的 LFC 也应持久化简化后的 LOD block／体素数据，而不是只保存已经提面的 mesh。可见面集合丢失了内部占用信息，无法可靠地继续合并，也不足以统一支持 RT。

### 简化规则必须确定且保留结构

Voxy 的 `common/world/other/Mipper.java` 的 `mip` 只在非空气的子体素里比较，取 `(getBlockStateOpacity << 4) | xyz` 的最大值，八个全是空气才得空气；位序是 +X 最高、其次 +Y、再次 +Z。MacroMC 的角点顺序不同，是 +Y、+Z、+X，因此普通 opaque 地形会保留上层地表方块，避免内部石材因位置而取代草顶。两者都不统计 26 邻域占用数，也不做材质多数投票。

MacroMC 可以从以下基线开始实验：

- 全空才生成空气，避免薄结构被多数空气吞掉。
- 当前 opaque 合并的角点顺序是 +Y、+Z、+X，与 Voxy 不同（见上）。2026-12-05 接入了真实的 opacity：`BlockDefinition::lod_opacity`，数值照 Voxy 的 `Mapper.StateEntry`，取方块的挡光程度并把树叶按整格算（实心整格 15，水 1，栅栏 0）。折叠先比它，相同再比角点；空气不参与，所以只含栅栏的折叠保留栅栏。不能把透明方块的 ID 或颜色当作 opacity。
- 水、透明和特殊模型保留类别信息，不能只用颜色平均掩盖差异。
- 非对称 LFC 合并按实际子体素组执行，不照搬 Voxy 的各向同性 2×2×2。

这条规则已通过草顶／内部石材的单元测试，其他薄墙、树、洞穴入口、水面和山脊仍需视觉对照。

Voxy 的网格同样把非空父体素渲染为完整立方体，因此平面上表面会向上量化到粗体素边界，单级最大抬高一个粗体素。它没有额外的跨层缝合；同级网格会读取六邻居并在邻居更新后重新提面。MacroMC 生成服务也必须提供同级邻居数据，不能把未参与生成的邻居永久当成空气。

### 原子切换与父级驻留

Voxy 在子网格全部就绪前继续使用父网格，内部节点也保留自己的粗网格。源码中没有 LOD crossfade、dither 或距离滞回；平滑切换主要依赖原子发布、几何缓存和足够小的屏幕误差。MacroMC 已有的 current/pending generation 可以复用这一语义：

- 新 LOD 完整发布前继续显示旧表示。
- 父级保留到子级发布完成。
- 粗化时优先复用仍驻留的父级，避免重新加载。
- 光栅和 RT 在同一个发布点替换。

### 投影面积与请求预算

Voxy 使用投影面积决定是否展开，默认在节点约占 64 像素时停止细分，并按网格积压限制请求。MacroMC 的 CPU resolver 按节点水平 32 格的屏幕宽度提高细分距离，Raster／RT 默认目标分别为 128／256 像素，固定距离仍作为下限；该配置控制流送预算，不需要引入 GPU 节点树。

## DH 对 MacroMC 的主要启发

### 数据来源优先级

DH 用 generation step 决定同层覆盖顺序：真实生成数据可以替换低质量数据，下采样数据只填空缺。MacroMC 需要显式区分：

- `ChunkDerived`：由原始 chunk 简化得到，是正式 LFC。
- `ParentFallback`：由粗父级展开，仅用于覆盖尚未就绪的区域。
- `HeightfieldProvisional`：未来可能出现的快速远景，只等待正式 LFC 替换。
- `Empty`：没有可用数据。

正式 LFC 必须能替换所有临时来源。临时来源不能覆盖 revision 更新的正式 LFC。

### 逐级传播与持久化失效

DH 的跨层更新只走相邻层，失效标志保存在数据库中。MacroMC 可以采用相同的约束：

- 原始 chunk revision 变化只标直接影响区和父级 dirty。
- 每一级完成合并后再触发上一级。
- dirty 状态落盘，重启后继续处理。
- 不以 wall-clock 时间判断新旧，使用逻辑 revision 和来源指纹。

### 柱状 run 是后续优化选项

DH 的垂直 run 对普通地形紧凑，但多数投票和遮挡剔除都是不可逆操作。它适合作为远地形的派生编码，不适合作为 MacroMC 的通用 truth。

第一版 LFC 继续保留三维占用，以兼容洞穴、悬空建筑和 RT。未来若远地形成本成为瓶颈，可以为纯地形增加柱状编码；它仍是 chunk-derived LOD 的一种编码，不改变 truth 来源。

### 邻接边界与颜色分层

DH 通过邻接边界数据解决同级几何和水面接缝。MacroMC 可以先读取邻居边界切片，避免引入四份持久化冗余。

DH 在 render data 阶段才烘焙颜色。MacroMC 同样应让 archive 保存方块／材质身份，代表色和 atlas 信息在 LOD bake 或渲染转换时生成，并通过 registry/atlas 版本控制失效。

## 建议的 ChunkArchive contract

### 上层服务

`ChunkArchive` 面向 gameplay 和 LOD worker 提供异步 artifact 操作，不暴露 SQL、文件路径或数据库连接：

```text
RequestExactLoad / RequestExactSave
RequestLodLoad / RequestLodSaveBatch
MarkSourceDirty / QueryDirtyWork
Advance（在约定的控制线程收割 completion）
Flush / Close
```

- 调用方通过 request id、key 和 generation 关联结果，worker 不阻塞等待 future。
- 保存请求持有 payload 所有权或引用直到完成。
- 同 key 写入有明确顺序；写入期间出现新 revision 时必须再次保存。
- `NotFound`、`VersionMismatch`、`Corrupt`、`Cancelled` 和 `IoError` 必须区分。
- 派生数据 miss 可以重建；原始 truth 的错误不能转换为空 chunk。

### 记录元数据

原始 chunk 至少包含：

- 世界身份、chunk coord、逻辑 revision。
- generator identity、registry identity。
- format version、codec、payload length、内容 checksum。
- 后续可扩展的游戏状态段。

LOD 至少包含：

- LOD key、覆盖范围和来源类型。
- source revision／dependency fingerprint。
- generator 与 simplifier 版本。
- format version、codec、checksum。
- dirty／propagation 状态。

### 后端与线程

- 第一版采用 SQLite，表使用数值复合键；exact 与 LOD 使用不同表和失效策略。
- region 批写使用单事务，索引记录 schema 版本。
- 固定 archive writer 负责事务，worker 只做生成、序列化和压缩。
- SQLite 连接遵守线程归属，不经过当前错误语义不足的单线程 FIO。
- region shard 对上层只是逻辑分区，首版可以一个 shard 对应一个 SQLite 文件。
- 后端替换点位于 artifact 读写和批事务层，而不是把上层简化成无边际语义的 `get/set`。

## 推荐实施顺序

1. 定义 `ChunkArchive`、revision、来源优先级和错误语义。
2. 实现原始 chunk codec、SQLite schema、WAL、批事务和 smoke 测试。
3. 实现 region 批处理：读取／生成原始 chunk → 简化体素 → 合并 LOD → 批量保存 → 发布 → 释放原始数据。
4. 用单级 LFC 验证 archive miss、重建、旧 generation 拒绝和父级 fallback。
5. 再扩展多级传播、host cache、持久化 dirty work 和完整的 64km 流送。

## 未验证项

- 没有运行 Voxy 或 DH，因此本文不包含它们的实测性能或视觉结论。
- SQLite 在 MacroMC 目标数据量下的吞吐、文件大小和 shard 粒度需要实测。
- 代表体素规则、柱状编码和非对称合并需要 MacroMC 自己的视觉与内存对照。
- 参考源码的版本、压缩和迁移设计只作为 contract 参考，不能直接证明适合本项目的数据规模。

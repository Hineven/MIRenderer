# GigaVoxel 半透明材质处理

> 2026-12-06：材质分类改为 opaque、masked、translucent（反射型和非反射型），见 [TRANSLUCENT_PIPELINE_PLAN.md](TRANSLUCENT_PIPELINE_PLAN.md) 第 1 节。本文第 1、2 节把树叶、玻璃、水放在同一个 semi-transparent 类里，是旧的划分。第 5.1 节的排序通道有了新的建议，在同一份文档的第 5 节。

## 1. 核心设计原则

**三个分离 + LFC 简化：**
- **Mesh 分离**：每个 chunk 同时维护 opaque mesh 和 semi-transparent mesh，独立生成、独立更新
- **BLAS 分离**：opaque BLAS 和 semi-transparent BLAS 独立，opaque 可开启 kOpaque flag 优化 tracing
- **渲染分离**：VC/TFC 的 opaque 走 visibility buffer 路径，semi-transparent 走 sorting + forward 路径
- **RTGI 分离**：只有 VC 的 BLAS 包含 semi-transparent 几何，TFC/LFC 完全忽略
- **LFC 简化**：所有 semi-transparent 一律当作 opaque 渲染，水面反射通过特殊材质近似

---

## 2. Semi-Transparent 包含哪些 Block

不只是水面，还包括：
- **水面**：半透明，有折射/反射/吸收
- **树叶**：alpha cutoff（镂空纹理），属于 semi-opaque
- **玻璃**：半透明
- **冰**：半透明
- **其他**：任何非完全 opaque 的 block type

这些统一归入 "semi-transparent" 类别，共享同一套 mesh/BLAS/rendering 管线。

---

## 3. 水面/Semi-Transparent Mesh 的 LOD 维护

| LOD | Semi-Transparent Mesh 策略 | 邻居依赖 |
|-----|---------------|----------|
| VC | Greedy meshing（同类只与同类合并），完整几何 | 有（跨 chunk 合并） |
| TFC | Baked mesh，简化几何 | 有 |
| LFC0~4 | **不单独维护**，含水/semi-transparent 的 LOD block 当作普通 opaque 色块渲染 | 无额外 |

**关键点**：
- Opaque mesh 烘焙时 **完全忽略 semi-transparent blocks**（视为空气）
- Semi-transparent mesh 烘焙时 **只处理 semi-transparent blocks**
- LFC 不区分 semi-transparent：水 LOD block 就是一个蓝色的 opaque cube

---

## 5. 光栅渲染

### 5.1 VC / TFC Semi-Transparent 渲染

标准透明渲染流程：

1. **收集**：从 visible chunk list 中筛选出含 semi-transparent mesh 的 chunks
2. **排序**：
   - 第一级：per-subchunk 排序（按 subchunk center 到相机的距离，back-to-front）
   - 第二级：subchunk 内部 per-surface 排序（按 surface center 深度）
3. **渲染**：用独立的 semi-transparent pipeline 做 forward rendering
   - 不写 depth buffer（保留 opaque 的 depth）
   - 做 depth test（被 opaque 遮挡的不渲染）
   - 写入独立的 transparent color target（blend）

> **排序说明**：Per-subchunk 作为第一级粒度，平衡了精度和开销。
> Subchunk 内部的 per-surface 排序可以简化为按面朝向分组（背向相机的先渲染）。
> 对于精确的 per-pixel 排序（如多层水面重叠），可以用 depth peeling 但开销较大，初期可以不做。

### 5.2 LFC Semi-Transparent 渲染——不做特殊处理

**LFC 所有 semi-transparent blocks 一律当作 opaque 渲染。**

- 水面 LOD block = 蓝色 opaque cube，走普通 SW raster
- 树叶 LOD block = 绿色 opaque cube，走普通 SW raster
- 不需要 sorting，不需要 forward pass，不需要 alpha blend

**水面反射的特殊处理**：
- LFC 水面 LOD block 使用特殊材质：高反射率 + 蓝色基色
- 在 RTGI 阶段，射线 hit 水面 LOD block 时返回类似反射的颜色（而不是真实水面折射）
- 视觉效果：远处水面看起来像“闪亮的蓝色平面”，足够近似

> 这个简化的收益巨大：LFC 不需要任何透明渲染基础设施，
> 而水面反射通过材质属性（而非真实折射）近似，开销几乎为零。

---

## 4. BLAS 策略：Opaque + Semi-Transparent 分离

每个 VC chunk 维护两个 BLAS：

| BLAS | 内容 | 光追 Flag | 说明 |
|------|------|----------|------|
| **Opaque BLAS** | 完全不透明的几何 | `kOpaque`（无 any-hit shader） | 硬件优化 tracing，更快 |
| **Semi-Transparent BLAS** | 水面 + 树叶 + 玻璃 + 冰等 | 无 opaque flag（需 any-hit） | 支持 alpha test / 半透明 |

**为什么分离？**
- `kOpaque` flag 让光追硬件跳过 any-hit shader，tracing 性能显著提升
- 如果把 semi-transparent 几何混入 opaque BLAS，整个 BLAS 都无法启用该优化
- 树叶的 alpha cutoff 需要 any-hit shader 做 discard，也会拖慢 tracing

**TFC 的 BLAS**：
- TFC 只有一个 BLAS（不含 semi-transparent 几何）
- TFC 的 semi-transparent blocks 在光栅中作为简化材质处理，不参与 RT

**LFC 的 BLAS**：
- LFC 只有一个 BLAS，所有 LOD block（包括水面）当作 opaque 处理
- 水面 LOD block 就是一个蓝色不透明 cube

**TLAS 中的 Instance 管理**：
- Opaque BLAS instance：mask 标记为 opaque
- Semi-transparent BLAS instance：mask 标记为 semi-transparent，仅在 VC 距离内存在
- 射线可以通过 mask 选择是否 query semi-transparent instances

### 4.2 射线交互

```
VC 范围内射线：
  命中 opaque BLAS → 标准 opaque 反射/漫反射
  命中 semi-transparent BLAS:
    水面 → 反射射线 + 折射射线 + Beer's law 吸收
    树叶 → alpha test，discard 则继续追踪
    玻璃/冰 → 半透明折射

TFC/LFC 范围内射线：
  只命中 opaque BLAS（无 semi-transparent BLAS）
  水面 LOD block 当普通不透明蓝色表面 → 射线返回蓝色
  视觉上近似正确（远处水面就是蓝色反光）
```

---

## 6. 管线集成

### 修改后的管线流程

```
Phase 3A: HW Raster VC+TFC (opaque only) — graphics, 写 visibility + depth
Phase 3B: SW Raster LFC (all opaque, 包括水面/树叶当 opaque) — compute, 读 HW depth
Phase 3C: HW Raster VC+TFC (semi-transparent, sorted forward) — graphics, 独立 color target

Phase 4: Visibility Resolve + Composite
  1. Opaque visibility → G-Buffer
  2. 叠加 semi-transparent color target → 最终 G-Buffer
```

### 执行顺序

```
Phase 3A (VC+TFC opaque)
  ↓
Phase 3B (LFC all opaque, 含 semi-transparent 当 opaque)
  ↓
Phase 3C (VC+TFC semi-transparent, sorted forward)
  ↓
Phase 4 (Resolve + Composite)
```

> 注意：HW 先于 SW（3A→3B），二者共享 G_depth_，SW 用 HW depth 做剔除。
> LFC 没有单独的 transparent pass。所有 semi-transparent 在 Phase 3B 已当 opaque 处理。
> semi-transparent 完全不碰 visibility buffer——visibility 是 opaque-only。
> 详见 `gigavoxel_visibility_buffer.md` §5。

---

## 7. 水面在各 LOD 的视觉表现

| LOD | 水面视觉 | 质量 |
|-----|---------|------|
| VC | 完整水面：波动、折射、反射、半透明 | 最高 |
| TFC | 简化水面：半透明蓝色，简单光照 | 中等 |
| LFC0~4 | 蓝色 opaque cube + 高反射材质 | 最低（但远处足够近似） |

---

## 8. Semi-Transparent Mesh 更新触发条件

| 事件 | 影响 |
|------|------|
| 放置/移除水源、树叶等 block | 触发该 chunk 的 semi-transparent mesh rebake + semi-transparent BLAS rebuild（仅 VC） |
| 水源流动 | 触发 water mesh rebake |
| 邻居 chunk 加载完成 | 触发边界 mesh 修正 |
| LOD 转换 | semi-transparent mesh 随 LOD 转换（TFC 以上不再维护独立 mesh） |

---

## 9. 待决问题

### Q1: Semi-Transparent BLAS 独立于 Opaque BLAS ✅ 已决策

采用独立 BLAS：
- **Opaque BLAS**：开启 `kOpaque` flag，无 any-hit shader，tracing 更快
- **Semi-Transparent BLAS**：包含水面、树叶、玻璃等，需要 any-hit shader
- 水面变化只 rebuild semi-transparent BLAS，不影响 opaque BLAS
- TLAS instance 数增加（含 semi-transparent 的 chunk 多 1 个 instance），通过 mask 区分

### Q2: Semi-Transparent 排序策略 ✅ 已决策

采用分层排序：
- **第一级**：per-subchunk 排序（subchunk center 到相机距离，back-to-front）
- **第二级**：subchunk 内部按面朝向分组（背向相机的先渲染）
- **不做 per-pixel 排序**：初期不用 depth peeling，多层重叠的 artifact 可以接受

---

## 10. 当前实现：alpha mask 方块与有朝向方块（2026-11-27）

本节记录已经落地的部分，以及它和前文计划的差异。当前状态和未解决的问题记在 `applications/macromc/tasks/IMMEDIATE.md`。

### 10.1 方块类属性

`BlockDefinition`（`registry/block_def.h`）加了三个属性，决定一种方块在网格化和光栅里怎么处理：

| 属性 | 含义 | 橡木原木 | 橡树树叶 | 水 |
|------|------|---------|---------|-----|
| `alpha_mask` | 贴图带 alpha mask，alpha 低于 0.5 的像素被丢弃 | 否 | 是 | 否 |
| `mergeable` | 两个同类方块之间的面在网格化时剔除 | 否 | 是 | 否 |
| `axis_oriented` | 贴图由方块的朝向决定。朝向存在 state 的低两位（`BlockAxis`），端面用 `axis_end_texture`，侧面用 `axis_side_texture` | 是 | 否 | 否 |

`solid`、`transparent`、`face_solid[6]` 和 `face_render[6]` 的含义不变。

### 10.2 网格化

`GreedyMesher`（`meshing/greedy_mesher.h`）的构造参数 `GreedyMaskedBlockMode` 决定带 alpha mask 的方块怎么对待：

- `kCutout`（VC 和 TFC）：这类方块不遮挡相邻方块的面，含非 opaque 三角形的子块标为非 opaque。
- `kOpaque`（LFC，`LodMesher`）：这类方块按不透明方块处理，网格全是 opaque。

一个面是否被遮挡由 `HidesFace` 判断，条件有两条：前方的方块在这个面方向上是 `face_solid`；方块类 `mergeable` 且前方是同一种方块。两片相邻树叶之间的面因此被剔除，树冠的网格是一层带孔的壳。水不是 `mergeable`，两个水方块之间的面保留，这是加这些属性之前就有的行为。

TFC 保留非 opaque 渲染是 2026-11-26 定的，和第 4 节「TFC 的 semi-transparent blocks 在光栅中作为简化材质处理」不同。

### 10.3 光栅

`Renderer::Render_PrepareGigaVoxel` 把每帧的 draw 指令按子块的 `opaque` 标志排成两组，`Render_DrawGigaVoxelVC`（`mi/renderer/renderer/r_giga_voxel.cpp`）用两个管线各发一次 `DrawIndexedIndirect`：

| 组 | 管线 | 像素着色器 | 背面剔除 |
|----|------|-----------|---------|
| opaque 子块 | `DrawGigaVoxelVCShader` | 写 visibility payload | 开 |
| 含非 opaque 三角形的子块 | `DrawGigaVoxelMaskedShader` | 按 f16 量化的重心坐标取图集纹素，alpha 低于 0.5 的像素丢弃，其余写 payload | 关 |

两组都写 `G_visibility_` 和 `G_depth_`，visibility payload 的布局没有变。第二组关闭背面剔除的原因在 10.2 的合并规则：树冠的孔洞里看到的是远处树叶的背面，剔除背面后那里露出天空。`DecodeVisibility` 写 G-buffer 时把背向视线的法线翻过来，背面的着色不需要另外处理。

### 10.4 和计划的差异

- **Mesh 没有分离。** 一个 chunk 只有一份网格，opaque 与否是子块级的标志（`GigaVoxelSubchunkMetadata::opaque`）。BLAS 沿用同一个标志，按子块给 geometry 设 `kOpaque`，没有第二个 BLAS。
- **子块粒度有代价。** 混合子块（既有 opaque 又有非 opaque 三角形）里的 opaque 三角形也不剔除背面，并且走带图集采样的像素着色器。
- **三角形粒度的拆分是候选方案，没有实施。** 做法是把子块的索引段排成前 opaque、后非 opaque，混合子块出两条 draw 指令。约束是 `SV_PrimitiveID` 从本次 draw 的起点计数，而 payload 和解码把它当作子块内的序号，现在成立是因为每条 draw 恰好画满一个子块；只画一段时每条 draw 要带一个起始三角形的偏移，每条 draw 的头部是 uint4，第 4 个分量空着。
- **半透明混合没有做。** 第 5.1 节的排序和 forward pass 都还没有，水走第二组管线，按不透明写入。关闭背面剔除后，水面从下面也能看到。
- **占位内容。** `MacroTerrainWorldgen::GenerateOriginTree` 在世界原点的地面上生成一棵橡树。

### 10.5 方块类 `BlockClass` 与三角形分段（2026-12-04）

- `registry/types.h` 的 `BlockClass` 枚举现在有 `kOpaque`、`kMaskedSolid`、`kLiquid` 三个值，每种方块在 `BlockDefinition::block_class` 里声明一个。它同时决定三件事：meshing 把这个方块的面归到哪一段，它是否阻挡移动，哪些射线查询能碰到它。阻挡移动的类排在前面，`kSolidBlockClassMask` 是它们的集合，`BlocksMovement(cls)` 判断单个类。以后加草丛这类既不阻挡移动也不是液体的方块，加一个枚举值并声明即可。
- 当前的声明：石头等默认是 `kOpaque`，橡树树叶是 `kMaskedSolid`，水是 `kLiquid`。
- meshing：`VoxelMesh` 的三角形按类分段，顺序同枚举。`triangle_class_counts[kCount]` 是每类的三角形数，`GetTriangleCount(cls)` 和 `GetFirstTriangle(cls)` 给出一段的范围。`GreedyMesher` 在子块和整块两条路径的末尾做一次计数排序（`GroupTrianglesByClass`），`indices` 和 `triangle_materials` 一起重排，仍然平行。`opaque` 标志的含义不变，现在由计数推出：masked solid 和 liquid 的数量都是 0。`kOpaque` 模式（LFC）下树叶归入 `kOpaque` 段，水仍是 `kLiquid`。
- 光栅不受影响，draw 仍按子块的 `opaque` 标志分组。10.4 里「三角形粒度的拆分」需要的索引段排序已经就位；真要拆 draw，还要处理那里说的 `SV_PrimitiveID` 偏移。
- 物理是分段的第一个消费者（`applications/macromc/physics/`）：每个子块、每个有三角形的类建一个 Jolt `MeshShape`。阻挡移动的类放在一棵广相树里，其余的类共用另一棵，只有点名这些类的射线查询才访问它。水因此照常渲染，也参与点名液体的查询，但不进默认的拾取。

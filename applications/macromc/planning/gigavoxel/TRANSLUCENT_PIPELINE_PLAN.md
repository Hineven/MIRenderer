# 半透明管线：材质分类、设计与参考调研

本文给 macromc 的方块材质定一套分类，记录在此基础上定下的 translucent 管线设计（第 2、3 节），并整理 Unreal Engine（下称 UE）和 Minecraft（下称 MC）渲染水和半透明物体的做法（第 7、8 节）。第 2 节的决定和第 5 节的第 1、2 步已经写进代码，2026-12-07 构建通过并在 app 里跑通，状态记在第 11 节。文中的「现在」指 2026-12-06 的 `k3-dev`。

资料有三类，正文里分别标注：

* UE 官方文档，读过的页面列在第 10 节。文档站正在迁移，个别旧链接会跳到首页。
* MC 26.4-snapshot-6 的反编译源码（本机 `F:\temp\mc264_src`，只读）和 26.3 快照 2 的更新说明。
* 二手资料，包括搜索摘要和论坛帖，标「未核对」。

贴图 alpha 的数字是读 26.4 的贴图量出来的（PIL，逐纹素统计）。第 4 节里关于现有代码的陈述都对着代码核过。

## 1. 材质分类

### 1.1 判据

一个方块归入哪一类，按顺序回答三个问题：

1. 表面在每个像素上是不是完全覆盖。是的是 opaque。
2. 不是完全覆盖的表面，覆盖是不是二值的：贴图 alpha 过了阈值就完全不透明，否则不存在。是的是 masked。
3. 剩下的是 translucent，表面后面的东西在同一个像素里可见。表面自己要不要接受场景光照，要不要改变看到的是背后哪一点，两个都要的是反射型，两个都不要的是非反射型。

`BlockClass`（`applications/macromc/registry/include/registry/types.h`）是这个划分在代码里的落点。它同时决定三件事：子块网格里三角形的分段、方块挡不挡移动（`kSolidBlockClassMask`）、拾取射线能不能到达。现有的值是 `kOpaque`、`kMaskedSolid`、`kTranslucentSolid`、`kLiquid`。

### 1.2 四个类别

| | opaque | masked | translucent，反射型 | translucent，非反射型 |
|---|---|---|---|---|
| 例子 | 石头、泥土 | 树叶 | 水、岩浆 | 染色玻璃、冰 |
| `BlockClass` | `kOpaque` | `kMaskedSolid` | `kLiquid` | `kTranslucentSolid`（新增） |
| 像素上的覆盖 | 完全 | 二值 | 分数 | 分数 |
| 写深度 | G-buffer pass 里写 | G-buffer pass 里写 | 写进 `L_depth` | 不写；读 `B_depth` 测试，读 `L_depth` 分类 |
| 表面自身 | 完整的延迟光照 | 同 opaque，双面 | 镜面高光、阴影、反射，走液体层 | 初版用贴图颜色乘简单明暗；SSR 后续按实机结果决定 |
| 背后的辐射 | 不需要 | 孔洞处露出 opaque 的结果 | 偏移后取，按水里的路程衰减 | 原地取 |
| 挡移动 | 是 | 是 | 否 | 是 |

各类的说明：

* **opaque**。邻居相贴的面剔除。太阳阴影、GI 和镜面反射都是现有的路径。
* **masked**。着色和 opaque 走同一个延迟光照，差别只在覆盖。被丢弃的像素后面要露出邻居的面，所以它不剔除邻居的面，并且是双面的。橡树叶贴图的 alpha 是 255（67.2%）和 0（32.8%），覆盖是严格二值的。
* **translucent，反射型**。背后的辐射到眼睛之前经过三件事：折射，看到的那一点偏移了；介质吸收，偏移的路程越长衰减越多；表面反射，入射角越大越强。表面自己也在场景里，要接受太阳阴影，要反射周围的环境。它只有一个深度层，每个像素只处理最前面的一层。
* **translucent，非反射型**。表面把自己的颜色和背后的颜色按 alpha 混合，背后的那一点不偏移。表面不做场景光照。

普通玻璃的贴图 alpha 只有 255（25.4%）和 0（74.6%）两种，按判据它是 masked。MC 把它放进半透明层靠的是贴图上的 `force_translucent` 标记。

### 1.3 合成公式

记一个像素背后已经合成的辐射为 `L_bg`。

非反射型的一层：`L_out = a · C + (1 − a) · L_bg`。`a` 是贴图 alpha，`C` 是贴图颜色乘染色和一个简单的明暗项。黑色染色玻璃的 `a` 是 102/255 和 163/255（0.40 和 0.64），冰是 190/255（0.745）。多层的结果和层的先后有关，因为 `C` 项不等于零。

反射型的一层：`L_out = F · L_refl + (1 − F) · [exp(−σ_a · d) · L_bg(p') + L_scat]`。

* `F` 是菲涅耳项，水在垂直入射时约 0.02。
* `L_refl` 是表面的镜面反射。
* `p'` 是折射后落到的位置，`d` 是视线在水里的那段路程，`σ_a` 是吸收系数。
* `L_scat` 是水体散射回来的光。

### 1.4 类别之间的规则

* 非反射型按它和水面的前后分两组。比水面近的在最终合成时叠在最上面。比水面远的先并进水背后的辐射，再被水的折射和吸收处理。
* 反射型取背后的辐射时，不读别的反射型表面。
* 面剔除：opaque 遮住邻居的任何一面。其余三类不遮邻居的面，设了 `mergeable` 的方块和同类相贴时合并。

## 2. 决定（2026-12-06）

1. 非反射型加进 `BlockClass`。岩浆也是液体，走液体的渲染，现在不做。
2. 液体表面单独一层缓冲，不写进主 G-buffer。
3. 非反射型使用 renderer 公共的逐帧 primitive 管线。各 renderable 把可见 translucent 三角形的 render-space 顶点、UV、材质和深度写进公共 buffer，renderer 对深度键和 primitive indirection 做全局排序，再由公共 forward uber shader 拉取顶点、统一着色并混合。
4. 保留 B、L 两个几何层。T 不做独立 G-buffer，只保留逐帧 primitive records 和 `T_under`、`T_front` 两个预乘颜色目标。片元对 `B_depth` 做只读深度测试，再按 `L_depth` 判断写入水下还是水前目标。
5. TLAS 忽略 liquid 和 transparent。屏幕空间追踪先只考虑水，T 的 SSR 按实机结果再决定。
6. B 和 L 各做一次 TAA。T 初版不做独立 TAA，也不做 SSR。
7. 液体和 binary 做深度测试。binary 先画，然后 `L_depth` 从 `B_depth` 拷贝一份，液体对着它做深度测试。
8. translucent 方块不做 greedy 合并，保留每个小 quad，缩小三角形中心排序的误差。同种方块的内部共面剔除保留。LFC 的 translucent 仍按 opaque 处理。

一条原则：不要为了节约而节约。一次拷贝相对于在片元着色器里增加大量复杂度，是可以接受的。设计里凡是可以用一次拷贝或一个独立的 pass 换掉着色器里的分支和手工比较的地方，都换。

### 补充（2026-12-07）

1. 海平面从 500 改成 512。海面要落在 2 的幂上，LFC 格子的边界才都对齐海面，LFC 和 TFC、VC 的接缝处海面不会起伏。存档要删掉重新生成。
2. 先交付水，用最简单的画法验证管线：不带反射和折射，颜色是贴图颜色乘 alpha，叠在 binary 的结果上。通过之后再加水的高级光照，届时再设计着色算法。方向是屏幕坐标偏移的折射近似，加一条混合追踪的反射，取不到数据或没有正确近似的地方用 blue noise 抖动过渡。
3. LFC 里的水按不透明处理。光栅和 BLAS 都是不透明的，光追不走 any-hit 的随机透明。
4. 液体的光栅 pass 全屏派发。之后的着色 pass 要做 tile 分类和早退，第一步不做，每一步的结果确认之后再逐项加。
5. 水下的光照这一期不处理，照没有水来渲染。
6. 白色染色玻璃放到第 3 步再加。

海平面改值时带上了一处含义修正。`water_level` 现在是水面的高度，格子中心不高于它的格子是水。它原来的含义是最高的一个水格，照那个含义把海平面设成 512，水面会落在 513。

## 3. 详细设计

### 3.1 两个几何层和逐帧半透明数据

| 层 | 内容 | 深度 | 其他缓冲 |
|---|---|---|---|
| B，binary | opaque 和 masked | `G_depth_`（下称 `B_depth`） | 现有的 G-buffer |
| L，liquid | 液体表面，每像素最前面的一层 | `L_depth` | `L_normal`、`L_motion` |
| T，transparent | 逐帧排序的 translucent 三角形 | 不写深度；读 `B_depth` 测试，读 `L_depth` 分类 | 公共 primitive records、`T_under`、`T_front` |

深度：

* `L_depth` 先用 `Helpers::CopyTexture` 从 `B_depth` 拷贝，再画液体，带深度测试并写深度。画完后它是两层里较近的那一个。被 binary 遮住的水面在光栅阶段丢掉。
* T 不做深度预 pass，也不复制一份 `T_depth`。forward 片元对 `B_depth` 做只读深度测试；通过后再和 `L_depth` 比较，分别写入 `T_under` 和 `T_front`。

L 的缓冲由光栅直接写，没有 visibility buffer 和解码这一步。运动向量在像素着色器里算，算法和 `DecodeVisibility` 里的相同。T 的顶点在 emit compute 中变换到 render space，初版不保存透明层运动向量。

### 3.2 一帧的顺序

1. 太阳阴影贴图。只画 opaque 和 masked。
2. B 的 G-buffer。静态网格，GigaVoxel 的 opaque 和 masked。和现在一样。
3. L 的 G-buffer。拷贝深度，画 `kLiquid` 类。
4. T 的 emit、全局排序和 forward 光栅。各 renderable 产出 translucent primitives，renderer 排序后写入 `T_under` 和 `T_front`。
5. B 的光照。解码、HiZ、直接光、太阳阴影、间接光、`Render_LightingComposition`。和现在一样。
6. B 的 TAA。就是现在的 `TAA_Main`。
7. L 的光照和合成（3.3）。水下背景先并入 `T_under`，再参与折射和吸收，液体层做自己的 TAA。
8. T 的前层合成。把 `T_front` 按预乘 over 合成到液体之后的 HDR 结果上。
9. 后处理、色调映射和输出。

### 3.3 液体层的光照和合成

只处理有水面的像素。

* 太阳高光并入反射的环境 miss。镜面射线的方向落入太阳盘时加入太阳辐射，射线追踪已经提供遮挡，不再单列水面 light march 或直接光 pass。均匀太阳盘的 radiance 取 `irradiance / 立体角`，最后由现有 Fresnel 权重合成。
* 反射沿用当前硬件可见性追踪和三层命中解析。液体路径补上所见发光表面的 emission；共享历史和直接光解析仍保持 glossy 需要的 emission-excluded 契约，避免和 glossy 的直接光重复计数。
* 合成公式是 1.3 节的那一条，其中 `L_bg(p') = T_under(p').rgb + (1 − T_under(p').a) · B(p')`。`p'` 由屏幕空间的偏移得到（UE 的做法），偏移量随水的厚度衰减。空气透视按水面的距离加在反射项和散射项上。透过项里已经按水底的距离加过一次。
* 输出 RGBA。RGB 是水面的颜色，A 是覆盖。TAA 之后参与最终合成。

### 3.4 逐帧 primitive 收集、排序和混合

* GigaVoxel 的 translucent draw ranges 不再直接光栅化。emit compute 的一个 wave 连续处理 16 个 subchunk ranges，lane 在每个 range 内按 wave size 遍历三角形，把 render-space 顶点、UV、材质/纹理信息和排序深度写进 renderer 的逐帧公共 buffer。其他 renderable 也按同一 record 契约产出，主 geometry heap 和 chunk 原始索引不变。
* 排序输入是 `depth key + primitive indirection`，不随排序搬运整份顶点记录。复用 `DeviceRadixSort`，先按当前命令布局生成的稳定序号排序，再按深度做第二轮稳定排序，由远到近绘制。原子追加得到的 record 槽位只负责存储，不能决定写入顺序或相等深度的次序。
* 公共 forward uber shader 按排序后的 indirection 取 primitive。VS 用 `vertex_id / 3` 定位三角形、`vertex_id % 3` 取角点，PS 用法线、UV 和 bindless 材质统一着色。GigaVoxel 在 emit 时把图集 tile 和 UV 转成公共材质表示。
* 片元输出 `(C·a, a)`，RGB 和 alpha 都用 `One / OneMinusSrcAlpha`。对 `B_depth` 做只读深度测试，按 `L_depth` 把片元写入 `T_under` 或 `T_front`，两个目标都清成零。水下背景为 `T_under.rgb + (1−T_under.a)·B`，最终前层为 `T_front.rgb + (1−T_front.a)·C_liquid`。
* translucent 不做 greedy 合并，保留小 quad；同种方块的内部共面剔除不变。三角形中心排序仍不能解决所有相交面和循环遮挡，这是本方案的已知边界。

容量和反馈：

* 公共 buffer 从初始容量开始。producer 原子递增 `requested_count`；只有返回的旧值小于容量时才写 record、key 和 indirection。溢出时继续计数但不写内存，`draw_count = min(requested_count, capacity)` 供排序和绘制使用，另记录 `overflow_count`。
* renderer 核心层设置统一的非阻塞 readback 阶段，把这类计数器和现有 HiZ 深度边界放进同一套延迟槽。第 n 帧消费 n-2 帧的三槽循环结果，在当前帧的 RDG 里排入下载，完成性沿用应用推进帧时对既有 FrameEnd sync point 的等待。槽位记录来源帧号，不增加独立 fence 或等待。
* 下一帧按已完成的 `requested_count` 扩容。增长留余量并取整，旧逐帧 buffer 由 RDG 生命周期自然退役，不需要复制内容。连续多帧低使用后才收缩，避免在阈值附近反复分配。
* 溢出期间允许一部分 translucent 暂时缺失，导出 requested、written 和 overflow 计数并限频记录日志。这个近似只用于视觉内容，排序和绘制绝不能按溢出后的 requested_count 越界读取。

### 3.5 T 的前层着色

初版只做公共材质着色，不做 T 的 SSR。需要反射时，公共 forward shader 已经有 render-space 位置、法线、UV 和材质，可以在同一管线里增加，不另建 GigaVoxel 专用着色路径。

### 3.6 最终合成

水下背景先合成 `B'_under(p) = T_under(p).rgb + (1−T_under(p).a)·B(p)`，再交给液体折射和吸收。液体合成得到 `C_liquid` 后，前层按 `C = T_front.rgb + (1−T_front.a)·C_liquid` 叠到 HDR 结果上。这里所有输入都是当前帧样本，最终 TAA 在完整合成之后运行。

### 3.7 TAA

`TAA_Main` 对完整合成结果只跑一次。`L_depth` 和 `L_motion_vector` 在没有液体时从 binary G-buffer 拷贝，在液体覆盖处保存水面自己的深度和运动，因此统一使用这组 front-layer 输入。液体或半透明覆盖天空时，合成 pass 把 alpha 表面标记保留下来，避免这些像素误入天空直通路径。

T 不做独立 TAA，也没有独立透明 depth/motion。`T_under` 和 `T_front` 的累计 alpha 作为 reactive mask 降低历史权重；折射背景和透明贡献的运动误差由这个近似控制。后续如有需要，再补透明层运动向量，不恢复分层辐射历史。

### 3.8 射线和屏幕空间追踪

* BLAS 里每个子块是一个 geometry，范围是子块全部的三角形（`mi_giga_voxel.cpp` 的 `BuildDirtyChunkBLAS_Async`）。三角形按类排成 `kOpaque`、`kMaskedSolid`、`kTranslucentSolid`、`kLiquid`，binary 的两类是前缀。每个子块只把前缀放进 BLAS，前缀为空的子块不放，整个区块的前缀都为空时这个区块不进 TLAS。GI 射线、阴影射线和镜面射线都穿过水和玻璃。
* 光追命中解码按 geometry 的下标取子块元数据（`GigaVoxelResources.hlsl`）。所以子块元数据列表把有前缀的子块排在前面，前 `k` 项对应 BLAS 的 `k` 个 geometry，解码不用改。
* 现在的屏幕空间追踪只有直接光和太阳阴影的可见性射线（`ScreenSpaceRayTracing.hlsl`）。它们继续用 `G_depth_` 和它的 HiZ，和 TLAS 忽略两类半透明一致。
* 镜面射线看不到水和玻璃，这两样在别的表面上的反射现在只有屏幕历史一路。

### 3.9 数据

* `BlockClass` 加 `kTranslucentSolid`，排在 `kMaskedSolid` 之后、`kLiquid` 之前，计入 `kSolidBlockClassMask`。挡移动的类保持在前。
* 子块元数据多出每一类的三角形数（`GigaVoxelSubchunkTriangleGroups`），opaque 之后的类各一个数。绘制命令按「子块 × 绘制组」建（`GigaVoxelDrawGroup`：opaque、masked、translucent、liquid），索引范围是子块里这一组的段。绑定行的第三个字打包两项，低 4 位是子块在元数据列表里的下标，其余位是这一组的第一个三角形（`PackGigaVoxelDrawRangeBinding`）。片元着色器里的 `SV_PrimitiveID` 从段的起点数，编码进可见性负载之前加上段在子块里的起点。
* 阴影贴图只画 opaque 和 masked 两条绘制组。
* LFC 的网格里四种都归为 `kOpaque`（`GreedyMesher::GetMeshClass`），`FlattenLFCMesh` 再把 LFC 节点的每个子块整个声明成不透明的。改动之前只有 masked 归过去，水留在 `kLiquid`，靠 alpha 测试画成不透明。translucent 不进入逐帧公共 primitive buffer。
* 水设 `mergeable`，两个水方块相贴的面剔除。translucent 同样保留同种方块的内部共面剔除，但 `MeshFaceDirection` 对 translucent 不再跨格子做 greedy 合并。
* renderer 的逐帧 primitive record 保存三个 render-space 顶点、三组 UV、材质/纹理信息和深度键。公共 buffer 只有容量和逐帧计数，没有跨帧几何所有权；原始 chunk 几何和材质表继续由主 geometry heap 管理。
* `BlockDefinition` 的 `transparent` 和 `alpha_mask` 现在是手填的。分类定下之后它们可以由类推出：`alpha_mask` 当且仅当 `kMaskedSolid`，`transparent` 当且仅当不是 `kOpaque`。

## 4. 与现有代码的对应

| 分类 | 现在 | 缺口 |
|---|---|---|
| opaque | `kOpaque`。`DrawGigaVoxelVCShader`，背面剔除。BLAS 带 `kOpaque`。 | 无 |
| masked | `kMaskedSolid`。`DrawGigaVoxelMaskedShader`，alpha 低于阈值丢弃，双面。阴影贴图里带同样的测试，光追在 any-hit 里测试。 | 无 |
| 反射型 | `kLiquid`，和 masked 走同一条管线，见下。 | 3.1 到 3.3 的全部 |
| 非反射型 | 没有这一类，注册表里没有玻璃和冰。 | `BlockClass` 的新值；3.4、3.5 |

水现在的样子：

* 水的贴图 alpha 整张是 180/255。它过 masked 管线的阈值，栅格里全不透明。
* 太阳阴影贴图的 masked 着色器（`SunShadow.hlsl` 的 `SunShadowGigaVoxelMaskedPS`）用同一个阈值，水投出完整的影子。
* 光追的可见性射线（`TraceVisibilityRays.hlsl`）在 any-hit 里按贴图 alpha 做随机透明，一条射线有七成停在水面。阴影射线和透射射线的着色器里有对应的 any-hit，这两处没有逐行读。
* `mergeable` 是 false，`face_solid` 全是 false，两个水方块相贴的面都画着。

其余相关的现状：

* 三角形已经按 `BlockClass` 在每个子块网格里排成连续段（`VoxelMesh::GetTriangleCount(cls)`、`GetFirstTriangle(cls)`）。绘制分组只按子块的 `opaque` 标志分两组（`mi/renderer/renderer/r_giga_voxel.cpp`），一条绘制命令的索引范围是整个子块。子块元数据是 `GigaVoxelChunkNonEmptySubchunkMetadata` 的四个 `uint32`，没有按类的信息。
* RHI 的图形管线有混合状态（`RHIColorAttachmentBlendDesc`）。开着混合的只有两个：`DrawToOutputShader` 和 `DrawForwardStaticMeshesShader`（`SrcAlpha`、`OneMinusSrcAlpha`，写 `overlay_`，深度用单独的 `forward_depth_`，在 TAA 和色调映射之后画）。`RendererView::AddForwardPass` 是给应用效果用的那一级，在这一段之后。
* 一帧的顺序：`Render_DrawShadowMap`，`Render_DrawDeferredStaticMeshes` 和 `Render_DrawGigaVoxelVC`，`Render_DecodeVisibility`，`Render_ComputeHiZBuffer`，直接光，间接光，云，`Render_LightingComposition`，`Render_DrawToOutput`（TAA 在它里面），然后是 overlay 的前向部分。
* G-buffer 是 `GeometryBufferData`（`r_geometry_buffer.h`）：深度、可见性、反照率、法线、几何法线、自发光、金属度和粗糙度、运动向量、渲染位置、标志、透射率。上一帧的副本在 `GeometryBufferPersistentData` 里。
* TAA 是 `TAA.hlsl` 的 `TAA_Main`。读当前辐射、上一帧辐射、`G_motion_vector_` 和 `G_depth_`。没有按深度拒绝历史，靠 YCoCg 下的范围夹紧。运动向量在 `DecodeVisibility` 里逐像素算。
* 物理层每个方块类一个 object layer，层号是类号。类掩码打包在用户数据的 3 位里，四类放得下。
* LFC 里所有方块按不透明立方体画。水的 `lod_opacity` 是 1，折叠时输给实心方块。

## 5. 实现步骤

每一步做完画面都是完整的。

1. **macromc 侧的分类和网格。** `BlockClass` 加值，LFC 模式下都归为 `kOpaque`，水的同类面剔除，注册普通玻璃。代码已写，见第 11 节。
2. **绘制通路和水的最简合成。** 按绘制组的命令和元数据，L 的 G-buffer pass，BLAS 只收前缀，阴影贴图不画两类半透明。水按贴图颜色乘 alpha 叠在 binary 的 TAA 结果上，带自己的 TAA。代码已写，见第 11 节。
3. **太阳高光和发光表面的反射。** 太阳盘并入反射的环境 miss，液体路径补 emission，不再单列水面直接光 pass。专用反射降噪暂缓，保留 pass-through。
4. **逐帧公共 translucent primitive 管线。** emit compute、容量反馈、全局 radix sort、forward uber shader，以及 `T_under` 和 `T_front` 的预乘混合。translucent 禁止 greedy 合并，LFC 继续按 opaque。白色染色玻璃和这条管线已经实现，见第 11 节。
5. **按实机结果决定是否补透明层 TAA 或前层 SSR。**
6. **公共 HDR bloom 后处理。** 在液体合成之后、曝光和 tonemap 之前提供开关、阈值和强度，让太阳高光的 HDR 输出形成光晕。

## 11. 实现状态（2026-12-07）

液体层已经跑通光栅、折射、均匀散射和第一版完美镜面反射。白色染色玻璃和公共 translucent primitive 管线也已实现。液体第一阶段只有光栅、TAA 和合成，水不带光照。着色器先用 Vulkan SDK 的 DXC 逐个入口检查过（`-Ges -WX`），之后在 MSVC 14.52 上构建通过。下面按观察和计划分开写。

已经做的：

* **分类和网格**（`registry`、`meshing`）。`BlockClass` 加了 `kTranslucentSolid`。水的 `mergeable` 是 true。`GetMeshClass` 在不透明模式下把所有类返回成 `kOpaque`。新方块 `glass`（id 12）是 masked，贴图 `glass.png`。`white_stained_glass`（id 13，图集槽 18）是 translucent，straight RGBA 图集保留 alpha；它的宽度和高度 greedy 扩展都关闭，同种方块的内部共面剔除保留。手持列表包含两种玻璃。海平面 512。液体格子有 `kFull` 和 `kSurface` 两种形状，水的高度是 8/9；形状不同的格子不合并，`kFull` 格子在 `kSurface` 格子旁边露出一条。细节和焊接键的做法记在 `IMMEDIATE.md`。
* **GigaVoxel 的数据通路**（`mi_giga_voxel*.cpp`、`mi_draw_registry_adapter.cpp`）。子块元数据带各类的三角形数。`RebuildDrawRanges` 按「子块 × 绘制组」生成绘制范围。`OrderTracedSubchunksFirst` 把有 binary 三角形的子块排到前面，BLAS 只收 binary 的前缀。绘制范围按组进四条管线，阴影范围只给 opaque 和 masked。
* **公共 translucent primitive 管线**（`r_translucent.cpp`、`Translucent.hlsl`、`EmitGigaVoxelTranslucent.hlsl`）。一个 wave 处理连续 16 个 translucent subchunk ranges，组内 lane 遍历三角形，写出 92 字节的公共 record、深度键和稳定序号。第一轮 radix 建立确定顺序，第二轮按深度排序，forward 以每实例三个顶点拉取 record，只读 `B_depth`，再按 `L_depth` 分到 `T_under` 或 `T_front`。容量从 16384 开始，producer 的 requested 计数可以溢出，sort 和 draw 只用钳制值。readback 与 HiZ 一样在第 n 帧消费 n-2 的三槽结果，沿用现有 FrameEnd sync point，没有新增 fence 或等待。增长留余量并取整，连续 120 帧低使用后收缩；`r.translucent.capacity_override` 可以压低容量做溢出检查。
* **液体层的公共契约和 GigaVoxel 光栅**。`Render_PrepareLiquidLayer` 在 `Render_DecodeVisibility` 之后拷贝二值层的深度和运动向量，清 `L_layer_` 和 `L_normal_`。各 renderable 随后加载公共目标并写入自己的液体表面；着色、TAA 和合成不依赖 GigaVoxel 的有效标志。`Render_DrawGigaVoxelLiquid` 只画 GigaVoxel 的 liquid 组，法线目标用 `kLoad`。片元着色器输出 `(颜色 × 覆盖, 覆盖)`、运动向量和面法线 `L_normal_`。
* **水的颜色**（`gigavoxel_bridge.cpp`）。`water_still.png` 是灰度图，烘焙时乘平原的生物群系水色 `#3F76E4`。
* **折射和均匀散射**（`Render_LiquidShading`，`LiquidShading.hlsl`）。面法线由三组固定波纹扰动，图案以 4096 米为周期，波矢量和噪声格随周期回绕。视线在水面按 `refract` 弯折，终点投回屏幕采样二值层。偏移沿 8 步加 3 次二分截断，最大 256 像素；采样点必须仍看得到液体，且那里的二值表面在水面后方。光程固定按原像素的二值底面估计，不随偏移采样点改变；从下方看水面且后面是天空时取 1 米。用于偏移的水层距离默认钳到 8 米，吸收仍取未钳制的原像素光程。透射项为 `L_current = T·B(p') + (1−T)·S`，`T=exp(−σ_a·d)`；反射按下一条所说的 Fresnel 权重并入，输出 alpha 为 1，再交给合成与统一 TAA。吸收和散射颜色、波纹强度和速度、折射强度与偏移上限都有 `r.liquid.*` cvar。
* **折射截断的淡出**。`r.liquid.refraction_fade_width` 默认 64 像素。折射目标离屏幕边缘的距离和遮挡搜索的 reach 形成两个 `[0,1]` 权重。TAA 开启时以逐帧蓝噪扰动权重，扰动为 `noise × weight × (1-weight)`，其中 `noise` 在 `[-0.5,0.5]`；权重为 0 或 1 时不受扰动。扰动后的两个权重分别经过 `smoothstep` 并乘到折射偏移上，由最终统一 TAA 做时间累积。TAA 关闭时不采样蓝噪，保留确定性的连续淡出。
* **共享的液体表面法线**。`Render_ResolveLiquidSurface` 在所有液体光栅之后运行一次，波纹求值移到 `headers/LiquidSurface.hlsl`，输出 `L_shading_normal_`。RGB 是反射和折射共用的最终法线，A 是液体覆盖。原来的 `L_normal_` 继续保存面法线，供正反面判断和反射射线原点偏移使用。
* **完美镜面反射和隔离用 denoiser**。液体反射复用 glossy 的射线批次、硬件可见性追踪以及屏幕历史、world cache、direct lighting 三层命中解析，没有采用第 3.3 节的 SSR 候选。每个液体像素只有一条 `reflect(view, wave_normal)` 射线，单位权重，粗糙度为 0，不经过 GGX BSDF 或 screen probe。raw radiance 不预乘 Fresnel，pass-through denoiser 原样交给 `LiquidShading`，用于单独验证追踪。最终按精确介质 Fresnel 合成 `F·R + (1−F)·(T·B(p') + (1−T)·S)`。开关是 `r.liquid.reflection.enable`，强度是 `r.liquid.reflection.strength`。仰视水面的既有近似不叠加这项反射，水下全反射尚未处理。
* **合成与统一 TAA**（`r_composition.cpp`、`LiquidShading.hlsl`、`LiquidComposite.hlsl`、`TAA.hlsl`）。液体折射采样先把 `T_under` 与当前 binary radiance 按预乘 over 合成，再做吸收和散射。`LiquidComposite` 把液体和 `T_front` 合成到当前帧，保留液体和透明覆盖的表面标记，随后 `TAA_Main` 使用 `L_depth` / `L_motion_vector` 和透明 alpha reactive mask 做一次时间 resolve。`r.debug.final_output_type` 为 0 时走这条路径，`r.postprocessing.enable_taa` 只控制最后的统一 TAA。
* **导出的资源**。`liquid_depth`、`liquid_motion_vector`、`liquid_layer`、`liquid_normal`、`liquid_shading_normal`、`liquid_reflection_raw`、`liquid_reflection_ray_info`、`liquid_reflection`、`liquid_shaded`、`liquid_radiance`、`translucent_under`、`translucent_front`，和 `frame_radiance`（输出画到屏幕的那张图）。计数、排序键和 primitive buffer 通过 `rdg:` 名称导出。应用的 `color` 导出用 `frame_radiance`。

观察（一次性世界。数字和脚本记在 `IMMEDIATE.md`，每个数字来自一次运行，机器共享）：

* 没有 translucent 时，当前合成结果等于 `L.rgb + (1 − L.a) · B`。有玻璃时，水下背景为 `T_under.rgb + (1−T_under.a)·B`，水前最终结果为 `T_front.rgb + (1−T_front.a)·C_liquid`。统一 TAA 读取完整合成结果。
* 海边的混合和遮挡正常。14 组水方块的排列组合目检与预期一致，验证层在排列组合的编辑和拍照之后没有新的消息。
* 水下棋盘、带立柱的水池、侧面水墙和架高水层都拍过。棋盘有折射位移和轻微波纹扭动，立柱在水下的部分可见，水墙侧面透出背后的图案，从下方看水面能透出天空。TAA 关闭的路径也通过。`wave_strength` 对照取 0、0.04、0.2，默认保留 0.04。
* 公共液体层和淡出用同一水下棋盘、屏幕边缘机位做了 fade 0/64、TAA 开关对照。固定蓝噪的二值选择和连续权重都在浅滩与水中物体附近留下颗粒；当时逐帧蓝噪经独立液体层 TAA 累积后颗粒消失；该历史路径现已由统一 TAA 替换。无 TAA 路径不采样蓝噪，也没有固定颗粒。最终版本把扰动幅度减半，本次对照的帧间差随之下降。DXC、构建和 `renderer_giga_voxel_streaming` 通过。
* Photon 和 Complementary 都用水面到第一张不透明深度图的距离估计厚度，折射也是屏幕空间偏移。OptiFine/Iris 的 `depthtex0` 含全部几何，`depthtex1` 不含半透明几何，没有液体背面深度。调查后决定不为厚度单独光栅化液体背面，沿用这个近似。
* 公共抽象与淡出后的验证层运行只有启动时已有的 10 条 `VUID-VkRayTracingPipelineCreateInfoKHR` 错误和 20 条警告，热重载、TAA 开关和两个折射视角没有新增消息，应用正常退出。此前周期修改后的海面视角跨过 z=4096，没有看到波纹接缝。
* 第一版反射用同一一次性世界拍了低视角、高视角、反射强度为 0、完整关闭和纯天空机位。每组 raw 与 pass-through 输出逐元素一致，通道均为有限值，非水像素的反射和共享法线都为 0。完整关闭时 raw 全 0；纯天空机位没有液体像素，raw 也全 0。低视角能看到石块、平台和天空的反射，默认波纹会扭曲反射，高视角的反射贡献减弱。此次验证层运行没有新增消息或应用错误，`mc quit` 后 4.6 秒正常退出。
* 展示场景的高机位全景暴露了折射轮廓伪影：旧实现随偏移采样点重算吸收光程，建筑截断处因此出现青色边块。Photon 只限制偏移使用的 `layer_dist`，吸收仍取原像素光程。按这一契约固定原像素光程，并把偏移距离单独钳到 8 米后，默认参数下复拍高机位和低机位，标记的轮廓色块消失。前后对照是 `%TEMP%\zcode_scratch\liquid_reflection\captures\refraction_before_after.png`。
* 染色玻璃检查使用一次性世界里的两块 5×4 薄板。两块合计 232 个三角形，CPU sparse、GPU culling 和 legacy 三条路径的数量一致，最终深度键均为升序。容量压到 64 时 requested 232、draw 64、overflow 168，前 64 个排序索引都小于容量；取消 override 后容量扩到 4096，恢复 232 个三角形。中间加入水墙后，`T_under` 和 `T_front` 都有有限值输出。单层、双层和棋盘背景的重拍图在 `%TEMP%\zcode_scratch\translucent_run\captures\single_fixed.color.png`、`double_fixed.color.png` 和 `water_fixed.color.png`。
* 密集玻璃场景实际发出 4814 个三角形。第一次稳定段的 p50 为 9.682 ms、p99 为 23.184 ms、最慢帧为 27.069 ms，1% low 为 41.87 fps。UV 修正后的最终二进制在同一机位复测，p50 为 9.542 ms、p99 为 23.232 ms、最慢帧为 122.501 ms，1% low 为 23.68 fps；最慢帧没有归因。两块板机位另出现过 132.979 ms 离群帧。各数字来自一次共享机器上的运行，场景和采样段不同，不据此计算提升比例。
* 染色玻璃最终对照运行仍只有启动时已有的 10 条 `VUID-VkRayTracingPipelineCreateInfoKHR` 错误和 20 条警告，没有应用错误；热重载后完成单层、双层和水墙检查，实例正常退出。
* 退出有间歇性挂起：两次实例分别在 2.6 秒和 3.4 秒正常退出；另两次挂满 60 秒后被脚本终止，其中一次热重载过，另一次没有。挂起时的日志都停在 `ReleaseCompiledShaders` 之后、RHI 销毁日志之前，原因未定位。
* 一次同机位画面缺少排列组合，重启后那批道具不在归档中；重放未复现，重建并正常退出后归档正确。
* 实现过程中修掉的问题，按发现的先后：
  1. 片元的 `float2` 输出让应用在启动时中止，RHI 只接受 `float4`。
  2. 导出的通道名要列在 macromc 的通道表里。
  3. 应用的 `color` 导出用的是没有液体层的 `radiance`，还会在导出帧里重做一遍 TAA。
  4. 水是灰的：贴图是灰度图，没有乘生物群系的水色。
  5. surface 格顶面的顶角和上一层 strip 的底角共用焊接键，后画的面被拉长一格。这一条是读焊接代码时发现的，最初的 12 组摆法和目检都没有碰到它。
  6. emit 在顶点调用带 `frac()` 的图集 UV 函数，整数下端和上端都折成 0，整块玻璃采同一纹素。改为按三角形三个顶点的最小整数 UV 重定标，保留单元 quad 的 0 到 1 跨度后，单层玻璃格和棋盘背景才正常显示。

计划，按先后：

1. 太阳盘并入液体反射的环境 miss，液体路径补反射命中的 emission；不再单列水面直接光 pass。专用反射降噪暂缓，保留 pass-through，远处反射的高频锯齿作为已知限制。
2. 液体反射接入混合追踪，先走屏幕空间反射，屏幕外、遮挡或追踪失败时回退硬件射线，继续复用现有命中解析。
3. 相机浸入水中时的吸收、散射和全反射。
4. 透明层按实机结果决定是否补运动向量、独立 TAA 或前层 SSR。其他 renderable 继续接入同一 primitive record 契约，现有 forward static mesh 尚未迁移。
5. 量一次液体层的帧时间分布，看最慢帧。液体层每帧多两次全屏拷贝、一次清屏、一次表面 resolve、一次反射 denoise、一次折射着色、一次 TAA 和一次合成，反射追踪与命中解析的成本也尚未测量。
6. 后期增加公共 HDR bloom 后处理开关，在液体合成之后、曝光和 tonemap 之前工作。

已知没有处理的：

* 反射 denoiser 仍是 pass-through，远处反射保留射线与命中辐射的高频锯齿。太阳盘和反射命中的 emission 尚未接入液体路径，散射目前是与场景光照无关的 uniform 颜色。水下全反射没有处理。
* 相机完全在水下时，不经过液体表面的像素没有水体衰减和色调。
* 折射厚度沿视线取到二值层的距离，悬空水体侧面的厚度会受远处地面影响。屏幕边缘和被遮挡的采样仍会截断，当前用连续权重和蓝噪淡出降低相干性，不补回缺失的辐射。
* T 初版没有运动向量、独立 TAA 或 SSR。排序按三角形中心，相交面和循环遮挡仍有误差。公共 record 目前只有 GigaVoxel producer，现有 forward static mesh 还没有迁入。
* 远处水面贴天空的细边缘有 TAA 残留闪动，水面内部稳定。这次没有改 TAA。
* LFC 的水是不透明的蓝色，近处的水透出水底，两种外观在 LFC 的接缝处切换。
* 水位差是竖直的台阶加一条条带，原版是斜面。
* 用户现有的存档要重新生成才能看到 512 的海平面。我没有动它。

## 6. 还没定的细节

以下是本文的默认取法，实现时可以改。

* 折射的来源取屏幕空间偏移。追一条折射射线是备选。
* `L_scat` 取天空的辐照度乘一个常数。
* 排序的粒度是三角形中心。相交面和循环遮挡的误差按已知限制保留，不改成 draw-command 级排序。
* `T_under` 的边缘没有抗锯齿。
* 水下视角（相机在水里）不在这一期。
* LFC 里非反射型用贴图在 alpha 测试下保留的纹素的平均色，就是 `blit_tile` 现在的算法。

## 7. UE 的做法

UE 给水和染色玻璃各做了一个专门的着色模型。通用的 lit translucency 留给烟、粒子这类东西，文档自己写明它对玻璃和水不够用。

### 7.1 水：Single Layer Water

来源见 10.1，引号里是原文。

* 定位："a cost-effective translucency method using a single depth layer"，支持 "light scattering, absorption, reflection and refraction, and shadowing on water surfaces"。
* 时机："runs after the base pass and deferred lighting, but before regular translucency rendering, post-processing"。材质的 Blend Mode 是 Opaque 或 Masked，透明由一个专门的 pass 完成。
* 折射："reads the depth and color below the surface before distorting the samples"。输入是已经完全照亮的场景和它的深度。可选的一步是先把场景颜色和深度降采样，物体在水下会略糊。
* 四个步骤：
  1. 所有 SingleLayerWater 的物体按材质写进 GBuffer，包括深度。
  2. 一个计算着色器按 GBuffer 里的 MaterialID 做 tile 分类。
  3. 用这些 tile 间接绘制一个屏幕空间反射的 pass，输出到单独的缓冲。
  4. 再用这些 tile 间接绘制一个合成 pass，把 reflection capture、天空和新算的屏幕空间反射叠到水面上。
* 材质模型：一层均匀的参与介质，散射用 Schlick 相函数，和 Opaque 或 Masked 的水面 BRDF 加在一起。主节点的 Opacity 决定体散射和表面反射各占多少。参数是 Scattering Coefficients、Absorption Coefficients（单位是米的倒数）、PhaseG 和 Color Scale Behind Water。
* 水下的表面不受水影响："Moving below the surface of the water does not change the brightness of surfaces behind the water nor does it actually project caustics or shadowing on these surfaces."
* 低端平台退回到普通的半透明材质，不做体积积分和屏幕空间反射。

### 7.2 染色玻璃：Thin Translucent

来源见 10.2，引号里是原文。

"enables you to accurately represent physically based transparent materials, such as tinted or colored transparent materials"，"able to display white specular highlights and properly tint the background in a single pass"。

设置是 Blend Mode Translucent、Shading Model Thin Translucent、Lighting Mode Surface ForwardShading，用 Thin Translucent Material 输出节点给透射色。它做的事对应 1.2 节的非反射型：一个 pass，给背景染色，加白色高光，层间顺序交给常规的半透明排序。

### 7.3 通用的 lit translucency 和它的限制

来源同 7.2。

* 半透明表面的直接光来自一张级联的体纹理（translucency lighting volume），默认 64³，另有两个距离参数默认 1500 和 5000（`r.TranslucencyLightingVolumeInnerDistance`、`OuterDistance`）。漫反射的 GI 来自 Indirect Lighting Cache，每个物体在包围盒中心取一个样本。
* 表面类的半透明只用一个 reflection capture 的立方体贴图，多个之间不混合。
* Lighting Mode 设成 Surface ForwardShading 之后有逐像素的镜面高光，要同时开屏幕空间反射。
* 半透明投影用 Fourier opacity map，文档说它对比较实的半透明表面有严重的振铃。
* Limitations 一节："Lit translucent surfaces are missing direct specular"，体纹理的分辨率 "lower resolution than needed for most surface materials (glass, water)"。

### 7.4 Lumen 和光追给半透明的能力

来源见 10.3 和 10.4。

* Lumen 给半透明提供光泽反射。High Quality Translucency Reflections 打开后，最前面一层是镜面反射，其余的层走 Radiance Cache，只有光泽反射。
* Lumen Reflections 支持 Single Layer Water，反射强制成镜面。
* Max Refraction Bounces 大于 0 并且用 hit lighting 时，反射射线会追半透明网格，每多一次折射多追一段。
* 光追半透明的属性：Translucency Type（Ray Tracing 或 Raster）、Max Roughness（超过后退回光栅）、Max Refraction Rays（默认 3）、Samples Per Pixel（默认 1）、Shadows、Refraction。

### 7.5 排序和合成的位置

以下来自后台调研和搜索结果，没有逐条核对。

* 半透明按包围盒距离、投影 Z 或轴向排序，每个图元有 Translucent Sort Priority。文档承认相近的透明物体会出现顺序跳变。
* Separate Translucency 把半透明画进单独的缓冲，默认在景深之后合成。
* 深度写入是可选项。Dither Opacity Mask 加 TAA 是一种受限的半透明，能用上全部光照特性。
* 论坛上有 Single Layer Water 和水下半透明物体冲突的帖子，搜索摘要说水下的加法混合和 masked 材质有问题，没有读原帖。

## 8. MC 的做法

MC 把地形分三层，水和玻璃在同一层。这一层怎么合成，26.3 换过一次。

### 8.1 分层和水的网格

* `ChunkSectionLayer` 有 SOLID、CUTOUT、TRANSLUCENT 三层，由模型和贴图决定。玻璃模型的贴图带 `force_translucent`，流体进模型所在的那一层。雾在 `terrain.fsh` 里逐片元加。
* 水由 `FluidRenderer` 生成，和别的半透明方块一样是四边形。同种流体相贴的面剔除。
* 顶面的角点高度取这个方块和邻居的平均，源方块的顶面在 8/9 处再压低 0.001。岸边的顶面是斜的。
* 颜色是贴图乘染色、乘面向明暗、乘顶点光照。没有反射、折射、阴影和焦散。

### 8.2 排序（OIT 关闭时用，26.3 之前是默认做法）

* 可见的区段按由近到远排，半透明区段按这个表的逆序画。
* 区段里的四边形按距离排序（`SectionCompiler`）。相机相对区段所在的八分圆变了才重排（`TranslucencyPointOfView`，27 个视点）。重排是异步的，近处的区段每帧排，其余每帧排 `max(可见数 / 8, 15)` 个，轮转。
* 误差的来源是按四边形中心排序。两个互相垂直的面在屏幕上重叠的部分，前后的关系逐像素不同，一次排序顾不过来。这是这类做法的已知性质，MC 的哪些 bug 出在这里没有查。

### 8.3 OIT（26.3 快照 2 起）

26.3 快照 2（2026-06-30）的说明："Replaced current "Improved Transparency" approach with a new Order-independent Transparency (OIT) algorithm which is expected to be much better at solving translucency issues."。OIT 是顺序无关透明（order-independent transparency）：片元按任意顺序画，结果和顺序无关。旧的 `post_effect/transparency.json` 删掉，F3+X 切换。

这一版修了 48 个问题。28 个来自已发布的版本，其中 21 个是半透明物体的前后关系或遮挡错误，5 个注明出在旧的 Improved Transparency 选项下。

26.4-snapshot-6 源码里的算法是逐像素、按深度分档的透射率函数（`net/minecraft/client/renderer/oit/`）：

* 三个几何 pass 加一个全屏合成，对应 `OitStage` 的 DEPTH_BOUNDS、TRANSMITTANCE、ACCUMULATE。
* 深度边界：RGBA32F，存最小和最大的线性深度。alpha 低于 0.01 的片元丢弃，高于 0.99 的按不透明计。
* 透射率：两个 RGBA16F 附件共 8 档，每档存吸收度 `clamp(−log T, 0, 4)`，加法混合。一个片元给它后面的每一档加上自己的吸收度，自己所在的档加 `吸收度 × (1 − 小数部分)`，结果是这条光路上累积的吸收量。档位在深度上不均匀，前 10 米占 6 档。
* 累积：几何只着色一次，写入 `颜色 × alpha × T(前方)`。`T(前方)` 在相邻两档之间线性插值，再减去自己的份额。
* 合成：`coverage = 1 − T_total`，按累积的 alpha 归一化。加法混合的表面直接通过。最近的半透明深度写回主深度缓冲。
* 开启之后所有半透明的阶段合成一个。天空在 solid pass 之后画，落在合成的后面。

26.3 快照 2 的说明里列的定义名是 `WAVELET_RANK`、`COEFF_COUNT`、`COEFF_ATTACHMENT_COUNT`，和 26.4-snapshot-6 的深度分档对不上。推测中间的快照换过一次表示，没有查。

## 9. 可以借鉴什么

第 2 节的决定已经采纳了其中一部分。和决定冲突的条目留在这里作为记录。

1. **水的结构照 Single Layer Water。** 这个结构要用的部件本仓库都有：G-buffer、延迟光照、阴影贴图和镜面反射路径。水面只要作为一个材质进入这些路径。合成 pass 要三样输入：不含水的已光照颜色、不含水的深度、水面深度。tile 分类也值得照搬，水面通常只占屏幕的一部分。
2. **玻璃照 Thin Translucent 的定位。** 单独一个着色模型，只做染色和高光，不进通用的光照。
3. **折射的来源有两个候选。** 屏幕空间的偏移采样是 UE 的做法，便宜，在屏幕边缘和水下的玻璃处失效。追一条折射射线是 UE 光追半透明的做法，每个水面像素一条射线。
4. **非反射型的层叠。** 采用逐帧公共 primitive buffer 和全局三角形排序，forward uber shader 统一着色与混合。OIT 是另一条路，结构简单，代价是几何画三遍；本方案不采用。排序仍是三角形中心排序，相交面和循环遮挡的误差按已知限制保留。
5. **水的网格规则照 `FluidRenderer`。** 同种流体相贴的面剔除，角点高度取邻居平均。前者直接减少三角形：水与水相贴的面现在全画，海水区域的三角形里液体占 91%（「Jolt 接入」里的一次测量）。按每个水方块六个面估算，内部面占绝大多数（推断，没有单独数）。
6. **水下的玻璃可以用两次绘制处理。** 决定采纳，做法见 3.4。这一条是本文的设想，没有查到先例。
7. **路线图第 1 条里的排序通道。** 原文是「按物体距离排序的半透明物体渲染通道，GPU 排序」。按本文的分类，要排序的只剩非反射型。GPU 排序保留，粒度定为逐帧公共三角形记录；通用 draw 收集改为各 renderable 的 primitive emit，统一进入 forward uber shader。

## 10. 来源

* 10.1 [Single Layer Water Shading Model in Unreal Engine](https://dev.epicgames.com/documentation/unreal-engine/single-layer-water-shading-model-in-unreal-engine?lang=en-US)，UE 5.8 文档。
* 10.2 [Lit Translucency in Unreal Engine](https://dev.epicgames.com/documentation/en-us/unreal-engine/lit-translucency-in-unreal-engine)，UE 5.8 文档，Thin Translucent 一节在这里。
* 10.3 [Lumen Global Illumination and Reflections in Unreal Engine](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-global-illumination-and-reflections-in-unreal-engine)，UE 5.8 文档。
* 10.4 [Ray Tracing and Path Tracer Features Properties in Unreal Engine](https://dev.epicgames.com/documentation/unreal-engine/ray-tracing-and-path-tracer-features-properties-in-unreal-engine?lang=en-US)。
* 10.5 [Java Edition 26.3 Snapshot 2](https://minecraft.wiki/w/Java_Edition_26.3_Snapshot_2)，Minecraft Wiki，转载官方更新说明。
* 10.6 MC 26.4-snapshot-6 源码：`net/minecraft/client/renderer/block/FluidRenderer.java`、`net/minecraft/client/renderer/chunk/SectionCompiler.java`、`net/minecraft/client/renderer/chunk/SectionRenderDispatcher.java`、`net/minecraft/client/renderer/oit/OitStage.java` 和同目录的着色器。

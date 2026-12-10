# 当前工作看板

只记录 Roadmap、未完成任务，以及有近期具体证据且尚未关闭的问题。完成记录、实验数据和调试过程不写入本文件。

## Roadmap

### 近期

0. **远景 GI 增强**
   - 优化近场 HashGrid cache，设计远场独立辐射缓存及近远场过渡。
   - 将基于 HashGrid cache 的光照扩展到无限次弹射。本地参考为 Capsaicin 派生的 GI-1.1 实现；AMD GI 1.2 / 1.3 源码尚需补充。
   - 为 reflection 和 secondary resolve 增加低优先级 HashGrid 光照更新队列。命中并刷新 timestamp 时，按哈希随机通过 `InterlockedExchange` 将 hit point 排入固定容量更新池，每帧用固定预算补直接光，避免只续命不更新而在光照变化后长期使用陈旧辐射；更新延迟、重复入池和最慢帧需要单独验收。
   - 阴影贴图之后评估 VSM。设计约束见 `planning/gigavoxel/SUN_SHADOW_MAP_PLAN.md`。

1. **流体方块与半透明渲染**
   - 增加流动液体的 gameplay state、meshing 更新策略和相关渲染。
   - 流体变化不应触发整个普通子块重建，需要相应的 renderer 存储协议和区块更新协议。
   - 继续完成液体反射、水下效果和公共 translucent producer 接入。

2. **昼夜系统后续**
   - 调整月盘尺寸并完成新月、半月、满月视觉验收。
   - 补齐时间存档、日历与地理位置配置、可见星点，以及云和天气对日月状态的消费。

3. **云渲染大幅增强**
   - 扩大覆盖范围并提高质量，参考 UE、模拟飞行和 GIS 云渲染方案。
   - 云、天气和体积光消费统一的日月状态。

### 中远期

4. macromc 天气系统，并驱动云和大气渲染。
5. 雨雪渲染及地表降雨、降雪贴花。
6. 方块破坏粒子，推动 renderer GPU 粒子系统。
7. Entity 系统和玩家角色渲染，推动 renderer SkinnedMesh 支持。
8. 掉落物 Entity，驱动物理与渲染结合测试。
9. BlockEntity 和 Inventory。

## TODO

### GI、光照与缓存

- [ ] HashGrid 分配不到 tile 或哈希槽时回退到射线自己的样本，不能把辐射度写成 0。
- [ ] 测量 HashGrid 多跳间接光的帧时间分布、1% low、p99 和最慢帧，分别覆盖 diffuse、specular 和 liquid 的有效场景；检查多个 batch 同帧更新时的集中开销。
- [ ] 验收多跳画面与参考路径，检查天空能量、颜色渗色、cache 冷启动和动态视角；本轮有效 ray 导出不能替代视觉验收。
- [ ] 处理中场、远场因格子过大而频繁旁路的问题，将写死的格大小、级联半径和样本参数整理为可配置项。
- [ ] 实现远场独立索引和 cold atlas；测量哈希表重建成本及真实速度下长时间移动的驻留量，再决定中场冷 tile 的组织方式。
- [ ] 验收默认六面加法线均值方向键，比较 GI 画面和噪声，并补转身、前进和视角翻转测试。
- [ ] 修复 HashGrid dropped-axis 坐标偶尔得到 8、而 tile info 又钳到 7 的不一致，保证生产键和调试信息一致。
- [ ] 改善 diffuse indirect anti-lag 对小步长不敏感、噪声大像素误跟随的问题；调低阈值时同时检查静止噪声。
- [ ] 改善太阳阴影降噪的几何轮廓噪声和半影噪声；需要增加每像素采样，不能只增加空间滤波。
- [ ] 补太阳镜面直接光。
- [ ] 对新恢复的镜面次级命中着色做全分辨率时间累积质量检查和帧时间测量。
- [ ] 新增的 GI、体积和云路径必须明确 RenderSpace 与世界空间的边界；世界缓存 tile 继续锚定世界坐标。

### 液体与半透明

按顺序推进：

1. [ ] 将太阳盘加入液体反射的环境 miss，并补反射命中的 emission；月亮复用同一天体状态。保持 Fresnel 合成和 glossy 的 emission-excluded 契约。
2. [ ] 液体反射先走屏幕空间追踪，屏幕外、遮挡或失败时回退硬件射线，继续复用现有命中解析。
3. [ ] 实现相机浸水时的吸收、散射和全反射，包括不经过液体表面的视线。
4. [x] 将液体和排序半透明合成到当前 binary radiance，再做统一 TAA。水面使用 front-layer depth/motion，低覆盖半透明使用 alpha reactive；用户已于 2026-12-09 验收，独立液体 TAA 已删除。
5. [ ] 把其他 renderable 和现有 forward static mesh 接入公共 primitive record。
6. [ ] 测量液体层帧时间分布和最慢帧，覆盖全屏拷贝、resolve、反射、折射、TAA、合成及命中解析。
7. [ ] 增加公共 HDR bloom，放在液体合成之后、曝光和 tonemap 之前。

约束与暂缓项：

- 专用液体反射 denoiser 暂缓，当前 pass-through 不属于已完成降噪。
- 水体多重散射暂时保留固定辐射度；待 DI 光采样系统能够统一提供天空、日月和局部光的入射照明后，再改为由这些光源驱动，不为水体单独增加一套 GI。
- 折射仍采用第一张深度估计厚度；屏幕边缘和遮挡截断只能淡出，不能补回缺失辐射。
- 透明层仍按三角形中心排序，相交面和循环遮挡误差是已接受限制。
- 详细设计见 `planning/gigavoxel/TRANSLUCENT_PIPELINE_PLAN.md`。

### 昼夜与天空

- [ ] 调整月盘角尺寸并完成各月相验收。
- [ ] 将游戏时间写入世界存档，增加日历和地理位置配置。
- [ ] 增加可见星点及更完整的气辉变化；根据实机效果决定是否补月亮圆盘反射或 IBL。
- [ ] 让云、天气和体积光消费统一日月状态。
- [ ] 设计见 `planning/DAY_NIGHT_CYCLE_PLAN.md`。

### 方块编辑、物理与玩法

- [ ] 用子块级热更新替代编辑后整块重网格、重传和整块 Jolt body 重建；面邻区块也只更新必要部分。
- [ ] 编辑后重新归并或失效该区块自己的 L0、所有包含它的上级 final 节点及归档 LOD 记录，不能只刷新接触掩码。
- [ ] 在 S1b 测量证明有必要后，再把邻区块整块快照缩减为公共面一层。
- [ ] 根据帧时间分布和最慢帧调整 chunk-read 与 Jolt broad-phase 预算。
- [ ] 在游戏逻辑中使用点名液体类的射线查询。
- [ ] 选择框跟随模型形状，并处理拾取相对相机晚一个 tick 的问题；后续补准星和通用调试线段。
- [ ] 放置时检查玩家体积；保护规则和撤销随玩法系统另行设计。
- [ ] 栅栏后续包括栅栏门、含水、世界生成和按模型选择框；1.5 格碰撞随玩家物理一起处理。
- [ ] 保留 Jolt 双精度 overlay 和公开头文件不暴露 Jolt 类型的约束。

### LFC、流送与 DrawRegistry

- [ ] 决定 BLAS cache 的所有权：继续由 renderer 管理，或作为不透明数据交给 macromc；评估 async compute 构建。
- [ ] 为存档增加清理和保留策略，评估边界掩码压缩以及关闭时的保存背压和内存增长。不要假定边界掩码能由节点自身体素精确重建。
- [ ] 将 `EvictLFCHostPayloads` 的超预算全量扫描和排序改为有界、增量维护，并处理必需 host payload 本身超过预算的情况。
- [ ] 让 LOD 生成器提供保守几何误差界，处理粗 LOD 正面命中与细 LOD 表面不一致的问题。
- [ ] 验收高机位 provisional LOD、长期漫游和完整 final 生成；当前 `max_final_level=5` 不是完整 final 验收的替代品。
- [ ] 补 DrawRegistry 生命周期：StaticMesh 几何变化和实例删除；GigaVoxel 热子块、整节点删除、ID 复用、冷热迁移和几何堆扩容。
- [ ] 补实际 resize、disocclusion 和 History 失效时序验收，并读回 GPU 实际可见数、控制流送集合后复测。
- [ ] VC 区块光栅迁移到 mesh shader，为更大规模 GPU-driven culling 做准备。
- [ ] 试验光栅与 RT 共享 LFC coverage：以现有 raster cut 为 canonical，保留独立的光栅视锥可见性和 RT 视锥外投影。split/merge 必须使用 mesh+BLAS joint readiness，并明确统一的 final/provisional 请求策略；先测 PTLAS 实例规模、帧时间分布和最慢帧，再决定是否需要多节点 BLAS 聚合。
- [ ] 讨论并统一 VC/TFC 共存、LOD 选择、renderer streaming 和 MacroMC 命令契约。
- [ ] 删除和回收继续遵守稳定 slot、tombstone、延迟回收和集中压缩，不要为每次删除即时压缩。
- [ ] 将 `LFC_RENDERER_CONTRACT.md` 第 5 节和 `gigavoxel_lfc_refactor.md` 第 2 节更新为 coverage cut 设计。

### 地形生成

- [ ] 优先解决东北 `(150000,-70000)` 宽高核及两区侧翼平行细沟，下一步尝试山带尺度的次级构造抬升。
- [ ] 候选结构先在主山带 `(-200000,150000)` 和东北局部域验证；两区都改善且水文不回归才改默认，采纳后跑全域 `--checks`。
- [ ] 增加 decoration、草和单格花朵等植被；先用 2D 图快速试验，再进入正式地形实验。
- [ ] 后续处理低地湖泊出口、离线工具缓存体积、曲流河道、洞穴、矿脉和气象模块。
- [ ] 评估 Priority-Flood 并行化。
- [ ] 设计和部署网格约束见 `planning/TERRAIN_PIPELINE_DESIGN.md`。

### 工程与代码缺陷

- [ ] 更新 `build_macromc.ps1`，不要继续硬编码已卸载的 VS 2022 工具链。
- [ ] 修复 `min_capture_test` 的 VMA include/target 依赖，使全量构建不再因缺少 `vma/vk_mem_alloc.h` 中断。
- [ ] 修复 `mi/rdg/rdg_builder.cpp` 在 move `culled_edges` / `culled_pass_heads` 后仍读取它们计算前驱数的问题；先完成计算再 move，并增加独立图调度测试。
- [ ] 修复 `LightSampleSrcLightRecord::IsMeshLightCluster` 和 `IsEnvironmentLight` 的高位类型比较；常量需要像 directional 一样移到最高两位，并回归既有 light-grid visibility 路径。

## 当前 Bug

### 稳定性与验证层

- **间歇性退出挂起**：多次 `mc quit` 后 60 秒仍未退出，也有正常退出的实例；与是否热重载无稳定对应关系。挂起日志停在 `ReleaseCompiledShaders` 之后、RHI 销毁日志之前。2026-12-06 和 2026-12-07 均有独立复现。
- **`core_task` 完成状态竞态**：当前 `Task::Run` 先 `promise_.set_value()`，再写 `state_ = kFinished`；等待者可能读到 `kRunning`。2026-12-06 `TaskExceptionHandling` 再次失败。
- **启动验证错误持续存在**：光追管线创建报 `VUID-VkRayTracingPipelineCreateInfoKHR-layout-07990`；shader 将 PTLAS 声明为普通加速结构，而管线布局使用 `VK_DESCRIPTOR_TYPE_PARTITIONED_ACCELERATION_STRUCTURE_NV`。另有 `VkDescriptorSetAllocateInfo-descriptorCount` 和天空 LUT storage-format 警告尚未逐项归因。2026-12-08 仍能观察到。

### 渲染

- **夜间少量地表方块异常残留亮度**：20 时无月夜中大部分地面已暗，少数方块仍亮。疑似 GI HashGrid cache 失效不足；长时间未更新的 cache 需要 retire，当前尚未实现。2026-12-08 实机可见。
- **关闭 TAA 时 `color` 导出天空变黑**：同一帧的 `frame_radiance` 天空正常。2026-12-07 观察到，需区分最终导出路径与液体合成路径。
- **山地 GI 阴影贴图通路偏亮**：2026-12-06 交替对照中，GI 比 RT 高约 1.2%，远山区域高 2%–3%。减小共享深度偏置只能收回部分差异，其他地形上的阴影痤疮风险未验证。
- **仅启用网格灯、关闭平行光时画面变黑**：`light`、`light4`、`shadow_light_only` 三个场景中 GI 和直接光均为 0。需检查非 Celestial 天空/环境路径是否错误依赖 directional enabled。
- **液体远处反射有高频锯齿**：反射 denoiser 仍为 pass-through，这是当前已接受但尚未修复的画面限制。
- **多跳第二跳不收集 emission**：coarse hit payload 和 shaded history 都不保存 emission，cosine ray 随机命中发光表面时无法取回该项；第一跳局部光 NEE 不变。需要扩展 payload 或 history 表示后才能补齐。
- **diffuse / volume secondary-hit history 仍有半 texel 寻址错误**：specular 已改为 `floor(HistoryScreenPosition)`；`DiffuseIndirectLighting.hlsl` 和 `VolumeIndirectLighting.hlsl` 仍使用 `int2(HistoryScreenPosition + 0.5f)`，需要各自对照验收后修正，不能直接假定其视觉影响与 specular 相同。2026-12-08 确认。
- **反射 aerial LUT 的高度近似不适配高位湖泊**：当前 bake 原点为世界 `Y=0`，而 MacroMC 默认海平面为 512 m，`water_bug` 的局部湖面在 64 m 对齐后为 1536 m。大气开关对照未表明它是黑线根因，但高度误差本身仍需处理。2026-12-09 确认。
- **远处水面贴天空的细边缘仍有 TAA 闪动**，水面内部稳定；反射加入后需重新检查边缘对比度。
- **L0 LFC 边缘栅栏向未加载邻居伸臂**：缺失接触被当作石头，精确区块未覆盖而直接绘制 L0 时可出现。2026-12-05 有实机观察，当前缺失节点回退逻辑仍需修正。

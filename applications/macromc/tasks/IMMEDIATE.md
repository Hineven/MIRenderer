# 最近排期工作

### 地形生成管线（独立于渲染器，qoduck-develop 分支）
设计文档：[TERRAIN_PIPELINE_DESIGN.md](../planning/TERRAIN_PIPELINE_DESIGN.md)。
三层确定性管线：宏观 500×500km@100m（构造抬升 + stream power 侵蚀 + 水文/地貌/气候派生图）→ 中观 512m 瓦片 → 32×32×64 区块体素。
* 代码在 `worldgen/`（macro_terrain*、meso_tile、macro_terrain_worldgen），离线工具 `macromc_terrain_tool` 负责生成/导出 PNG/冒烟检查/基准。
* app 已接入：启动异步生成或读缓存，S0 门控流送并在就绪后解析出生点；新增 snow / sandstone 方块。
* 验证（500km 全域）：确定性/缓存往返/失效/瓦片缝/区块一致性全 PASS；区块吞吐 ~2.6 万/s；六类地貌均有覆盖，河网连通呈树枝状。
* 已修两个启动/并发缺陷：新 exe 需 `mi_apply_app_manifest`（comctl32 v6）；中观 FillTile 串行避免 worker 嵌套并行饿死。详见 HISTORICAL_LESSONS。
* 调优已定案：抬升降低守住 4096m 世界高（全域最高 3896.1m），高原掩码扩大（1.19% 覆盖）。
* 湖泊自然度修复已验证：侵蚀期 Priority-Flood 桶键加平滑路由抖动（打破缓坡 45° 直细沟→斑马纹湖），最终水文用精确键；海洋按域边界连通性判定（内陆低于海平面洼地归湖）；<0.4km² 小湖排回陆地。
* 河网密度与预生成性能已定案：河道起始阈值 1.5→6km²，全域河网 ~6.2 万→~3.1 万 km，平原只保留高阶水系。侵蚀改 80 迭代×3 万年、routing 每 2 迭代重算；SPL 改半隐式并行（下游高度取迭代起点快照消除串行依赖，走 TaskGraph 行并行），扩散 3 子步。全域生成 413s→134s，五项检查全 PASS；湖泊经湖相沉积削减（`basin_infill_m`=20：盆底抬升、浅盆地成湖积平原，平原不做河道分类）至 1.11%（21 个连通块，数量 -64% / 面积 -71%）；区块 ~2.7 万/s；缓存已重写供 app 秒载。工具导出含 height_gray.png 纯高程灰度。
* 山脊/侵蚀尺度调参已定案（对照真实 SRTM 天山/阿尔卑斯，masked 指标）：默认 `belt_relief_m`=3200、`belt_detail_m`=500（带内 2–6km 高频预切割）、自适应扩散（山地 0.005 / 平原 0.1，`diffusion_plain_number`）。>25° 占比 0.4%→22–27%、beltW 坡度 p50 6.8→15.9°、3km 起伏 p50 453→660m，平原干净、河网 ~4.7 万 km、湖泊 1.12%、最高 3926m 无触顶，五项检查 PASS，缓存已重写。各向异性 grain 梳状伪影已回退；Roering 非线性坡面律 A/B 与线性无差（只钉陡坡不抬缓坡），保留为可选 `--sc` 默认 0。剩余差距：山体核心仍有光滑脊线（宽穹顶不启动密集河道），属当前合成+侵蚀方法边界，后续可考虑水文优先河网合成。
* 宏观实验与性能工具（2026-11-17）：新增 `local`（100km／100m／stride 8）、`full`（500km／500m／stride 8）、`final`（500km／100m／stride 2）预设和 `--center-x/z`；局部域仍采样全局世界坐标。工具输出分阶段耗时、高度／全平面 XXH64、工作集／峰值工作集。E 初测两种快速预设分别为 0.9s 和 1.1s；500m 网格只用于大结构实验，局部域也不能替代部署版水文边界验证。
* SPL 已改线性索引遍历，删除未使用的 `initial_height`，其余派生平面延迟到 M2 前分配；`flow_acc` 因 M1 使用仍提前分配，缓存格式不变。局部 A／B／C 每步均保持 height `83e38a3b74f4ec13`、全平面 `f0d73df360bd8d08`；最终部署版保持 height `9ab944f50d6a18ff`、全平面 `23af72b46c2c235a`，五项检查 PASS，`macromc_app` 构建通过。
* 全域单次观测（22 workers）：优化前总耗时 203.0s、routing 174.293s、SPL 20.273s、峰值 3027.6MiB；最终 A+C 为 303.9s、287.499s、2.627s、2931.9MiB。SPL 在两次优化后运行为 2.336s／2.627s，但总生成加速未得到本次对照支持；回退后的 relief、surface maps 等阶段也明显变慢，环境波动尚未受控，不能据此计算稳定总加速比。
* Priority-Flood 侵入式链表桶试验未保留：链表版全域为 266.1s、routing 254.262s、峰值 2662.3MiB，回退向量桶后全域仍为 303.9s、routing 287.499s，无法从这三次跨进程运行隔离存储方案影响。先维持向量桶；后续若继续攻 routing，用同进程、同 DEM、交替顺序的微基准比较。缓存体积优化仍未开始。
* 山体形态实验（2026-11-17）：主区域为 `center=(-200000,150000)` 的 100km／100m／stride 2 局部域，另有 `(140000,-70000)` 高原本底对照。基线最高 3925.8m、湖泊 0.09%、核心坡度 p50 9.5°。`--jitter 6` 的指标接近基线且平行细沟仍在；`--detail 1500` 改善不明确并增加湖泊。无效的 `detail-extreme` 字段和分支已删除。
* 短山脊 `ridge-wl=14000` 能把单一穹顶拆成多条峰脊，但所有保留候选都触及 4095m：`relief=2000` 或 `uplift=0.0005` 仍未消除触顶，后者还使核心 p50 降至 8.6°、湖泊增至 0.40%。该分支暂不采用。此区域调整 `extreme_peak_m` 不影响结果，触顶不经过极端山体掩码。
* 新增默认关闭的 `--flow-mode dinf`：侵蚀期用 Tarboton D∞ 连续坡向分流到两个相邻下游格，最终水文仍为精确 D8。主山地区域中斜向平行沟明显减少，最高 3923.7m、湖泊 0.06%、核心 p50 9.9°；五项局部检查 PASS。全 D∞ 在高原顶部和边缘产生水平细密条带，坡度阈值、山带限定及抖动混合均未同时解决两类区域的问题，这些混合分支已删除，默认 `erosion_flow_mode=0`。默认山地 height `b15a32b50d502aee`、全平面 `02a645ae3af0e3bf` 与实验前一致；未改默认参数，因此未跑部署版。后续山体宏观结构优先考虑水文优先河网合成，D∞ 留作对照。
* 水文优先主谷预切已接入：合成后先用固定 D8 提取 4 倍河道起始面积的汇流骨架，平滑直接相连的中心线并加连续亚格偏移，再按汇流面积和海拔雕刻约 1km 宽的主谷，重叠横截面取最大下切量；侵蚀阶段仍默认 D8。代码默认 `hydro_first_depth_m=250`、`hydro_first_width_m=1000`、`hydro_first_area_multiplier=4`，可用 `--hydro-first 0` 回到旧管线。
* 主谷深度对照（两个局部区域）：山地 250m 主谷最清晰，最高 3913.7m、湖泊 0.00%、核心坡度 p50 13.2°（基线 9.5°），height `894e537e9c0feb22`、全平面 `539d27a0cafa2773`；125m 湖泊升至 0.38%，200m 主谷较弱且仍有小湖。高原 250m 的树枝谷切穿桌面，湖泊维持 0.26%，核心 p50 7.0°，高原分类 10.52%→6.06%；这是形态变化，暂不单独视为功能回归。
* 250m 主谷＋D∞ 的山地核心 p50 虽达 13.5°，但高原出现更强水平细密条带，不采用。按抬升强度限定山带可逐比特恢复高原基线，却削弱山地主谷；直接高原掩码保护也使山地核心 p50 回落至 10.3°，说明当前两类区域在合成掩码中重叠，这两个保护分支均已删除。
* 中观河道旧逻辑把最低河床与另一河道的最高水位混合，深谷中暴露 10.287m 的瓦片接缝；现改为按归一化距离选择一个河道，河床与水位成对使用，河岸也跟随最近河道。山地接缝降至 5.182m，宏观高度哈希不变；山地和高原的确定性／缓存往返／缓存失效／瓦片缝／区块一致性检查均 PASS，`macromc_app` 构建通过。
* 主谷方案部署版（500km／100m／stride 2）已验证：最高 3913.7m、湖泊 1.11%、河网 46366km、highland 坡度 p50 13.2°、核心 p50 10.2%，高原分类 0.57%；height `f97911ee46a8c46f`、全平面 `89e9dfe8e5d81f20`。全域及两个局部裁图已检查，未见 D∞ 的条带回归；五项检查 PASS，`macromc_app` 构建通过。单次 `--no-cache` 生成 269.9s，其中 routing 256.483s／42 次，峰值工作集 2927.4MiB；本次未重写部署缓存，缓存体积优化仍未开始。
* 构造运动学第一阶段（2026-11-17）：删除低频 fBm 山带、极高山、高原掩码和主谷预切。三条解析弯曲碰撞边界提供双侧非对称抬升（pro 90km／retro 55km）与法向水平速度，地形经半拉格朗日平流、D8／SPL 和坡面扩散形成；分水岭和主谷不再显式绘制。默认 `initial_land_detail_m=60`、`tectonic_uplift_max=0.0045`、`tectonic_advection_speed=0.005`、`orogen_uplift_variation=1.2`；三条边界的运动学倍率为 1.0／0.30／0.65，弱活动段可降至 0.05。这是运动学降阶，未实现完整临界楔力平衡、断层破裂、均衡回弹或动态气候。
* 新管线局部主区域（100km／100m／stride 2）单次生成 2.2s，最高 3243.7m、湖泊 0.00%、highland／核心坡度 p50 9.7°／7.3°，height `1feef6843464e7b9`、全平面 `8cc1c6e34d040f14`，峰值工作集 151.8MiB；五项检查 PASS。东北局部 `(150000,-70000)` 最高 3952.8m、湖泊 1.79%、高原分类 22.91%，仍有高核但已由光滑平台转为切割山地，五项检查 PASS。两个局部域的瓦片缝最大值分别为 0.606m／5.223m，均在 1m 采样陡坡的 8m 检查界限内。
* 演化期硬钳 4095m 会产生平洼地并阻止 SPL 下切。现改为瞬态高度不钳制、Priority-Flood 桶按最高程动态扩展并允许填洼键溢出时增长，最终水文前用单调 tanh 软压缩映射到世界高度内，湖相沉积也不能越界。500m 全域粗网格只用于暴露问题，不代替 100m 部署验证。新管线上复测 D∞：局部细沟显著增多，全域核部无实质改善，默认仍用 D8。
* 第一次构造部署候选（三边界统一速率）生成 298.3s、峰值 3069.4MiB，但东北形成 2.57% 湖泊和过饱和高核，形态验收未通过，因此降低东北／第三边界速率并重跑。区块一致性检查器原先只生成一个 64m 高垂直区块，却误计地表位于上方区块的列；现已限定到实际生成体积，东北 979 列 0 失败、最大量化差 0.99m，生产体素代码未改。
* 分速率构造部署版（500km／100m／stride 2）单次生成 124.7s，其中 routing 116.294s／41 次，峰值工作集 3016.1MiB；最高 4057.8m 未触顶，湖泊 1.24%、河网 29850km、highland／核心坡度 p50 5.0°／4.5°，height `be5447aee643d469`、全平面 `31e46c01160d21c3`。全域图已目检，统一速率版本的超大三角湖泊和饱和白核消失；东北仍有宽高核，平行细沟也留待后续结构机制解决。`macromc_app` 构建通过，本次未重写部署缓存，缓存体积优化仍未开始。
* 构造运动学第二阶段（2026-11-17）：新增非等距、二维弯曲的断层分段（基准 90km）和连续地层坐标场。初始地层由倾斜层理、域扭曲褶皱和块体偏移组成；高度、地层坐标和累计剥蚀量用同一速度场做半拉格朗日平流，出露层由地层坐标＋剥蚀量／500m 层厚决定，并在每次路由前更新 SPL 可蚀性。六单元层序替代固定岩性噪声图；地层 scratch 不序列化，平流复用一张快照。
* 断层运动分支对照未保留：250m 薄层主要增加岩性条带，高度形态几乎不变；60km／12km 段带在主区域分离山体，但东北湖泊升至 3.10%；整段速率差 0.35 使东北平均海拔升至 2379.6m；直线／弯曲剪切带和低收敛带都会产生人造高脊，主区域还出现封闭湖。最终删除剪切、段间速率差和低速带，只保留断层地质错移，不把这些伪影带入部署版。
* 第二阶段局部验证（100km／100m／stride 2）：主区域最高 3243.6m、湖泊 0.00%、highland／核心坡度 p50 8.9°／7.4°，height `dc4a21f06b1ebd66`、全平面 `9e18e1fd678f74e2`，峰值 155.9MiB，瓦片缝最大 0.617m；东北最高 3949.8m、湖泊 1.67%、高原分类 20.65%，height `c55a842998d9ec60`、全平面 `4d88482de0fd01c6`，峰值 174.8MiB，瓦片缝最大 5.225m。两区五项检查均 PASS，区块分别检查 1024／1002 列且 0 失败。宽高核和平行细沟仍未解决，不能将地层接入本身视为宏观形态定案。
* 第二阶段部署版（500km／100m／stride 2）单次生成 178.9s，其中 routing 167.036s／41 次（含出露岩性更新），平流 2.064s，峰值工作集 3113.4MiB；最高 4056.9m、湖泊 1.23%、河网 29299km、highland／核心坡度 p50 5.2°／5.1°，height `68ca54e596ea562f`、全平面 `6744f4c8415f3db3`。500m 粗网格和部署版全域高度／岩性图已目检，未见新增规则断层脊或等距条带；东北宽核仍在。耗时高于上一版单次 124.7s，但既有跨进程波动未受控，不能把差值直接归因于地层机制。`macromc_app` 构建通过，未重写部署缓存，缓存体积优化仍未开始。
* 宽高核／平行细沟联合诊断（2026-11-17）：工具新增 `--diagnose`，导出海拔带坡度、汇流、剥蚀、岩性、河道／湖泊比例，以及域中心横纵剖面和河向／坡向统计；诊断 CSV 不进入缓存格式。主山带与东北均按 100km／100m／stride 2 重跑，生成基线哈希未变。
* 观察：东北 3200m 以上区域的坡度 p50／p90 为 2.7°／6.5°，累计剥蚀量均值／p90 仅 46.8m／82.4m；其 1.67% 湖泊全部位于 500–1200m 海拔带，不是高核内部的封闭湖。主山带同海拔带只有 791 格，无法与东北的 257753 格直接作同体积比较。
* 单因子对照：关闭平流后东北核心坡度 p50 3.7°→4.7°、p90 12.3°→15.6°，但宽核、平行沟和湖泊面积基本不变；同速率平流间隔 4→1 时东北核心 p50 降至 3.2°，4→8 时升至 4.1°，符合双线性重复重采样累积数值扩散的解释，但尚不是该解释的独立证明。平流速度减半没有稳定改善两区，不能作为替代方案。
* 扩散与路由对照：山地扩散 0.005→0.0025 的两区核心 p50 仅增加约 0.1°；扩散归零虽提高坡度，但同时提高陡坡尾部且未改变宽核／湖泊，不视为形态定案。关闭路由抖动几乎不改变东北河向分布，也未消除平行细沟，不能继续把细沟归因于抖动本身。最终河向和坡向只是静态线索，不代表演化期全部路由。
* 侵蚀能力对照：K 提高 5 倍后东北 3200m 以上剥蚀量 p90 82.4m→203.2m、核心坡度 p50 3.7°→4.5°，但宽核和梳齿状河道仍在，湖泊 1.67%→1.82%。当前证据更支持宽域持续抬升强于河道下切，加上平流抹平共同限制形态；不支持继续单独调 K、扩散或抖动定案。所有候选均未设为默认，未触发部署缓存重写和全域回归。
* 演化瞬态诊断已接入（2026-11-17）：`MacroTerrainTrace` 仅在 `--diagnose` 生成时分配，记录初始高度、累计抬升、累计平流净／绝对位移、最后一次平流前后高度、软压缩前高度和最终水文覆盖前的侵蚀 receiver；工具另导出 `evolution_bands.csv`、`center_evolution.csv` 和对应 PNG。缓存格式不变，诊断开启时双线性基线哈希保持 `dc4a21f06b1ebd66`／`c55a842998d9ec60`。
* 直接观察：东北 3200m 以上累计抬升均值 3191.9m、剥蚀均值 46.8m，平流绝对位移中位数 96.9m，最后一次平流高度变化 RMS 13.61m；主山带 2200–3200m 对应为 2190.3m／77.8m。东北宽核处于显著抬升主导状态，不能只归因于重采样抹平。原 Priority-Flood 接收格没有做斜向距离归一化，两区实际侵蚀 receiver 约 89% 为对角方向，强于最终河网图显示的方向性。
* 距离归一化最陡下降 D8 对照（`--flow-mode sd8`）把方向分布调至接近均衡，东北湖泊 1.67%→1.61%、核心 p50 3.7°→3.7°，但图像把斜向细沟换成更强的水平／垂直直沟，未改善宽核，不设为默认。该分支说明单接收路由的网格各向异性不能靠一次邻居选择修正解决，方向均衡也不等于形态自然。
* 有界 Catmull-Rom 平流已设为默认（`--advection-bilinear` 可对照旧插值）：16 点三次采样后钳制在原双线性四点最小／最大高度内，地层和物质剥蚀量共用同一有界回迹，不产生新极值。局部主山带核心 p50／p90 7.4°／15.1°→8.0°／17.6°，height `4ed86ac21b67fca3`、全平面 `d366adae0856675f`；东北 3.7°／12.3°→4.2°／14.1°，height `ad599c3f3a4fec1b`、全平面 `4a83ddc89a7e41c1`。两区湖泊 0.00%／1.66%，五项检查 PASS，区块 1024／1003 列均 0 失败；宽核和平行沟未被宣称解决。
* 三次平流部署版（500km／100m／stride 2）最高 4057.0m、湖泊 1.23%、highland／核心 p50 5.7°／5.8°（上一版 5.2°／5.1°），height `210a0d2c2c3386fe`、全平面 `5e9bee53127ed671`，峰值 3113.5MiB，五项检查 PASS，`macromc_app` 构建通过，全域图已目检。平流 2.064s→6.241s，是 16 点采样的额外成本；本次总生成 119.3s 与旧单次 178.9s 不构成受控加速对照。未重写部署缓存，缓存体积优化仍未开始。
* 当前交接基线：默认构造／地层管线和 D8 不变，平流已改为有界 Catmull-Rom；`MacroTerrainTrace` 与 `--diagnose` 可直接使用，`--advection-bilinear` 回到旧插值，`--flow-mode sd8` 仅为已否决默认化的诊断分支。当前代码、双区域检查、500km 部署网格检查及 `macromc_app` 构建均通过；未重写部署缓存，缓存体积优化未开始。
* 接续时的首要问题仍是东北 `(150000,-70000)` 宽高核和两区侧翼平行细沟，不是性能或缓存。先读 `macro_terrain_synthesis.cpp` 的 `EvaluateOrogen` 与 `tool/experiments/trace_northeast/integrated_uplift.png`：东北 3200m 以上累计抬升／剥蚀均值 3191.9m／46.8m，需设计山带尺度的次级构造抬升结构，让主谷在长期演化中定位。平行细沟不能只靠路由邻居选择修复。
* 暂时不要重复单调 K、扩散、routing jitter、平流 stride、平流速度或 sd8；这些对照已完成且未解决目标形态。断层剪切、整段速率差和低收敛带也因规则高脊／封闭湖被否决，不能原样恢复。低地湖泊全部位于 500–1200m，作为独立出口形成问题处理。
* 每个结构候选先跑主山带 `(-200000,150000)` 与东北两个 100km／100m／stride 2 域并目检晕渲图；只有两区形态都改善且水文不回归才改默认。采纳后再跑两区 `--checks`、500km／100m 全域 `--checks` 和 `macromc_app` 构建。局部域不能替代部署版水文边界验证，单次耗时不能当成加速比。
* 实验目录为 `tool/experiments/diagnose_*`、`diag_*`、`trace_*`、`cubic_*`，运行目录为 `cmake-build-relwithdebinfo/applications/macromc/worldgen/tool`。构建命令 `cmd.exe //c "reports\terrain_research\build_terrain_tool.bat"` 和 `cmd.exe //c "reports\terrain_research\build_macromc_app.bat"` 从仓库根目录执行。典型复现：`./macromc_terrain_tool.exe --preset local --center-x 150000 --center-z -70000 --stride 2 --no-cache --diagnose --export experiments/handoff_ne`。
* 后续：山带尺度运动学／侵蚀平衡、域外板块级外推、曲流河道、洞穴/植被/矿脉、气象模块消费气候代理图。Priority-Flood 仍单线程，靠 routing stride 摊薄，是剩余离线瓶颈。

### 动态天空盒渲染
### 验证GigaVoxel TFC逻辑
目前GigaVoxel已有VC逻辑，TFC首轮复用VC的精确几何、逐三角形材质和光栅/RT求值路径。
* TFC固定使用cold geometry，每chunk保留独立BLAS和RT instance。
* TFC按4×4×4 chunk划分PTLAS partition，最多64个chunk共用一个partition，覆盖128×256×128米。
* 后续单独讨论VC/TFC共存、LOD选择、renderer streaming和MacroMC命令契约。

### GigaVoxel 内存—显存流送与异步 RHI 基础设施
设计草稿：[gigavoxel_memory_streaming_rhi.md](../planning/gigavoxel/gigavoxel_memory_streaming_rhi.md)。

当前距离带为VC 0–128m、TFC 128–512m。第一版只流送cold TFC，近场VC保持驻留；host mesh与device payload分离，恢复时重新上传并重建BLAS，不做serialized BLAS缓存。

近期RHI工作：
* 普通资源退休已改为命令直接引用计数与per-queue timeline completion；每个RHICommand强制实现GetRetainedResources，不再按固定帧数销毁。
* RHIExecute支持显式直接资源列表，DLSS-RR的输入输出纹理由对应submission保活到GPU完成。
* PTLAS→BLAS由renderer专用约定管理：DeviceScene持有当前BLAS TRef集合，旧集合经Scene延迟销毁队列在前帧fence后退休，覆盖build和后续trace。
* acceleration structure property query、copy to/from memory与兼容性检查。serialize/deserialize要求compute-capable queue，第一版在graphics queue执行。
* 新增transfer queue角色，优先使用专用copy queue，缺失时回退graphics queue。
* 新增per-queue timeline semaphore、checkpoint waits/signals和跨queue资源退休。
* streaming buffer按需启用concurrent queue-family sharing。

2026-11-22 TFC流送主链路已落地：
* `AsyncStreamer`按checkpoint轮询传输完成，cold geometry/metadata/material/header在Ready后发布；pending payload不可见，替换和过期generation都有独立生命周期保护。正常流送不等待graphics/transfer queue。
* chunk record统一管理host mesh、current/pending payload、representation、generation和驻留状态。VC/TFC切换复用同一几何；hot VC进入TFC前先demote到cold。换出保留host mesh，靠近后异步恢复并重建BLAS。
* MacroMC使用visual范围加一圈mesh-only halo，worldgen在途任务限制为4096并持续按距离投递。静止时8575个registry envelope产生5445个renderer host record，外圈不再卡在`RequestMesh`。
* PTLAS在实例或partition减少时完整重建，空可见集释放旧PTLAS和BLAS引用；partition id通过free list回收。
* 已验证viewer整场景换出/恢复和恢复后的PathTracer；MacroMC跨group移动与远距离传送后均能重新收敛到5445个host record。`mc debug dump`输出VC/TFC、host/resident/pending字节数和逐帧流送计数。
* renderer GPU测试覆盖dedicated/fallback、换入换出、替换、过期上传、在途删除、hot demote和预算恢复；RelWithDebInfo与Debug均2/2通过，Debug RHI resource baseline一致。MacroMC streaming测试14项通过，AsyncStreamer与partition测试分别为2/2和8/8。
* 2026-11-22压力测试先复现了固定任务池耗尽：完成的mesh task被per-chunk `TaskGroup`长期持有。现在消费结果时释放任务句柄，重投递前替换旧group，并将mesh在途数限制为2048；17000次连续mesh回收回归通过。
* 同轮压测发现visual退到mesh-only halo后残留62条renderer host record。现在visual退出会立即排队删除host，registry仍按完整envelope执行grace unload；重新进入visual会标dirty并恢复mesh。
* 最终验证：RelWithDebInfo重复50轮、Debug重复10轮renderer GPU测试全部通过。MacroMC完成240次逐chunk移动、128次边界抖动和8轮远近传送，排空后恰好5445条host record、830条resident record，uploading和各类pending均为0；未出现device-lost、PTLAS、queue-family或上传错误。meshing测试15项通过，应用已关闭。
### 启用Macromc，修复chunk id bug（需要自己分配渲染器上的global chunk id）
如题，因为LFC chunk直接用3d viewer测试估计是吃不住了，得正式启用macromc。
### 为Macromc增加简单 block place / block destroy 功能
测试chunk update streaming全线跑通

### GigaVoxel VC区块光栅迁移至task - mesh shader（per-subchunk culling + subchunk -> multiple meshlets）
这是后面大规模GPU-driven culling的前置
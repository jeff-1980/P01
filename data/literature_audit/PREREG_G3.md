# r42 G3 预注册（描述性版；冻结于下载与编码之前，2026-11-18）

题目：力学超材料 / 点阵 / TPMS 论文的几何与仿真报告完整性（描述性估计 + TPMS 歧义的有限元后果）。G2 的政策对比已留档，不再做。冻结后不改；偏离写入 G3_RESULT.md。

## 0. 冻结前已知
- G1（n = 36）结果：L1 52.8%，L2 6.9%，L3 8.3%。本次的预期值以此为参考，但 G1 的 36 篇不复用。
- 冻结前只看过 OpenAlex 命中数量，没看过任何候选论文。

## 1. 样本
- OpenAlex works：`publication_year:2020-2026, type:article, open_access.is_oa:true`，标题+摘要检索式与 G1 相同（"mechanical metamaterial(s)" / "lattice structure(s)" / "lattice material(s)" / "lattice metamaterial" / "truss lattice" / "strut lattice" / "architected lattice" / "triply periodic minimal surface" / TPMS）。不限期刊。
- 取样：OpenAlex `sample=4000, seed=20261118`（固定种子随机样本），按 OpenAlex ID 排序后用 `random.Random(20261118)` 打乱，按打乱后的顺序逐篇处理。G1 已用的 36 篇 OpenAlex ID 一律剔除。
- 入选规则：(a) 切题：由我按标题+摘要判定，判定时不看全文。切题定义同 G1：主要对象是人工设计的点阵/桁架/TPMS/蜂窝/力学超材料结构，并且报告力学性质；综述、评论、纯电磁/声学/光学、晶格物理不算切题。(b) 能拿到正文 PDF：OpenAlex 列出的 OA 位置中，任一 pdf_url 能直接下载到有效 PDF 即可（出版社版或接收稿均可；预印本 submittedVersion 不算）；遇到人机验证、403 或付费墙就顺延，不绕过。
- 取到 200 篇入选为止。每个候选的排除或顺延理由逐条写入 candidate_pool.csv。
- 不分组。出版社、年份、正文是否有 Data availability 段，只做探索性分层。

## 2. 编码
- 手册：CODEBOOK_G2.md（G1 手册 + 随机结构规则 + 图中尺寸规则；SHA-256 3783568eb7bdc84c220b62dd078be7b6c6cf4bb45cec8540d90cf120ada4c1bf），再加一张逐项缺失清单（见 CODEBOOK_G3_items.md）。清单 12 项：单胞类型、单胞尺寸、壁厚或杆径、相对密度定义、单胞数量与边界、TPMS 水平集方程与取值约定（sheet / skeletal）、材料模型、软件版本、单元类型、网格尺寸、边界条件、载荷方式。每项取值：有 / 无 / 只在 SI / 不适用。
- 编码者：3 组 Claude Sonnet 子代理，每批 ≤ 8 篇，每批新开上下文；盲号 Q001–Q200 随机混排。给编码者的文本会删去期刊名、DOI、收稿/发表日期所在行（能删多少删多少）；PDF 原件仍提供，用来看图，所以期刊名和年份无法完全隐藏，这一点会在结果中注明。
- 合并规则同 G1：L1、L3 三票多数；L2 先按多数判是否有仿真，再在非 NA 票里取多数，1:1 平局记 0。清单各项取三票众数；三票各不相同时记"无"。
- **我的抽检：** 先从入选的 200 篇中用 `random.Random(20261120)` 抽 20 篇，由我独立编码 L1/L2/L3，写成 selfcheck_g3.jsonl，记下 SHA-256，**之后才启动任何编码者**。编码者的回报在我抽检完成前不会出现，因此抽检是盲的。一致率 = 60 个格（20 篇 × 3 项）中与多数结果一致的比例，NA 对 NA 算一致。

## 3. 质量闸
Fleiss κ(L1) ≥ 0.6，且抽检一致率 ≥ 80%。不过闸 → 可修复（修改手册措辞后重编码）。

## 4. 判定（合计，95% Wilson 区间）
- **通过：** L2 的 95% CI 上限 ≤ 25%，或 L1 的 95% CI 上限 ≤ 60%；同时质量闸通过。
- **判死：** L1 ≥ 80% 且 L2 ≥ 40%。
- **其余：** 可修复，最多 2 次。
- **加分项（不影响通过与否）：** 有限元算出的模量最大/最小比 ≥ 1.2。
- **预期（事先写明）：** L1 45–65%，L2 3–15%，有限元比值 1.1–2.0。

## 5. 有限元歧义（纯模拟，不影响判定）
- 结构：gyroid、diamond；名义相对密度 20%、30%。
- 变量：sheet 与 skeletal 两种约定；水平集取值是"按体积分数反算 t"还是"按壁厚近似式换算 t"；单胞数量 2³、3³、4³；周期边界（RVE 均匀化）还是平板压缩（上下面受约束、侧面自由）；网格分辨率两档。
- 模型：线弹性，E_s = 1（归一化），ν = 0.3。体素六面体网格。求解器为 CPU 有限元，具体用哪个取决于 jeff 的决定（scikit-fem 或自写 numpy/scipy 求解器），版本号写进结果。先做校核：实心立方体单轴压缩，算出的模量应等于输入值，误差 < 1%。
- 输出：fe_ambiguity.csv（每个组合一行）。对每个名义设计（结构 × 相对密度）报告等效杨氏模量的最大值/最小值之比。

## 6. 产出
D:\audit_data\_baseline_r42_g3\：PREREG_G3.md、CODEBOOK_G3_items.md、candidate_pool.csv、coding_1.csv、coding_2.csv、coding_3.csv、coding_majority.csv、item_missingness.csv、selfcheck_g3.jsonl（及其哈希）、fe_ambiguity.csv、G3_RESULT.md。

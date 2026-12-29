# XCA 多帧去背景与冠脉断点修复

实验只涉及 512 × 512 的 XCA 序列，沿用已有 RPCA-UNet 权重，不训练新网络。单独评估了静态背景估计、血管定位和二值分割补线。数据集没有骨骼独立真值，血管 AP 无法证明选择性去骨成功。

## 只用原片运行

在仓库根目录执行。需要 Python 3、NumPy、OpenCV、SciPy、scikit-image。评测还需要 scikit-learn，网络推理另需 PyTorch 和原项目依赖。原片按 ori_1.png 至 ori_N.png 编号，8 位灰度，暗血管，至少 3 帧，输出目录须新建。

```bash
python xca_v2/src/test_maskless.py
python xca_v2/src/xca_multiframe_repair.py /path/to/sequence /path/to/new_result
```

可选参数 `--scores /path/to/chunk.npz` 接收预训练模型输出的 vessel_cont（T × 512 × 512，0–255 标度）和从 0 开始的连续 frame_ids。输入可只含原片。默认 load_sequence 不读取参考血管或背景，评测和离线诊断显式开启 with_reference。全序列中值和双向邻帧会用到未来帧，属于离线方法。

- temporal.npz 保存配准平移、去漂移的有符号残差、血管检测分数和原片估计的视野。登记失败时回退到原坐标。分数与原始灰度减影分开保存。
- median.npz 保存多帧方法的候选补线。提供网络输出时，rpca.npz 从固定 S > 55 分割出发，按端点方向、短路径、原片对比度和邻帧证据筛选。只新增像素，不移除原分支。
- rpca_confirmed.npz 进一步要求至少一个邻帧的原始预测在光流映射后有连续路径，并检查正反流一致性。建议优先查看这个版本。每个 NPZ 的 before、added、after 分别是原分割、新增像素、两者并集，路径 JSON 采用 [y,x]。补线为单像素候选中心线，不推断真实管径或三维分叉关系。

## 复现基准

沿用仓库原有目录结构。准备合法可用的 datasets/RPCA_XCA_test 下四个序列，以及 repos/RPCA-UNet 中的上游源码和原始 Results 权重。使用干净的 xca_v2/outputs 目录，旧版对照依赖原仓库 outputs/rpca_unet 中与匹配窗口对应的历史预测。历史输出若未随仓库分发，须先按旧流程还原。图像、缓存、权重和逐帧输出请仅在本地使用。

```bash
# 只推理，无需参考标注。CPU 运行耗时较长。
python xca_v2/src/run_matched.py
# 以下为离线评测，需要参考标注
python xca_v2/src/xca_io.py
python xca_v2/src/test_thin_branch_metric.py
python xca_v2/src/baselines_xca.py --stage all
python xca_v2/src/evaluate_xca_v2.py --suite all
python xca_v2/src/eval_repair.py
```

可选的 rpca_bn_ablation.py 用于已标注样本的开发诊断。推理固定使用 author_batch_stats、反射填充和加权拼接，冻结模型参数。勿把 S 当作定量衰减。独立部署输入中无需参考图、预先选定的空白帧或外部掩膜。

## 本次实测

下表 AP 为有效视野内逐帧血管像素 AP 均值。两组数据的范围不同，只能在同一行比较。完整的 13 项基准汇总见 [leaderboard.csv](leaderboard.csv)。LOSO 的阈值用其余序列标注校准，补线评测使用固定阈值。细支按完整参考中心线与半径不超过 2 像素区域的交集定义，再限制有效视野。

| 范围 | 时间中值 | 多帧校正与暗线加权 | 旧网络 S | 修正网络 S |
|---|---:|---:|---:|---:|
| 4 段共 277 帧 | 0.4211 | 0.4846 | 未测全量 | 未测全量 |
| 同窗 80 帧 | 0.5899 | 0.6733 | 0.2266 | 0.8329 |

网络另跑了一段重叠尾窗以覆盖 538 的所有 32 帧，不计入 80 帧。网络 S 在参考区域与灰度衰减的相关系数仅 0.1753，背景减原片为 0.7840。

| 80 帧固定阈值 | 连线 | 全路径命中且两端同区 | 完全未命中 | 其余 | clDice |
|---|---:|---:|---:|---:|---:|
| 原分割 | 0 | — | — | — | 0.688590 |
| 短缺口候选 | 40 | 28 | 9 | 3 | 0.688795 |
| 邻帧复核后 | 23 | 16 | 4 | 3 | 0.688733 |

邻帧复核后 17 帧发生变化，14 帧 clDice 升、3 帧降，新增 94 像素中 79 个在参考血管内。严格复核减少了完全未命中的连线，也丢掉 12 条有标注支持的候选。规则在 416 上诊断，后续又依据四段汇总错误加入邻帧复核。这些结果属于探索性分析，尚无独立外部验证。二维命中不能确定解剖连接正确性。

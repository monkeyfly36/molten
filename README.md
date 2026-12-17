# Sc 掺杂金红石 RuO₂：CHGNet 结构预筛

本项目使用 CHGNet 优化预先构建的 Sc 替位 RuO₂，并可选地在 633.15 K（360 °C）运行固定晶胞 NVT 分子动力学。2×2×3 超胞含 24 个 Ru 位点、48 个 O 位点。默认扫描 Sc/Ru 位点比例 0、8.33、16.67、25、33.33、41.67、50%，每个非零浓度对无氧空位与每 2 Sc 配 1 氧空位两类模型各采样 3 个排布，共 37 个构型。

这不是 RuCl₃·xH₂O、ScCl₃ 在熔融 NaNO₃ 中的反应模拟。CHGNet 结果不能直接当作最高实测固溶量；尤其 Sc³⁺/Ru 价态、氧空位和竞争相的能量排序需要 DFT 校验。

## 安装和运行

使用现有 conda `solar` 环境（Python 3.11）。本机已确认该环境包含 CHGNet 0.4.2、ASE 和 PyTorch：

```bash
cd /Users/hezhifei/Desktop/molten
conda activate solar
python -m pip install -r requirements.txt
python sc_ruo2_chgnet.py --dry-run
```

先在少量构型上做静态优化：

```bash
python sc_ruo2_chgnet.py --n-sc 8 10 12 --compensation vacancy --variants 3 --steps 0 --output chgnet_high_x
```

再对选中的浓度运行 MD。下例每构型 2000 步，时间步长 0.5 fs，即 1 ps；正式模拟可增加 `--steps`，并更换 `--seed` 重复：

```bash
python sc_ruo2_chgnet.py --n-sc 10 12 --compensation vacancy --variants 3 --steps 2000 --output chgnet_md
```

默认输出 `summary.csv`、每构型的 `relax.log`、`initial.extxyz`、`relaxed.extxyz`、`final.extxyz`，运行 MD 时另有 `md.csv` 与 `trajectory.extxyz`。可用 `--help` 查看全部选项。`--steps 0` 只做优化。

## 输出的特征描述符

所有距离采用周期性最小镜像；金属–氧配位的默认截断半径为 **2.4 Å**，可用 `--cn-cutoff` 修改。`relaxed_` 为静态优化后，`final_` 为 MD 最后一帧；仅优化时两者相同。

| 描述符 | 定义和用途 |
|---|---|
| `x_ru_sites` | Sc 占原 24 个 Ru 位点的比例，掺杂自变量。 |
| `relax_converged` | 最大原子力是否降至默认 0.05 eV/Å 以下；未收敛不能判定失稳。 |
| `metal_site_rms_A`, `metal_site_max_A` | Ru/Sc 相对理想金红石金属位点的周期性最小位移，分别为均方根和最大值；指示位点偏离。 |
| `sc_O_CN_mean`, `ru_O_CN_mean` | Sc–O、Ru–O 平均配位数；用于观察局部八面体环境变化。 |
| `metal_CN_lt4_fraction` | 金属配位数低于 4 的比例；提示严重欠配位。 |
| `oxygen_CN_3_fraction` | 三金属配位 O 的比例；与金红石氧子晶格连接方式比较。 |
| `metal_O_bond_mean_A`, `metal_O_bond_std_A` | 所有截断内金属–氧键长的均值和标准差；后者衡量局部畸变。 |
| `sc_CN_histogram` | Sc–O 配位数分布，避免平均数掩盖少数异常位点。 |
| `relaxed_energy_eV` | 优化后总能量；**不同化学计量之间不能直接比较**。 |
| `md.csv` 中的 `T_K`, `potential_eV` | 监测温度和势能随时间的变化。 |

判定骨架失稳需在多个排布、独立 MD 轨迹中看到持续的金属位点偏离与配位网络改变，并在冷却优化后仍保持重构；单个阈值或短时热涨落不足以确定临界浓度。当前脚本记录描述符，但不会自动宣称一个“最高掺杂量”。`relax_converged=False` 的构型应增加 `--max-relax-steps` 后重新计算。

## 从已有优化结构重复 MD

`repeat_md.py` 从 `relaxed.extxyz` 出发，对同一排布使用不同初速度。建议限制 PyTorch CPU 线程，避免当前 Mac 上默认多线程显著拖慢计算：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python repeat_md.py \
  --inputs chgnet_high_x/sc10_vacancy_v02/relaxed.extxyz chgnet_high_x/sc12_vacancy_v00/relaxed.extxyz \
  --seeds 101 202 303 --steps 2000 --save-every 100 --device cpu \
  --output chgnet_repeat_md
```

每条 2000 步为 1 ps。输出的 `summary.csv` 是每条轨迹的最后一帧；判断持续变化时应检查各目录的 `md.csv` 和 `trajectory.extxyz`，而非仅看最后一帧。

## 10%–70% 浓度趋势的一键脚本

原 2×2×3 超胞只有 24 个 Ru 位，无法精确表示 10%、20%、30%、60%、70%。`run_concentration_trend.py` 改用 **2×2×5** 超胞（40 个 Ru 位）；每 10% 对应 4 个 Sc 和 2 个氧空位。默认计算 10%、20%、30%、40%、50%、60%、70%，每档优化 3 个 Sc／氧空位排布，选择该浓度下**已收敛且能量最低**的排布，再以 101、202 两个初速度种子各做 2000 步（1 ps）MD。

```bash
cd /Users/hezhifei/Desktop/molten
conda activate solar
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_concentration_trend.py \
  --device cpu --steps 2000 --output chgnet_trend_10_70
```

这相当于 **21 次结构优化 + 14 条 MD 轨迹，共 28,000 MD 步**；120 原子级超胞的运行时间可能达到数小时或更久。`relax_summary.csv` 逐个优化写入，`selected_structures.json` 记录入选排布，`md/summary.csv` 逐条轨迹写入。再次执行会跳过已完成的结构优化，但 MD 会重新计算并覆盖同名输出；请为不同批次指定不同 `--output`。需要少量浓度试跑时使用 `--percent 10 20 --variants 1 --steps 100`。

不同浓度的总能量对应不同组成，不能直接横向比较。2×2×5 与原 2×2×3 超胞的绝对能量和位点偏移也不要直接混合拟合；趋势分析应基于本脚本统一超胞的结果。1 ps 只是一轮结构响应筛选，仍不足以确定真正的失稳浓度或实验固溶上限。

## Ru 4d 与 O 2p 带中心（需要 DFT PDOS）

CHGNet 不计算电子态密度，因此不能直接得到 d/p 带中心。`band_centers.py` 可生成 **0%、5%、…、70%** 共 15 个 2×2×5 金红石衍生模型；40 个 Ru 位中每增加 2 个 Sc 即增加 5%，氧空位按 2 Sc : 1 空位设置：

```bash
conda activate solar
python band_centers.py generate --output dft_band_centers
```

每个子目录的 `POSCAR` 是**未弛豫**的初始结构。需在同一套 DFT 设置下先弛豫，再做足够密的静态 DOS 计算，并保存包含投影 DOS 的 `vasprun.xml`。VASP 的 DOS 步骤需启用轨道投影（例如 `LORBIT=11`）；赝势、U 值、自旋和能量截断等参数须全浓度一致。将每个结果放回对应 `scXX_v00/vasprun.xml` 后执行：

```bash
python band_centers.py analyze --input dft_band_centers --output band_centers.csv --emin -10 --emax 5
```

脚本对所有 Ru 位的 d 投影、所有 O 位的 p 投影分别求和，再按位点数归一。带中心定义为 `∫E·PDOS(E)dE / ∫PDOS(E)dE`，能量先减去该构型的费米能级。结果同时给出 `[−10, +5] eV` 窗口的完整带中心和 `[−10, 0] eV` 的占据态带中心，并记录积分权重。不同窗口会改变数值，比较时必须使用相同窗口。多个排布可用 `generate --variants 3`，并分别计算 PDOS 后比较其差异。

# CircuitREA

**只剩生产包也能还原：任意 EDA 的生产包（Gerber + 钻孔 + BOM + 坐标）→ 物理网表、F1 证据链与可编辑嘉立创EDA `.eprj3` 原理图。**

不管原工程是 Altium、KiCad 还是 PADS 设计，只要手头留有生产包，CircuitREA 就能通过**纯铜皮几何连通性**提取、坐标自动校准、器件/料号映射和 `lceda-pro` CLI，还原出可编辑的 `.eprj3` 原理图，并输出带证据标注的电路原理解析报告。

> **使用声明**：本工具面向**自有历史工程恢复、开源硬件核验与教学分析**场景，所有解析与重建均在本地运行，不上传用户的生产包文件。请勿用于侵犯他人知识产权的非法抄板行为。

## 核心工程目标

1. **生产包 → 物理网表**：双层板生产包实现引脚–网络对 **F1 ≥ 98%**，**主路径完全基于铜皮几何**，不依赖任何专有侧文件。
2. **坐标自动校准**：优先使用 CPL 自带的 pin-1 坐标锚点求偏移，并穷举 0°/90°/180°/270° 旋转与镜像评分兜底，焊盘匹配率 **≥ 95%**。
3. **可编辑 `.eprj3` 原理图重建**：通过 `lceda-pro` CLI 按功能模块分区、使用网络标签重建原理图，导出网表与物理网表 **100% 等价**；BOM 器件由 AI 辅助映射立创商城料号。
4. **证据链驱动的 AI 原理解析**：AI 负责功能模块聚类、网络语义命名与电路原理报告，**每条结论均标注来源证据**；以原始网络名为基准统计多厂商模型的命名准确率。

## 方法：几何优先，飞针只做交叉验证

物理网表的**唯一来源是铜皮几何**（`.GTL` / `.GBL` 同层连通 + 电镀钻孔打通顶底层），配合 CPL 的坐标锚点把焊盘归属到器件。这条路径对任何 EDA 导出的生产包都成立，不需要设计数据库。

嘉立创EDA 还会在 Gerber 压缩包里附带一份 `FlyingProbeTesting.json`（飞针测试文件）。本工具**只把它当作独立交叉验证与坏包诊断证据**：

- `--probe cross-check`（默认）：若包内存在飞针文件，额外报告几何网表与飞针网表的 F1；两者冲突时明确报警，提示该生产包已损坏/不一致；
- `--probe ignore`：完全不读飞针文件，用于**诚实地度量纯几何路径**的准确率（验收数据即在此模式下测得）。

> 引脚编号规则：CPL 的 `Pad X`/`Pad Y` 是器件 **1 号焊盘**的精确坐标（实测残差 < 1 µm），据此锁定 pin 1；2 脚器件 pin 2 由“绕器件中心镜像”得出，多脚器件其余引脚按绕中心逆时针编号。无此锚点的生产包回退到纯几何规则 `infer_pin_numbers`。

## 实测结果（真实板）

| 板 | 说明 | 焊盘匹配率 | 纯几何 F1 |
| :--- | :--- | :--- | :--- |
| 示例工程_快速入门（官方双层板，33 器件 / 83 焊盘） | 用 CLI 导出干净生产包（`flyingProbeTestingFile: false`，包内**无**飞针文件） | **97.0%**（32/33，偏移 0.0000 mm） | **F1 = 0.9966**（P = 1.0000，R = 0.9932） |
| 呼吸灯板-555（26 器件 / 87 焊盘） | **损坏生产包**：其 `.GTL` 走线与自身焊盘坐标系不一致 | 100.0%（26/26） | F1 = 0.0463 → 正确判为**损坏包**并报警（非算法缺陷） |

快速入门板残余 2 对差异不是重建错误，而是该样例板**原理图与 PCB 本身不一致**（原理图把可调电阻的滑臂与一端短接并接到一个二极管，PCB 的网表却把它们分开）——用编辑器自身的 pad→net 数据核对可复现。

## 路线图

- [x] 接入 `eda-core` 共享底座（CLI 封装、网表比对引擎、Gerber 几何引擎）
- [x] MVP：真实双层板跑通 **纯几何** `生产包 → 物理网表 → F1 = 0.9966` + 交互式铜皮网络高亮查看页
- [x] CLI 自动重建分模块 `.eprj3` 原理图 + 100% 网表等价校验（官方双层板重开 `F1 = 1.0000`）+ 证据链解析
- [ ] 多源 EDA（KiCad / Altium）开源板实测与多模型评测

## 快速开始

```powershell
# 分析一个生产包目录，输出 report.json + 单文件交互式 viewer.html
python -m circuit_rea analyze `
  --prod-dir tests/data/quickstart_export `
  --out output/quickstart `
  --truth-json tests/data/quickstart_truth/netlist_truth.json

# 完全忽略飞针文件，度量纯几何路径
python -m circuit_rea analyze --prod-dir <包目录> --out <输出目录> --probe ignore

# 直接用真实工程导出真值网表（需要桌面端 lceda-pro 在运行）
python -m circuit_rea analyze --prod-dir <包目录> --out <输出目录> `
  --truth-eprj3 C:/Users/Admin/Documents/LCEDA-Pro/projects/呼吸灯板-555/呼吸灯板-555.eprj3
```

**输入目录只读**：生产包内的 ZIP 会被解压到系统临时目录，不会在 `--prod-dir` 旁写入任何文件。

生成真实板夹具的脚本（均只读打开工程副本）：

- `scripts/export_board_package.py`：导出 Gerber + 钻孔 + BOM + CPL + 真值网表（显式关闭飞针文件）；
- `scripts/capture_pad_truth.py`：采集编辑器侧的 pad→net 数据，用于核对残余差异的归属。

## 重建可编辑原理图与证据链解析

```powershell
# 把物理网表重建为真实可编辑的 .eprj3 原理图，并做「关会话→从磁盘重开→导出网表」的闭环验收
python -m circuit_rea analyze --prod-dir tests/data/quickstart_export --out output/quickstart --rebuild-sch

# 同时输出证据链校验过的功能模块分区与网络命名（explain.json）
python -m circuit_rea analyze --prod-dir tests/data/quickstart_export --out output/quickstart --rebuild-sch --explain
```

重建器（`src/circuit_rea/sch_builder.py`）按功能分区摆放器件、为每个网络画一条**真实导线**（并标注网络名），
并在写完 `waitForPersistReady` + `waitForAllDocsConsistent` 双屏障后销毁会话。验收不是看图，而是把工程
**从磁盘重新打开**再导出网表，与输入物理网表比对：`--rebuild-sch` 会把退出码卡在 `sch_f1 == 1.0` 上。

交付样例工程：`C:/Users/Admin/Documents/LCEDA-Pro/projects/crea-demo-quickstart`（官方快速入门板，33 器件 /
20 网络 / 216 段导线，重开实测 `F1 = 1.0000`）。测试期间创建的临时工程使用 `crea-test-` 前缀，
由 `tests/conftest.py` 在 teardown 自动删除，且带「必须是项目根目录直接子目录」与保护名单两道护栏。

解析器（`src/circuit_rea/ai_explain.py`）复用 `eda_core.eval.LlmAdapter`（不内置任何 API Key，无 Adapter 时
走确定性启发式）。每条结论强制携带 `evidence_pins` / `evidence_nets`，程序侧逐条比对物理网表：
引用了不存在的器件 / 引脚 / 网络的结论一律剔除并记入 `validation.dropped`，因此模型无法凭空造结论。

## 共享底座接入

本项目复用 `eda-core`（本地同级目录 `../eda-core`）的以下能力，开发期为可编辑依赖：

| 用途 | 来源 |
| :--- | :--- |
| 生产包 Gerber / 钻孔解析为 mm 制 `shapely` 几何 | `eda_core.geometry.parse_gerber` / `parse_excellon` |
| 物理铜皮连通性（同层相交 + 电镀孔打通顶底层） | `eda_core.geometry.extract_copper_nets` |
| 板框中心线、叠图渲染与孔心偏差 | `eda_core.geometry.centerline_outline` / `render_overlay_png` |
| 标准化网表模型与引脚–网络对 **F1** | `eda_core.netlist.*` |
| 无头打开 `.eprj3` 导出真实网表（基准真值） | `eda_core.netlist.export_netlist_from_project` |

安装：

```powershell
cd e:\geminiworker\eda-core; python -m pip install -e ".[dev]"
cd e:\geminiworker\circuit-rea; python -m pip install -e ".[dev]"
```

## 开源协议

MIT License
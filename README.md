# CircuitREA

**只剩生产包也能还原：任意 EDA 的生产包（Gerber + 钻孔 + BOM + 坐标）→ 可编辑嘉立创EDA `.eprj3` 原理图与证据链分析。**

不管原工程是 Altium、KiCad 还是 PADS 设计，只要手头留有生产包，CircuitREA 就能通过几何连通性提取、坐标自动校准、器件/料号映射和 `lceda-pro` CLI，还原出分模块的可编辑 `.eprj3` 原理图，并输出带证据标注的电路原理解析报告。

> **使用声明**：本工具面向**自有历史工程恢复、开源硬件核验与教学分析**场景，所有解析与重建均在本地运行，不上传用户的生产包文件。请勿用于侵犯他人知识产权的非法抄板行为。

## 核心工程目标

1. **生产包 → 物理网表**：双层板生产包在 3 个开源参考板上实现引脚–网络对 **F1 ≥ 98%**。
2. **坐标自动校准**：自动穷举 0°/90°/180°/270° 旋转与镜像并评分对齐，焊盘匹配率 **≥ 95%**。
3. **可编辑 `.eprj3` 原理图重建**：通过 `lceda-pro` CLI 按功能模块分区、使用网络标签重建原理图，导出网表与物理网表 **100% 等价**；BOM 器件由 AI 辅助映射立创商城料号。
4. **证据链驱动的 AI 原理解析**：AI 负责功能模块聚类、网络语义命名与电路原理报告，**每条结论均标注来源证据**；以原始网络名为基准统计多厂商模型的命名准确率。

## 与已有工具的差异

- 面向**没有原原理图**的场景：从零重建可编辑 `.eprj3` 原理图与原理报告（而非仅拿生产包与已有原理图做比对）。
- 全流程基于确定性几何网表与证据链约束，避免纯大模型看图瞎编。

## 路线图

- [x] 接入 `eda-core` 共享底座（CLI 封装、网表比对引擎、Gerber 几何引擎）
- [ ] MVP：1 块 OSHWHub 开源双层板跑通 `生产包 → 物理网表 → F1` + 交互式铜皮网络高亮查看页
- [ ] CLI 自动重建分模块 `.eprj3` 原理图 + 100% 网表等价校验
- [ ] 多模型评测与 ≥ 3 个可运行完整验收样例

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

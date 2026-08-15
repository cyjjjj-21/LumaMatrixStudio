# Luma Matrix Studio

一个面向 Windows 与 macOS 的桌面工具：把 CSV 数值矩阵复原为灰阶图，并在用户指定的 linecut 或矩形 ROI 内分析一维 FFT、二维 FFT、二维自相关和局部纹理。

## 已实现

- 拖放或文件对话框载入 `.csv` / `.txt`
- UTF-8、UTF-8 BOM、带 BOM 的 UTF-16；逗号、分号或 Tab 分隔
- 严格检查空单元格、不规则行、非数字、`NaN`、`Inf` 与资源上限
- 两遍流式解析：先校验尺寸，再直接填充预分配数组，避免 bytes/文本/列表/数组多份常驻
- 灰阶图缩放/平移、当前 linecut 叠加显示
- 纵向“第 n 列，从上到下第 m…l 个像素”
- 横向“第 n 行，从左到右第 m…l 个像素”
- 原始 linecut、FFT 频谱、严格确认峰、人眼可见候选峰与周期性结论
- 可拖动且与数值框双向同步的矩形 ROI；三种二维模式共享同一边界
- 2D FFT 频谱热图、最多 5 个去共轭明显频点、周期与条纹方向
- 2D 自相关 lag 热图、重复位移向量与相关系数
- Local texture 的局部主周期、条纹方向和置信度切换图层
- 线程化 CSV 读取和分析；支持取消，关闭时协作停止，载入失败时保留上一份有效矩阵
- PNG 分析视图导出、确定性演示矩阵、应用级错误日志
- Windows x64、macOS Intel、macOS Apple Silicon 的 GitHub Actions 打包
- 打包后二进制 `--self-test`，验证 CSV、索引和 FFT 依赖完整性
- 打包后二进制 `--gui-smoke-test`，验证 Qt 平台插件、图像和频谱实际渲染

## CSV 约定

CSV 没有表头，每个格子是一个有限实数亮度值：

```csv
0,32,64,96
16,48,80,112
32,64,96,128
```

- 第一行对应图像顶部，第一列对应图像左侧。
- 每格复原为一个灰阶像素，语义为 `R = G = B = value`。
- `[0, 255]` 内的数据按真实 8-bit 灰阶范围显示。
- 负数或大于 255 的原始值允许载入，预览会按数据最小值/最大值自动映射，并在界面标明；FFT 始终使用未映射的原始 `float64` 值。
- 界面所有编号从 1 开始，起点与终点都包含。
- 文件上限 512 MiB、矩阵上限 16,777,216 格，可完整容纳 4096×4096 矩阵。
- 原始矩阵按 `float64` 保存，4096×4096 约占 128 MiB；运行时还需为预览和分析保留额外内存。

可直接试用 [`examples/periodic_matrix.csv`](examples/periodic_matrix.csv)。载入后选择纵向第 1 列、像素 1 到 32，可以看到约 `0.125 cycles/pixel`（周期约 8 pixels/cycle）的主峰。

## 矩形 ROI 约定

二维分析只使用用户定义的矩形 ROI，不会静默把全图当成唯一边界。四个输入字段分别是左列、右列、上行、下行，全部为 **1-based、两端包含**。例如 `左列 11 / 右列 50 / 上行 9 / 下行 48` 会严格提取原始矩阵的 `matrix[8:48, 10:50]`，尺寸是 `40 × 40`。分析始终从原始 `float64` 矩阵切取；屏幕上的降采样预览不参与计算。

“全图”会把 ROI 重置为整张矩阵，但界面会明确提示它包含外围边界。对于带圆角、边框、夹具阴影或无效外围像素的图像，应拖动琥珀色矩形或输入坐标，把 ROI 内缩到真正需要研究的区域。首版只支持矩形 ROI，不把它描述为任意形状 mask。

## FFT 规则

1. 对 linecut 做线性去趋势。
2. 乘 Hann 窗。
3. 使用至少 `4 × N` 的下一次幂长度做零填充，再计算单边 `rFFT`。零填充仅让谱线更平滑，不提升真实分辨率。
4. 排除 DC 以及不足两个完整周期的频率。严格确认层对少于 8 个完整周期的低频分量提高解释方差门槛；局部候选层要求至少 8 个周期，因为更短记录无法提供足够的两侧局部背景。
5. 以局部极大值、稳健全局噪声底、峰两侧较高的局部背景、突出度、主瓣功率占比和主瓣间距共同初筛。再用 lag-1 预白化后的局部谱检查，抑制缓慢变化或有色噪声的宽峰。
6. 廉价门控和主瓣去重后，最多只对 64 个 shortlist 频率做预白化正弦/余弦回归，避免长 linecut 对每个噪声极大值重复扫描全序列。满足高解释方差门槛的频点以琥珀色“确认峰”显示，并可支持周期性结论。
7. 对于频谱上窄而清楚、但绝对幅值或单独解释方差较低的弱分量，排除峰主瓣后比较两侧局部频带的中位背景，再使用随样本数校准的经验门槛和局部突出度筛选，作为青色空心“候选峰”显示。候选层不设用于确认周期性的全局功率占比或解释方差门槛，只保留随样本数缩小的数值泄漏保护线；它帮助覆盖人眼可见的局部结构，但不会被表述为已经确认的周期性。表格中的“局部 SNR”也是相对该局部背景计算。
8. 两层频点共用主瓣去重，合计最多显示 5 个；两层都未通过时明确显示“未检测到明显周期”。

频率单位固定为 `cycles/pixel`，周期单位固定为 `pixels/cycle`。该结论是工程启发式显著性判断，不是统计学证明；“确认峰”表示可靠的频谱周期结构，不证明信号具有固定相位锁定。少于 16 个像素不计算 FFT，16–31 个像素会显示低可信度提示；局部候选层至少需要 64 个像素，较短数据只报告通过严格门槛的确认峰，避免局部背景样本不足导致密集误标。

单次 FFT 最多处理 262,144 个连续像素；这一上限把 4× 零填充后的原生 FFT 内存和关闭等待时间限制在可控范围。更长的行/列仍可载入和预览，请在界面中缩小 linecut。

## 二维分析规则

三种模式都先检查 ROI 尺寸、像素上限、有限值和常量/近常量输入。宽和高均至少为 32 像素；单次二维 ROI 最多 8,388,608 像素。该上限用于约束原矩阵之外的窗函数数据、实数功率谱和原生 FFT 临时内存；结果传回 GUI 前会降采样到每轴最多 1024 点，不会把全分辨率复频谱长期留在界面中。

坐标统一为：`x = 列方向，向右为正`；`y = 行方向，向下为正`。频率 `fx / fy` 的单位均为 `cycles/pixel`。方向角从图像右方开始顺时针增加，并折叠到 `[0°, 180°)`；“条纹方向”与频率波矢垂直。没有物理像素间距元数据时，软件不会把结果伪装成 Hz、毫米或其他物理单位。

### 2D FFT

1. 用安全缩放避免极大或极小有限值溢出。
2. 去除二维平面趋势，并乘行列可分离的 Hann 窗。
3. 用 `rFFT2` 计算二维功率谱；排除 DC 和 ROI 内不足两个完整周期的频率。
4. 通过局部极大值、稳健噪声底、主瓣功率占比和主瓣去重筛选候选。
5. 共轭频点只作为一个周期分量报告；最多显示 5 个。表格给出 `fx / fy / 周期 / 条纹方向 / SNR`。

### 2D 自相关

软件对去趋势、加窗后的 ROI 计算归一化循环二维自相关，中心 `(0, 0)` 对应零位移。表格中的 `(Δ列, Δ行)` 是带符号像素位移，`Δ行 > 0` 代表向图像下方移动。由于采用循环自相关以控制大 ROI 的内存峰值，靠近半幅尺寸的 lag 应谨慎解释；选择避开无效边界的 ROI 仍然很重要。

### Local texture

Local texture 用重叠方窗逐块执行同样的 2D FFT 峰识别。用户只需设置窗口尺寸和步长；窗口不得大于 ROI，每次最多 1024 个 tile。结果可切换为主周期、条纹方向或置信度图层。没有可靠频点的 tile 使用 `NaN`，显示为透明，不会用“周期 0”伪装成有效测量。tile 之间按顺序检查取消请求。

上述三种二维结果与一维 FFT 一样，属于工程启发式特征检测，不是统计学证明或材料性质的最终结论。强边缘、窗口长度不足、多个相近分量、非平稳结构和噪声都可能影响结果；应结合 ROI、原图和多种模式交叉判断。

## 本地运行

推荐 Python 3.12：

```bash
python -m venv .venv
```

macOS / Linux：

```bash
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m luma_matrix_studio
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m luma_matrix_studio
```

运行测试和无 GUI 自检：

```bash
python -m pytest
python -m luma_matrix_studio --self-test
QT_QPA_PLATFORM=offscreen python -m luma_matrix_studio --gui-smoke-test
```

生成可复现的弱纹理选峰对照图与 JSON 结果：

```bash
python scripts/generate_peak_selection_review.py
```

输出位于 `build/peak-selection-review.png` 和 `build/peak-selection-review.json`，覆盖弱多频、局部安静频带、慢漂移、彩色噪声注入，以及纯彩色噪声和纯白噪声负对照；任一注入参考未覆盖或负对照被标注时，脚本会以非零状态退出。

## 本地打包

[PyInstaller 不是交叉编译器](https://pyinstaller.org/en/stable/usage.html)：Windows 包必须在 Windows 构建，macOS 包必须在 macOS 构建。

```bash
python scripts/generate_icon.py
pyinstaller --noconfirm --clean packaging/LumaMatrixStudio.spec
```

输出：

- Windows：`dist/LumaMatrixStudio/LumaMatrixStudio.exe`，其旁边的依赖目录必须一起分发。
- macOS：`dist/LumaMatrixStudio.app`。

项目采用 `onedir` 打包，避免大型 Qt 应用每次启动都临时解包。macOS `.app` 也遵循 [PyInstaller 官方对 windowed onefile bundle 的限制说明](https://pyinstaller.org/en/stable/usage.html#building-macos-app-bundles)。

## GitHub Actions 构建

将工程推送到 GitHub 后，打开 **Actions → test-and-package → Run workflow**。成功后会得到三个带 SHA-256 文件的 artifact：

- `LumaMatrixStudio-Windows-x64`
- `LumaMatrixStudio-macOS-Intel`
- `LumaMatrixStudio-macOS-Apple-Silicon`

CI 使用 GitHub 当前提供的 [Windows 与 macOS runner](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)，每个平台先运行测试，再构建并执行冻结包自检。

默认 CI 产物未签名。Windows 正式公开发布建议增加 Authenticode 签名；macOS 正式公开发布需要 Developer ID、hardened runtime、公证与 stapling，否则系统可能显示未知开发者提示。签名密钥只应放在受保护的 GitHub Actions secrets 中，并限制在 tag/release 工作流使用。

## 工程结构

```text
src/luma_matrix_studio/
  analysis.py      linecut、1D/2D FFT、自相关与局部纹理核心
  csv_io.py        受限、严格的 CSV 解析
  app.py           PySide6 桌面界面与后台任务
  theme.py         统一视觉主题与运行时图标
  self_test.py     源码/冻结包共用自检
tests/              算法、CSV、GUI 冒烟测试
packaging/          PyInstaller 构建定义
.github/workflows/  三平台架构 CI
```

## 已知发布边界

- 本工程不包含商业代码签名证书。
- 没有像素间距元数据，因此不把空间频率伪装成 Hz 或物理长度单位。
- 超过安全上限的矩阵需要先裁剪或拆分；原始 CSV 不会被软件修改。

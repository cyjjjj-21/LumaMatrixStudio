# Luma Matrix Studio

一个面向 Windows 与 macOS 的桌面工具：把 CSV 数值矩阵复原为灰阶图，从指定行或列提取 linecut，并用单边 FFT 识别、标注最多 5 个明显空间频点。

## 已实现

- 拖放或文件对话框载入 `.csv` / `.txt`
- UTF-8、UTF-8 BOM、带 BOM 的 UTF-16；逗号、分号或 Tab 分隔
- 严格检查空单元格、不规则行、非数字、`NaN`、`Inf` 与资源上限
- 两遍流式解析：先校验尺寸，再直接填充预分配数组，避免 bytes/文本/列表/数组多份常驻
- 灰阶图缩放/平移、当前 linecut 叠加显示
- 纵向“第 n 列，从上到下第 m…l 个像素”
- 横向“第 n 行，从左到右第 m…l 个像素”
- 原始 linecut、FFT 频谱、周期性结论与显著频点表
- 线程化 CSV 读取和 FFT；关闭时协作取消，载入失败时保留上一份有效矩阵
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

## FFT 规则

1. 对 linecut 做线性去趋势。
2. 乘 Hann 窗。
3. 使用至少 `4 × N` 的下一次幂长度做零填充，再计算单边 `rFFT`。零填充仅让谱线更平滑，不提升真实分辨率。
4. 排除 DC 以及不足两个完整周期的频率。
5. 以局部极大值、至少 10 dB 的稳健噪声底差、至少 6 dB 的局部突出度、主瓣功率占比和主瓣间距共同初筛。
6. 对候选频率做正弦/余弦回归，以解释方差和随样本数校准的假阳性门槛抑制白噪声误报；最低有效频率采用单侧边界规则。
7. 按幅值排序并去重，最多显示 5 个；没有通过阈值的峰时明确显示“未检测到明显周期”。

频率单位固定为 `cycles/pixel`，周期单位固定为 `pixels/cycle`。该结论是工程启发式显著性判断，不是统计学证明。少于 16 个像素不计算 FFT，16–31 个像素会显示低可信度提示。

单次 FFT 最多处理 262,144 个连续像素；这一上限把 4× 零填充后的原生 FFT 内存和关闭等待时间限制在可控范围。更长的行/列仍可载入和预览，请在界面中缩小 linecut。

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
  analysis.py      linecut 与 FFT 核心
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

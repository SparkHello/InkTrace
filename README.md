# 拾笔 · InkTrace 1.1

从一段短视频估算写字的轨迹，按笔画顺序给出单字候选。适合研究笔尖被遮住、只拍到笔杆的录像。支持同一视频中的多个字。每个字独立匹配，另有可关闭的唐诗联想，适合另行核对整句。

## 马上使用

- 使用 Windows x64 单文件版时，将程序置于有写入权限的本地文件夹，双击 **拾笔 1.1.exe**。启动工作目录会出现临时的 _MEI 运行文件夹，正常退出后自动清理。程序未做代码签名。
- 浏览器会打开一个只在本机访问的临时页面。把视频拖进去，或点 **体验双标记示例**。桌面版不需要额外安装 Python 或上传视频。
- 已有工程时，可只打开 **.ink.json** 回放笔迹。也可选中原片与对应工程，拖到程序图标或页面里，核对画面指纹、时间戳后一起查看。近景工程在重新分析时才重新测量笔杆。
- 浅色圆孔按动笔可试 **一键分析**。手动跟踪时，先选一个字的时间范围，再在同一帧点笔上的特征。建议把动作密集的长录像剪成短片。
- 遇到近距离拍摄的浅色小孔按动笔，程序会尝试识别笔尾、笔夹和杆身中线，利用静止背景校正手持镜头的移动。看到 **近景防抖** 后，核对 A 在小孔上、B 在杆身中线。点击倍率按钮切换到 1× 可恢复完整画面。手动定位时点 **重选** 可换回手动标点。
- 使用手机拍摄的 10 位视频，建议先让系统能在终端直接运行 ffmpeg 命令。信息栏显示 **高光保留** 时，使用独立解码和亮度映射保留白笔的明暗边缘。对带有 90° 整数倍旋转标记的高位深视频，先按原始方向缩放与编码预览帧，再根据显示方向转换坐标。没有外部 FFmpeg 时仍可用 OpenCV 读取支持的视频，过亮区域可能无法定位。
- 若能布置拍摄，在笔尾附近贴红点 A，朝笔尖方向再贴蓝点 B，二者尽量分开。保持两个标记可见。选 **彩色双点**，输入 A 到笔尖的长度除以 A 到 B 的长度。可点 **一键分析红蓝点**，也可以 **自动找红蓝点** 后添加纸面参照并单独分析。
- 候选区可叠加字帖、手工确认或自填汉字。**分笔复检** 对起止时间做半帧微调，比较首选的变化。重新分笔、删笔、拆笔、合笔和大部分参数改动可撤销。重新分析整段会替换旧结果，请先保存工程。
- 自动分析出五个或七个字且没有片段错误时，可用 **唐诗联想**。它仅在笔迹与本机选本有足够一致的证据时单独展示整句。确认某字会限制整句搜索范围。开关不会改变单字候选、分笔或确认状态。写的是无关单字时，可以直接取消勾选。
- 完整的中文操作指南在界面右上角和 [web/guide.html](web/guide.html)。使用右上角电源按钮可立即退出。关闭页面后，无活动任务的服务约四分钟后停止。

## 运行源码

这里只需 Python、NumPy 和 OpenCV。已在 Windows 11 x64、Python 3.14.6 和 requirements.txt 中列出的版本测试。使用支持对应依赖的 Python 版本。下面的命令在解压后的目录运行。首次安装依赖需要能够访问包源，或事先备好对应的 wheel 文件。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
~~~

也可以用随附的 start.cmd 启动已有的 Python 环境。视频界面及图片、字形均为本地资源，无远程字体和云端识别请求。

## 命令行和接口

可直接将本地视频或 .ink.json 工程拖到 Windows 程序图标上。命令行在源码版可显示进度。窗口版使用相同的参数，但不会在控制台打印进度。下例中的路径须替换成自己的文件。

~~~powershell
.\.venv\Scripts\python.exe app.py "片段.mov"
.\.venv\Scripts\python.exe app.py "片段.mov" "片段.ink.json"
.\.venv\Scripts\python.exe app.py --batch "短片.mov" --no-association --out "逐字.ink.json"
.\.venv\Scripts\python.exe app.py --batch "片段.mov" --out "片段.ink.json"
.\.venv\Scripts\python.exe app.py --batch "双点.mp4" --mode color --gain 2 --turn 0 --out "双点.ink.json"
.\.venv\Scripts\python.exe app.py --batch "片段.mov" --config "定位.json" --out "重算.ink.json"
~~~

- --turn 取 0、1、2、3，表示顺时针旋转 90 度的次数。省略时会按场景启发式推断，可在界面手动旋转。
- 默认 --mode barrel，按浅色圆孔笔尾估算。--mode color 要求 A 红 B 蓝，默认 --gain 2。自动分段只对建议片段计算。自动定位不可靠时会报告相关片段错误，不为失败片段填字。返回值 0 表示至少有一个分析结果，2 表示没有成功定位，1 表示处理异常。程序会拒绝覆盖已有的批处理结果，除非指定 --force。
- --config 接受一个单字跟踪配置、配置数组，或已有工程。以工程为输入时只读取定位参数，在给定视频上重新跟踪和分笔，不复制确认字或人工修正。仅限与视频画面、缩放、时间轴匹配的配置。
- --no-association 在批量计算中关闭整句联想。只要有自动分段报错，这次批处理也会跳过联想。
- --no-browser 关闭自动打开浏览器。--url-file 可将本次本机地址保存到指定路径供自动测试。该地址带本次会话的访问标记，请勿分享。

一份双点配置如下。示意数值仅供说明，使用时替换成真实定位值。

~~~json
{
  "mode": "color", "turn": 0, "start": 15, "end": 110, "ref": 50,
  "points": [[560, 130], [318, 250], [705, 446]],
  "gain": 2.0, "size": 1.0
}
~~~

start、end 为从 0 起算且包含两端的帧号。ref 为选择定位点的帧。坐标对应按视频方向解码、长边缩至最多 1,360 像素、再应用 turn 后的画面。原点在左上角，向右为 X 正向，向下为 Y 正向。双点模式的前两个坐标是 A、B。单点模式只要求 A。随后可附加一至两个固定的纸面参照点。跟踪模式支持 barrel、color、dual、direct、color1。barrel 的 diameters 为笔长与直径之比，focal 为焦距像素与画面短边之比。相关默认参数针对近景小孔按动笔估计。

也可在 Python 中调用计算模块。应在项目根目录运行，外部服务不参与计算。

~~~python
from pipeline import Video, automatic, project, encode
from pathlib import Path
v = Video("demo.mp4")
r = automatic(v, turn=0, mode="color", gain=2.0)
print(r["errors"])
for item in r["items"]:
    print([(x["char"], x["score"]) for x in item["candidates"]])
Path("trace.ink.json").write_text(encode(project(v, r["items"])), encoding="utf-8")
~~~

## 模块

| 文件 | 功能 |
| --- | --- |
| app.py、server.py | 本机界面、命令行、任务进度和取消 |
| media.py、highlights.py | 高光保留、读帧、时间戳、运动能量、可选的摩擦声线索和片段建议 |
| detect.py、colorseed.py | 在画面中找浅色笔尾或预先布置的红蓝标记 |
| tracking.py | 局部纹理与色块跟踪、短暂遮挡插值、纸面参照校正 |
| button.py、closeup.py | 近景小孔与笔夹检测、跨帧连续定位、分段 |
| camera.py、cylinder.py | 背景光流与稳像、圆柱姿态估算与笔尖投影 |
| barrel.py、pose.py、estimate.py | 杆身投影几何、局部亮度拟合、深度变化与外推 |
| strokes.py、penlifts.py、compare.py | 分笔、半帧插值、分笔敏感性和备选切分 |
| recognize.py、directional.py | 方向和曲率比较、等弧长采样、几何归一化、顺序匹配、相邻笔画调换及缺笔惩罚 |
| poetry.py | 根据各位置的几何证据查找五言或七言诗句，证据弱或矛盾时不显示 |
| pipeline.py | 可复用的分析、分段和工程序列化接口 |
| web/ | 原生 HTML、CSS 和 JavaScript，无需构建前端 |
| demo.py、tests/ | 从手工指定折线生成独立测试场景，笔尖可完全在画面外 |

## 工程与数据

.ink.json 以 inktrace-1 标识。video 记录文件名、视频属性、时间戳、强度摘要和可选的画面指纹。items 中每条是一个独立片段，config 保存跟踪参数，anchors 保存每帧的标记点。bounds 保存相对当前片段的落笔起止帧，允许半帧。tune 为形状参数。candidates 为候选，confirmed 为用户确认，alternate 可保存一套独立的对照测量。载入工程时使用坐标重新排序，确认字不参与逐字匹配。config.profile 为 closeup 时，程序通过近景图像自动寻找笔杆，points 用于标识测量结果。meta.strokeModel 根据可见杆身范围选择 detailed 或 limited。enableAssociation 控制唐诗联想，association 只保存符合条件的原文、作者与题名。读取时从笔迹重新计算联想。

base 和 vector 为纸面校正后的起点和偏移量。rawBase 和 rawVector 为校正前的量。双点估算的核心公式为 A + gain × (B − A)。圆柱模型中偏移量由姿态估算，默认 gain 为 1。轨迹校正还包括倾斜、纵向缩放、翻转和旋转。CSV 中每行对应一个原视频帧，落笔编号 0 表示不在落笔区间内，导出的是变换后且未按笔画单独平滑的坐标。分笔区间、候选等完整信息以 JSON 工程为准。

程序只监听 127.0.0.1 的随机端口。单个进程一次保存一个源视频。浏览器选择的视频会暂存于本机，正常读完后清除临时副本。视频预览保存在进程内存中。工程不含原始视频和音频，保留原文件名、笔迹、标记坐标和信号强度，因此仍可能包含个人信息。请只打开可信的本地文件。

## 适用范围

- 这是基于几何和运动的辅助工具。外观、笔长、镜头、透视、摇晃、手部遮挡和动作习惯会改变结果。笔尾相同的投影可对应不同的笔尖路径。没有色标也没有足够笔杆结构时，通常需要人工辅助。
- 有可用的外部 ffmpeg 命令时，工具尝试提取音频高频能量，不会上传文件。可独立解码视频时，无声音也能继续分析。噪声、语音和没有音轨都可能影响分笔。单文件包中不含独立 ffmpeg 命令行程序。
- 几何距离转换为 0 至 100 的相似度。首选与次选接近、首选分数低或跟踪质量差会提示人工核对。复检统计是参数扰动下首选出现的次数。两种数值均不具备概率含义，不能当作在新视频上的正确率。
- 浏览器导入上限 2 GB，最多 18,000 帧或约 620 MiB 预览缓存。一次自动分析最多 50 段，单字 3 至 2,400 帧，不超过 40 笔。每个工程最多 80 段。较长的录像请先截取。
- 浅色笔跟踪在两段真实短片上调试过，镜头、笔型和书写者变化后的准确率仍未知。短笔杆外推偏差较大。相似度接近时，半帧的切分变化也可能改变首选。tests 中的合成视频仅用于检查流程、极端遮挡、无声、抖动和时序，不等同于实际书写。

## 验证与重新打包

~~~powershell
.\.venv\Scripts\python.exe tests\test_offline.py
.\.venv\Scripts\python.exe tests\test_closeup.py
.\.venv\Scripts\python.exe tests\simulate.py
.\.venv\Scripts\python.exe tests\transfer.py
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe scripts\build.py
~~~

build.py 使用提供的图标、版本信息及许可证，生成 dist 目录下的单文件版。Windows 图标源在 scripts/icon.ps1。tests/test_offline.py 和 tests/test_closeup.py 运行无需视频文件的自动化测试，包含高光映射、转向、镜头移动、轨迹投影、分笔和联想。simulate.py 与 transfer.py 输出模拟结果，便于按字形观察误差。

## 字形和第三方组件

随附可直接使用的 9,574 字形中心线数据库 data/strokes.npz。源数据来自 [Hanzi Writer Data 2.0.1](https://github.com/chanind/hanzi-writer-data) 和 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)。字形版权 © 1999 文鼎科技开发股份有限公司。2026-12-13 提取中线、翻转 Y 轴、等弧长重采样并转成压缩整数数组。修改说明也写在数据文件的 NOTICE 中。字形数据及修改按文鼎公众授权书提供，可在其条件下自由使用、修改和再分发，无担保。

[授权书原文](data/ARPHICPL.TXT) · [简体中文](data/ARPHICPL-zh_CN.txt) · [组件声明](licenses/NOTICES.txt)

若需重建数据，请将 [上游原包](https://registry.npmjs.org/hanzi-writer-data/-/hanzi-writer-data-2.0.1.tgz) 保存在本机，再运行 python scripts/prepare_data.py 文件路径。脚本会校对固定的 SHA-512 摘要。工具本身不会联网下载。

可选的唐诗联想来自 [chinese-poetry 的《唐诗三百首》选本](https://github.com/chinese-poetry/chinese-poetry/blob/b8594f81a89752241442f2ce267d6f66f96704ee/全唐诗/唐诗三百首.json)。索引包含简化、断句和去重后的 3,173 句，保留选本所列的作者和题名。个别字句、署名或标题与其他通行版本可能有差异。数据 © 2016 JackeyGao，见 [MIT 许可](licenses/chinese-poetry.txt)。在 Windows 上保存该版本原始 JSON 后，可用 python scripts/prepare_poetry.py 文件路径 校验 SHA-256 并重新生成 data/verses.json。

## 许可

由 InkTrace 项目创作的源代码、界面与文档以 [MIT License](LICENSE) 发布。

第三方内容保持原许可：字形数据及修改依 Arphic Public License 提供；`data/verses.json` 源自 chinese-poetry，依 MIT 许可提供；依赖与打包组件的声明见 [licenses/NOTICES.txt](licenses/NOTICES.txt)。这些第三方内容不在本项目 MIT 许可的覆盖范围内。

# 小雏菊 Live2D Studio（54 层 Nano Banana 精细拆件）

**一张自设图 → 54 层像素级对齐 HD RGBA 拆件（Nano Banana）· 零 SDK 自研 WebGL2 引擎 · 纯本地 ARKit 52 隐私面捕**

- **在线体验（桌面 & 移动端 HTTPS）**：https://mycyg.github.io/daisy-live2d-studio/

---

## 核心特性

- **54 层超精细拆件（`zIndex 0..53`）**：
  - **9 层果冻眼 × 2（18 层）**：眼白 Stencil 蒙版、琥珀虹膜、主/次高光、暖金星星眼、上下睫毛、双眼皮褶皱、微笑闭眼。
  - **6 层 AIUEO + VBridger 口腔**：口腔内壁蒙版、舌头、上排牙齿、A/I/E 张口唇线、O/U 圆唇嘟嘴、闭口微笑。
  - **可独立摘戴的高视差眼镜**：细框眼镜架 + 半透明镜片微光反射，可在「图层」面板一键开关。
  - **11 层华丽洋装拆件**：蕾丝衬裙、奶油金纹百褶主裙、左右棕橙外裙片、深棕金扣束腰、金纹蕾丝披肩、胸前层叠荷叶边、腰间橙花长飘带与双层流苏、左右裙侧雏菊蝴蝶结与金流苏、领口缎面蝴蝶结、独立琥珀宝石胸针流光。
  - **多层卷发与发饰**：后发、左右侧卷发、前额刘海（带动态投影 + 透眉/透眼）、顶部高弹卷翘呆毛、金黄雏菊发饰。
- **Physics3 耦合多段摆锤物理**：10 组耦合摆锤驱动卷发、呆毛、雏菊发饰、2D 果冻眼高光晃动、外眼角睫毛微颤、多层洋装裙摆与腰间飘带流苏。
- **纯本地隐私面捕与语音口型**：离线打包 MediaPipe Face Landmarker（ARKit 52）+ One-Euro 自适应滤波 + 隐私点云模式 + 麦克风音捕 + TTS 语音朗读口型同步。
- **单图层 50%–500% 独立放大预览**：点击「图层」面板中任意缩略图即可在灯箱中缩放检视并下载单层 PNG。

## 本地运行

```bash
npm install
npm run dev
```

构建离线自包含静态产物：

```bash
npm run build
```

## 致谢与协议

- 引擎架构与 Studio 交互设计参考自开源项目 [Misakago/langcore-live2d-studio](https://github.com/Misakago/langcore-live2d-studio)。
- **导入 [LivLiv Player](https://github.com/livliv-dev/player)**：打开[在线导入页](https://livliv-dev.github.io/player/example/import.html)，点 **Pick Folder** 选择本仓库的 `public/model/` 文件夹，或将该文件夹压缩为 ZIP 后点 **Pick File** 选择压缩包。请保留 `rig.json` 和同级 `parts/` 目录下对应的 54 张 PNG。单独导入 `rig.json` 无法加载模型。
- 本项目源代码遵循 [GNU AGPL-3.0](./LICENSE) 开源协议；第三方 MediaPipe 资产遵循上游 Apache-2.0 协议。

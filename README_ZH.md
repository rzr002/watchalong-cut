<p align="center">
  <img src="docs/assets/hero-banner.png" alt="watchalong-cut — 零漂移影视陪看拉片 AI Agent Skill 与流水线" width="100%"/>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-v0.1.0-0F766E?style=flat-square"/>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-18181B?style=flat-square"/>
  <img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.12-1D4ED8?style=flat-square"/>
  <img alt="Tests" src="https://img.shields.io/badge/pytest-20%20passing-0F766E?style=flat-square"/>
  <img alt="Sync" src="https://img.shields.io/badge/音画漂移-253段实测%200.000s-D97706?style=flat-square"/>
</p>

---

# `watchalong-cut`

**在 Apple Silicon 上把整集美剧或电影自动粗剪成零漂移、零剧透的陪看拉片草稿，全程免开 Premiere / 达芬奇。**

`watchalong-cut` 是从三轮完整 `33–41 分钟` 成片实战（`v1` → `v2` → `v3`）里沉淀出来的开源 **AI Agent Skill** 与 Python/FFmpeg 工程流水线：保留 **50–70% 高能原片演技**，搭配 **30–50% 考据解说**、手机可读大字 X-Ray 卡片、平台合规滤镜、本地 Apple Silicon 拟真配音，以及支持单段秒级重渲的离线审片台（`review.html`）。

---

## 自动化影视解说最常踩的 4 个真坑，我们逐个用代码堵死了

很多 AI 剪辑脚本跑 15 秒 Demo 看起来很美，一旦上 40 分钟整集立刻原形毕露。这套 Skill 的每一条规则都来自真实翻车后的工程复盘：

| 实战踩到的坑 | 实测根因 | `watchalong-cut` 的确定性解法 |
| :--- | :--- | :--- |
| **播到第 41 分钟音画漂移 `-505 ms`** | 331 段独立 AAC 编码拼接时，每段视频对齐 30fps 整数帧而音频保留浮点 AAC 帧长（单段最差 `-51 ms` + 起始 `+21.3 ms` 延迟）；对 `44.1 kHz` 片源直接 `asetrate=48000` 还会悄悄加速 `+8.8%`。 | **Split-Master 音画分离引擎**：每段锁死整数 `30/1` 帧与精确 `1,600` 采样 PCM（`48 kHz`），升调前强制 `aresample=48000`，Python `wave` 逐字节无损拼 WAV，最终只做一次 AAC 封包。 |
| **第 4 分钟就把结局剧透光** | 大模型默认按“看过全集的影评人”写稿，人物还没出场先报大名，道具刚露面就提前剧透第二次、第三次高潮回收。 | **初次观看零剧透门禁**：配音前运行 `_assert_zero_spoilers()` 断言，任何提前泄露的角色名或后段剧情词直接报错拦截，绝不浪费 15 分钟合成废音频。 |
| **手机上根本看不清画面小字** | `15px` 长段文字卡片、角落长网址和 PPT 式要点列表在 6 寸手机屏上糊成一团，定格画面底部还会透出原片双语字幕。 | **手机端大字极简规范**：X-Ray 卡片改用 `36px` 粗体标题 + `25px` 单行短句（≤16 字），展板最多 3 条 `40px` 关键词；`crop_anchor_y: 0.85` 护头护字幕，VO 与定格同步加暗色字幕遮罩。 |
| **免费云端配音播音腔太重** | `edge-tts` 听 3 分钟还行，连续听 35 分钟机械朗诵感明显，且本地 TTS 缺少词级时间戳。 | **本地 MLX Qwen3-TTS（`scripts/qwen3_tts_batch.py`）**：按段 SHA-256 缓存、`-15 LUFS` 播客母带处理，并用 20 ms 波形静音谷值自动对齐单行字幕。 |

---

## 视觉预览（100% 纯合成演示数据 + 真实实测指标）

### 1. 实测同步对比：逐段 AAC 拼接 vs. Split-Master 架构
以下数据直接取自 Apple M4 上两轮 36–41 分钟整集实跑的 `ffprobe` 与音频互相关验收（253 段实测 `66,131` 帧一帧不差，前中后三点互相关偏移分别为 `+0.00 ms`、`+0.00 ms`、`+0.38 ms`）。

<p align="center">
  <img src="docs/assets/demo-split-master.png" alt="实测音画同步对比：-505ms 漂移 vs 0.000s Split-Master 零漂移" width="98%"/>
</p>

### 2. 手机可读大字叠层 + 离线分段审片台（`review.html`）
由 `watchalong-cut` 在纯合成无版权测试素材上直接生成，零外部 CDN。浏览器打开 `review.html` 即可点击任意时间点跳播、核对合规标签，并一键复制单段 `--rerender-seg` 命令。

<p align="center">
  <img src="docs/assets/demo-studio-and-overlay.png" alt="手机可读大字 X-Ray 叠层与离线浏览器审片台截图" width="98%"/>
</p>

---

## 六阶段架构

```mermaid
flowchart LR
    A["本地片源 + episode_spec.yaml"] --> B["s01 媒体入库<br/>5.1 FC 中置抽对白<br/>480p 代理 + 字幕"]
    B --> C["s02 镜头索引<br/>PySceneDetect 切镜<br/>5x5 时间码拼图"]
    C --> D["s03 考据核验<br/>一手来源抓取<br/>双通道画面核实"]
    D --> E["s04 规划配音<br/>50-70% 原片预算<br/>零剧透门禁 + TTS"]
    E --> F["s05 资产渲染<br/>36px 大字 X-Ray 卡<br/>静音谷值对齐字幕"]
    F --> G["s06 Split-Master<br/>整数帧 + PCM 无损拼<br/>单次 AAC 封包"]
    G --> H["最终交付<br/>1080p30 MP4 + review.html<br/>qa_sync_audit.py"]
```

---

## 30 秒离线体验（无需 API Key，无需片源）

```bash
git clone https://github.com/rzr002/watchalong-cut.git
cd watchalong-cut
uv sync

# 1. 自动合成 24 秒 5.1 测试片源并跑通全部 6 阶段 -> 输出 MP4 + review.html
uv run python run_episode.py --demo

# 2. 对生成的演示成片运行零漂移与响度质检
uv run python scripts/qa_sync_audit.py outputs/synthetic_demo_final.mp4 \
  --plan work/synthetic_demo/edit_plan.json \
  --segs-dir work/synthetic_demo/segs

# 3. 运行全部 20 项自动化单元测试与端到端 CLI 测试
uv run pytest -q
```

### 在自己的本地片源上运行

1. 复制 `.env.example` 为 `.env` 并填入 `GEMINI_API_KEY`（也可以直接加 `--mock-ai` 离线确定性规划）。
2. 按需编辑 `episode_spec.yaml`（解说人设、原片占比区间、合规滤镜与 ASR 敏感词替换表）。
3. 先截取前 8 分钟做垂直切片试跑：
   ```bash
   uv run python run_episode.py --spec episode_spec.yaml --slice-end 00:08:00
   ```
4. 浏览器打开 `work/<episode_id>/review.html` 检查分段；修改 `edit_plan.json` 某段文案或时间后，秒级局部重渲：
   ```bash
   uv run python run_episode.py --spec episode_spec.yaml --rerender-seg seg_0004
   ```
5. 可选：在 Apple Silicon 上启用本地 `Qwen3-TTS` 替代 `edge-tts`（零 API 费用）：
   ```bash
   uv venv .venv-tts --python 3.13
   uv pip install --python .venv-tts/bin/python mlx-audio soundfile
   .venv-tts/bin/python scripts/qwen3_tts_batch.py work/<ep>/tts_jobs.json work/<ep>/tts dylan
   ```

---

## 一键安装为 AI Agent Skill

安装后，你的编程或视频 Agent 会直接复用这套 Split-Master 零漂移架构、零剧透叙事纪律、大字卡片规范与合规门禁：

- **Claude Code**：
  ```bash
  claude plugin marketplace add rzr002/watchalong-cut
  claude plugin install watchalong-cut@watchalong-cut
  ```
- **Codex**：
  ```bash
  codex plugin marketplace add rzr002/watchalong-cut
  codex plugin add watchalong-cut@watchalong-cut
  ```
- **Antigravity / OpenClaw / `skills.sh`**：
  ```bash
  npx skills add rzr002/watchalong-cut
  ```
- **本地脚本安装**：
  ```bash
  git clone https://github.com/rzr002/watchalong-cut.git
  cd watchalong-cut
  bash scripts/install_skill.sh
  ```

---

## 说实话：它能帮你做到哪一步，哪一步还得靠人？

我们在完整跑通三版整集成片（`v1` → `v2` → `v3`）后决定停止运营具体影视号，把背后跑通的工程经验沉淀成这个开源 Skill。在你上手之前，先把真实边界摊开：

- **这套工具稳稳吃掉的 80% 脏活**：5.1 中置声道剥离配乐、自动切镜与时间码拼图、一手考据卡片生成、`0.000s` 零漂移硬编合成、合规画面过滤、手机可读大字叠层，以及单段秒级热更新。
- **人类剪辑师依然不可替代的 20%**：抖包袱前的半秒停顿、情绪戏的留白呼吸、跨镜头的 J/L-cut 声音衔接，以及真人面对名场面时脱口而出的微妙吐槽语气。即使音画绝对同步、配音换成本地神经声线，全自动成片在细腻观感上仍会带一点轻微机械味。

最务实的用法，是把 `watchalong-cut` 当作**确定性粗剪工厂与拉片考据工作台**——先用它省下 80% 机械剪辑和查资料时间，最后关键 20% 交给真人配音或手动微调。

---

## 免责声明与开源协议

> **声明**：本仓库不包含任何受版权保护的影视视频、音频、字幕或原剧台词。使用者处理任何本地媒体素材时，须自行确保遵守当地版权法规及合理使用边界。

基于 **MIT License** 开源，详见 [LICENSE](LICENSE)。

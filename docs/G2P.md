# G2P 与前端质量说明 / 改进方案

本文记录 AstraTTS V2/V5 共用的前端链路、2026-12-23 这轮修复的具体问题，以及针对
Seed-TTS-Eval 等真实测试文本 CER/WER 偏高的后续 G2P 方案。

## 1. 当前链路

```
Text
 ├─ LanguageDetector.NormalizePunctuation
 ├─ MixedLanguageG2P.Process
 │    ├─ SanitizeQuotes（去除模型符号表不支持的引号）
 │    ├─ SplitByLanguage（按文字脚本切分中/英/日；数字+单位合并）
 │    ├─ ChineseG2P   ── ChineseTextNormalizer → Jieba POS → 词典/多音字 → 变调 → 儿化 → 音素
 │    ├─ EnglishG2P   ── EnglishTextNormalizer → POS → CMU / Neural OOV → ARPAbet
 │    └─ JapaneseG2P  ── OpenJTalk → 音素
 ├─ Symbols.GetIdsV2 / GetIds（V2 动态符号表 / V5 静态符号表）
 └─ RobertaFeatureExtractor（tokenizer + native RoBERTa-large BERT 特征）
```

模型训练时使用的音素集合来自 `opencpop-strict.txt`（中文声母/韵母+声调）与 CMU ARPAbet（英文），
`Word2Ph` 必须与规范化后的文本长度、BERT 特征行数对齐。因此前端任何删除字符、扩展数字或
添加标点都必须同步维护 `Word2Ph` / `NormalizedText`。

## 2. 本轮已修复的具体问题

以下都是真实测试中会直接拉高 CER/WER 的确定性 bug，已在本轮修复并加单测：

| 输入 | 修复前 | 修复后 |
| :--- | :--- | :--- |
| `便宜了20%` | `便宜了二十 percent`，音素出现英文 `P ER0 S EH1 N T` | `便宜了百分之二十` |
| `2024-10-01 10:30` | `二千零二十四-十-一 十:三十`，`-`/`:` 变成符号/UNK | `二零二四年十月一日 十点三十分` |
| `￥8999`（中文句子） | 被英文 G2P 读成 `eight thousand...`，`￥` 丢失 | `八千九百九十九元` |
| `3kg` | 被切成中文 `3` + 英文 `kg` → `三` + `K G` | `三公斤` |
| `“你好，”他说` | 引号保留在文本/音素中，映射为 UNK；尾部多补一个 `.` | 引号剥离，`Word2Ph` 对齐 |
| `A座` / `维生素C` | 英文 `A` 被当成冠词读 `AH0` | 中文语境单字母按字母名读 `EY1` |
| `Hello World` | 原实现因空格 token 实际未插入词间 `SP` | **保持不插入词间 `SP`**：Seed-TTS A/B 显示插入 `SP` 会大幅抬高 WER（V5 0.414→0.087，V2 0.306→0.141），已回退并固定为模型训练约定 |
| `四Ｇ网络` / `Ｆ四` / `Ｃ一` | 全角拉丁字母落入中文段，输出 `SP` 静音 | 全角 ASCII 转半角后按英文单字母读（`JH IY1` 等） |
| `嗯` / `呣` | pinyin `n2` 不在音素表，映射为 UNK | 映射为模型已有的 `En2` 等符号 |
| 用户自定义词典 | 会被 `polyphonic.json` / 变调覆盖 | 自定义词典最高优先级，原样生效 |
| `1/2 + 3.14 = 3.64`、`-5℃` | 符号原样进入音素 | `二分之一 加 三点一四 等于 三点六四`、`负五摄氏度` |

同时补全的中文正规化覆盖：年份逐位读、`YYYY-MM-DD`/`YYYY/MM/DD` 日期、`HH:MM(:SS)` 时间、
百分比/千分比、`￥/¥` 货币、`℃/℉` 温度、常见单位（`kg/km/cm/mm/ml/m/L/km/h/㎡/Hz/...`）、
分数、范围、负数、小数、`2` 在量词前读“两”、`200/2000/20000` 读“两百/两千/两万”、
长数字/手机号逐位读、`10001` 等中间零修复。英文侧补充 ISO 日期与 `℃/℉` 处理。

验证：
- `ChineseTextNormalizerTests` 16 条规则用例；
- `G2PNormalizationTests` 9 条混合语种/标点/英文词间不插 SP/全角字母/`嗯` En 映射/字母名/单位/货币用例；
- 原有 `ChineseG2PTests`、`MixedLanguageG2PTests`、`JapaneseG2PTests` 全部通过；
- 共享前端并发一致性测试 `SharedG2P_ConcurrentProcessFrontend_MatchesSerialBaseline` 与
  `BertConcurrencyTests`（native RoBERTa 并发编码逐位一致）通过。
- Seed-TTS-Eval 全部 3508 条目标文本（zh 2020 / hardcase 400 / en 1088）G2P 覆盖检查：
  **0 异常、0 空音素、0 UNK、0 `Word2Ph` 错位、0 裸标点音素**。

## 3. 仍然存在的质量风险

1. **多音字/地名/生僻词**：当前主要依赖 `mandarin_pinyin.dict`（约 52 万词）+ `polyphonic.json`
   （约 4.5 万词）+ Jieba 分词 + 静态规则。常见词表现正常，但真实测试中仍会命中词典/分词错误，
   例如实测：
   - `单县` → `dan1 xian4`（应 `shan4 xian4`）
   - `解县` → `jie3 xian4`（应 `xie4 xian4`）
   - `会稽山` → `hui4 ji1 shan1`（应 `kuai4 ji1 shan1`）
   - `天台山` → `tian1 tai2 shan1`（应 `tian1 tai1 shan1`）
   - `阆中` → `lang2 zhong1`（应 `lang4 zhong1`）
   - `和面`/`和药` → `he2 ...`（应 `huo2` / `huo4`）
   - `给养` → `ji2 yang3`（应 `ji3 yang3`）
2. **词典切分依赖**：Jieba 分词边界与词典条目不一致时，整词多音字条目无法命中，只能逐字回退；
   需要上下文级的多音字消歧，而不是只靠最长词匹配。
3. **文本正规化覆盖面**：当前是规则式正则；Seed-TTS 测试集中可能出现更复杂的日期范围、金额大写、
   单位组合、缩写、URL/邮箱、特殊符号、中文数字混合等，需要成体系的规则表/评测语料驱动补齐。
4. **英文**：CMUDict 多读音词（bass/wind/tear/bow/row/close/use/invalid/minute 等）目前只硬编码了
   少数几个词性消歧；缩写、数字、单位、所有格、OOV 依赖 POS/NeuralG2P。Seed-TTS 抽样显示
   英文 WER 在关闭词间 SP 后已降到 ~0.09–0.14（medium ASR），剩余主要是模型发音/声学与 ASR 误差。
5. **评测口径**：本地 `tools/verify_asr.py` 目前只做全半角/标点/繁简归一化，不转换数字。
   Whisper 对“一千元”可能输出 `1000元`，对“百分之二十”可能输出 `20%`，会把正确朗读误算成
   CER 错误；Seed-TTS-Eval 的真实评测也需要确认数字/英文大小写归一化口径，否则 G2P 修复效果
   会被评测脚本掩盖。
6. **CER/WER 不全是 G2P**：Seed-TTS-Eval 的 CER/WER 还受声学模型/参考音频/随机采样/ASR 同音字
   （他/她）影响。需要用同一文本对比“G2P dump + 人工音素核对”和“ASR 转写”，先把错误分到
   G2P / 声学 / ASR 三类，再决定优化重点。

## 4. 推荐的后续方案

### 4.1 阶段一：评测与可观测性（优先）

1. 增加 G2P 诊断输出：给定文本输出规范化文本、分词、每个词的拼音（声母/韵母/声调）、音素 ID、
   `Word2Ph`、语言分段与 BERT token 对齐；可做成 CLI 子命令或 `tools/g2p_dump`，不依赖推理。
2. 已建立 `tools/eval_seed_tts.py`（本轮已用于 §6 抽样评测）：
   - 支持 Seed-TTS-Eval `test_zh` / `test_en` 文本与参考音频；
   - 评测前对参考文本和 ASR 文本统一做：全半角、繁简、标点、数字转写（中文数字/阿拉伯数字统一到
     同一读法）、英文大小写/缩写归一化；
   - 输出逐句 CER/WER、错误对齐，并把错误按“多音字/数字日期/中英混读/标点/声学/ASR 同音字”分类；
   - 对比修改前后 G2P 输出，形成回归门禁。
3. 建立 300–500 条硬文本 G2P 回归集（多音字、地名、数字、日期时间、单位货币、中英混合、引号
   标点、长句），锁定规范化文本与音素结果。

### 4.2 阶段二：中文多音字上下文消歧（可选增强，非当前瓶颈）

2026-12-26 的 Seed-TTS-Eval 抽样显示：中文 G2P 与 pypinyin 的**不带调拼音一致率**已达
99.91%（zh normal 41730 字仅 36 处差异）/ 99.65%（hardcase 19973 字 70 处差异），且差异中相当
一部分是 pypinyin 自身的轻声/变调/生僻词默认读音问题（如“的/了/着/都/将/谁/佛”），我们当前
输出多数更符合语境。Seed-TTS 音频 CER 的主要误差来自声学/模型/ASR（漏词、误识别、长绕口令截断），
不是多音字。因此**不建议现在把神经多音字模型作为默认依赖**；保留为可选增强：

当前“大词典 + 静态多音字表 + Jieba”对常见词够用，但无法覆盖真实测试中的上下文多音字。建议
引入**可选的中文多音字消歧模型**，而不是继续无限扩词典：

- 方案 A（可选，暂不默认）：接入开源 `g2pW` / BERT 多音字消歧模型（例如基于 BERT-base 的字符级
  多音字分类），转换为 safetensors，用纯托管 C# 前向（不引入 ORT；可与现有
  `SafetensorsBertEncoder` 共用 AVX2/FMA SGEMM 基础设施）。输出仍映射到 opencpop 声母/韵母/声调，
  与现有模型输入完全兼容；加载失败或未启用时自动回退当前词典路径。
- 方案 B（轻量过渡）：在 `ChineseG2P` 中增加“上下文窗口 + 词性 + 多音字候选表”的规则消歧，
  并把 `polyphonic.json` 升级为 pypinyin 短语表 + 领域地名表；用户 `custom_dict.txt` 保持最高
  优先级（本轮已修复优先级）。
- 模型/词典体积与许可证需在接入前确认；默认走 CPU，支持按模型目录可选配置。

### 4.3 阶段三：文本正规化与英文 G2P 体系化

- 中文：把当前正则表升级为规则表/WFST 风格的正规化器，覆盖日期区间、时间区间、金额（元角分/
  大写）、分数/百分数/千分比、单位换算、电话号码、编号、网址/邮箱、数学符号、英文缩写嵌入；
  每条规则配正反例。
- 英文：扩充词性消歧词表（常见多读音词），完善缩写/单位/货币/日期/时间/序数/所有格；把
  `EnglishNeuralG2P` 作为 OOV 默认补充；统一词间 `SP` 规则（本轮已修复基础 bug）。
- 混合语种：数字/单位/货币/日期按上下文归属语言（本轮已修 `%`、`￥`、`3kg`、`A座` 等典型路径）；
  后续增加“同句内英文短语后接数字”的归属评测。

### 4.4 阶段四：前端批处理与推理协同

- 本轮已实现：BERT native 编码与 tokenizer 解耦，tokenizer/G2P 持锁、BERT 编码受控并发；
  V5 默认 1 路（避免与 gpt_step 抢 CPU），v2ProPlus 默认 4 路（更快对齐成批）。
- 后续：对多请求做 BERT 真批处理（padding + attention mask + 批量 SGEMM），把 4 路并发的
  BERT CPU 开销进一步压低；G2P 按请求并行实例化或按模型缓存，减少共享锁持有时间。

## 5. 验收门禁建议

- G2P 单元/硬文本集：无 UNK 音素、`Word2Ph` 与 `NormalizedText` 对齐、规范化文本符合预期。
- Seed-TTS-Eval：统一评测归一化后，CER/WER 相比当前基线下降；重点跟踪多音字/数字日期/中英混合
  子集；不得以牺牲单请求延迟或音频内容为代价。
- 批量性能：4/8 并发 QPS 不回归；V5/V2 单请求首块与 RTF 不回归；`ASTRATTS_VK_VALIDATION=1`
  0 Validation Error。
- 回退能力：神经多音字模型不可用时自动回退词典路径；用户自定义词典始终优先。

## 6. 2026-12-26 Seed-TTS-Eval 抽样评测

### 6.1 数据与方法

- 数据：官方 `seed-tts-eval` 测试集 tar 中的 meta 文件（仅取目标文本；未使用官方参考音频，固定使用
  当前配置音色，因此是**内容 CER/WER 抽样评测**，不是完整零样本 SIM 评测）：
  - `zh/meta.lst` 2020 条，`zh/hardcase.lst` 400 条，`en/meta.lst` 1088 条。
- 合成：V5（`test_outputs/qps_pool4_both.yaml`，F32）与 v2ProPlus（`test_outputs/qps_v2_pool4.yaml`，
  Vulkan SoVITS），每类随机抽样 30 条（seed=42），PoolCapacity=4 并发合成。
- ASR：本地 `faster-whisper medium` CPU（官方中文用 Paraformer-zh、英文用 Whisper-large-v3；
  本机无 Paraformer，且 medium 对数字写法更不稳定，绝对值仅作相对参考）。
- 归一化：与官方 `run_wer.py` 类似，去除标点（保留英文撇号）、中文 `zhconv` 繁转简；
  `tools/eval_seed_tts.py` 另提供 `--normalize_numbers` 选项，把阿拉伯数字/百分比转为中文读法。
- 复现：
  ```powershell
  dotnet run --project tools/seed_eval/seed_eval.csproj -c Release --no-build -- `
    test_outputs/qps_pool4_both.yaml test_outputs/seedtts_testset/seedtts_testset/zh/meta.lst `
    test_outputs/seed_eval/v5_zh_final --sample 30 --seed 42
  python tools/eval_seed_tts.py --manifest test_outputs/seed_eval/v5_zh_final/manifest.jsonl `
    --language zh --model medium --json_out test_outputs/seed_eval/v5_zh_final/eval.json
  ```
  - 支持 `--language zh|en|ja` 及 `--normalize_numbers`，并在 JSON 报告中输出 `error_breakdown`
    （`polyphone` / `numbers_and_dates` / `mixed_language` / `punctuation` / `acoustic_or_asr`）。
  - 无需加载声学模型即可诊断单句 G2P：
    ```bash
    dotnet run --project AstraTTS.CLI/AstraTTS.CLI.csproj -c Release -- --g2p-dump --json "请于2024-10-01 10:30到A座3楼。"
    ```

### 6.2 结果

**G2P 全量覆盖（3508 条目标文本）**：

| 数据集 | 条数 | 异常/空/UNK/错位/裸标点 | 说明 |
| :--- | ---: | ---: | :--- |
| zh/meta | 2020 | **0** | 5 条含全角字母（四Ｇ/Ｆ四/Ｃ一）已按英文单字母读 |
| zh/hardcase | 400 | **0** | 含 2 条引号、多个 `\xa0`、`嗯` 重复（En2） |
| en/meta | 1088 | **0** | 1523 个英文段，无词间 SP |

**中文 G2P vs pypinyin（去声调、段位一致率）**：

| 数据集 | 比较字数 | 差异 | 一致率 | 差异说明 |
| :--- | ---: | ---: | ---: | :--- |
| zh/meta | 41730 | 36 | **99.91%** | 主要是 pypinyin 对“的/了/着/都/将/谁/佛”等的默认读音；少量多音字/地名仍值得补 |
| zh/hardcase | 19973 | 70 | **99.65%** | 含绕口令重复字/生僻字；部分为 pypinyin 默认读音差异 |

**音频 ASR 抽样（30 条/类，faster-whisper medium）**：

| 模型/集合 | 指标 | 结果 | 备注 |
| :--- | :--- | ---: | :--- |
| V5 zh（30 条） | CER mean / median / exact | 0.128 / 0.095 / 4/30 | 采样随机性较大（早先一轮 0.106） |
| V2 zh（30 条） | CER mean / median / exact | **0.082 / 0.053 / 8/30** | 本轮 V2 明显好于 V5 |
| V5 zh/hardcase（30 条） | CER mean / median / exact | 0.356 / 0.271 / 1/30 | 长绕口令/重复句，ASR 常截断 |
| V5 en（30 条） | WER：词间 SP / **无 SP** | 0.414 / **0.087** | 无 SP 时 exact **20/30** |
| V2 en（30 条） | WER：词间 SP / **无 SP** | 0.306 / **0.141** | 无 SP 时 exact **20/30** |

### 6.3 误差归因

1. **英文词间 SP 是确定性大坑**：A/B 证明 V2/V5 训练时英文词间是连续音素；插入 SP 后 ASR
   出现大量多余 “a/are” 和漏词，WER 从 0.087 恶化到 0.414（V5）。已回退为不插词间 SP。
2. **中文误差主要是声学/模型/ASR**：典型错误如“靠脸吃饭”整段漏读、“工本费”听成“公本费”、
   “民警”听成“明景”、“尾号幺三五五”被 Whisper 写成 `1355`（数字写法差异）；不是 G2P 音素
   错误。多音字词典问题在 Seed-TTS 目标文本中占比很低。
3. **hardcase 是长绕口令/重复句**：模型输出长音频后 Whisper 出现截断/重复/漏词，CER 高；
   需要声学/解码/长文本稳定性改进，不是 G2P 优先项。
4. **评测局限**：仅 30 条/类、medium ASR、固定音色（非零样本）、未测 SIM；绝对 CER/WER 只能
   作为趋势参考；官方评测应使用 Paraformer-zh / Whisper-large-v3 并统一数字归一化。

### 6.4 结论与建议

- **暂不需要引入神经多音字模型作为默认路径**：G2P 与 pypinyin 段位一致率 99.9%+，Seed-TTS
  音频误差主要不在 G2P；增加模型会带来体积、许可证、macOS/CPU 推理与维护成本。
- 保留 `custom_dict.txt` 最高优先级（已修复）作为领域/地名快速修正手段；后续可按真实 badcase
  逐步补一个小的多音字/地名 override 表。
- 如果以后专门优化 hardcase 或发现多音字错误率明显上升，再以**可选后端**方式接入神经多音字
  消歧，不阻塞默认跨平台路径。
- 建议下一步转入 **macOS 兼容性 / GitHub Actions** 工作。

## 7. Issue #162 混合排版与缩写修复

- **中英/中日在空格边界不再产生 `SP SP`**：`MixedLanguageG2P` 在切到 English/Japanese 前检查上一音素，
  若已是 `SP` 或标点则不再追加跨语种边界 `SP`，并裁剪中文/日文段首尾的纯边界空白，使中英间有空格与
  无空格的音素序列一致；不破坏 `Word2Ph` 总和、`segments` 区间与 `PhoneSpans`/BERT 对齐。
  覆盖 `使用 Vulkan 后端和 ORT CPU 对比`、`使用 はっぴょう` 等用例。
- **相邻大写缩写轻量边界**：`EnglishG2P` 仅在相邻两个已拼读缩写/已知技术缩写（如 `ORT CPU`、`ONNX CPU`）
  之间插入单个 `SP`；普通英文词间保持无 SP，普通全大写句子与常见全大写词不触发，避免回退 Seed-TTS
  英文 WER（历史 A/B：全量词间 SP 使 V5 WER 0.087→0.414）。
- **日志降噪与 CLI 帮助**：三个语种 `custom_dict` 的 `Skipped ...` 日志按“语言+词典路径”进程内只打印一次；
  `--help` 中 `--g2p-dump <text>` 明确位置参数语义，并提示以 `--` 引导以 `-` 开头的文本。

## 8. 句内点号与带点缩写切分（PR #163）

- `LanguageDetector.SplitSentences` 将 ASCII 字母/数字之间的点号视为词内点号，保留 URL（`https://example.com/a.b.c`）、域名、邮箱、文件名（`config.yaml`、`test.wav`）与带点标识符（`Node.js`、`ASP.NET`、`AstraTTS.Core`）。
- 多字母带点缩写（`U.S.A.`、`U.K.`、`Ph.D.`、`M.Sc.`）末尾点号在句中不切分；后接空白 + 大写英文（或先闭合引号/括号）时按句末处理。
- `NormalizePunctuation` 将 `。` 转为 `.` 且不加空格时，`example.com.Next`、`Hello.World`、`1.Next` 仍按句末切分，避免两句话被合并成同一音频段而丢失句间停顿。

## 9. 规范化与混合标点补充修复

- **英文词内连字符**：`EnglishG2P.NormalizePunctuation` 仅保留两侧均为 ASCII 字母的 `-`，使 `Wi-Fi`、`co-op`、`e-mail` 等整词进入 POS 标注与词典查询；未命中的复合词在 `QueryWord` 中按 `-` 拆分子词递归查询并直接拼接音素（不插入 SP），`Wi-Fi's` 等所有格保持整词优先。
- **多字符标点簇**：`MixedLanguageG2P.MapPunctuationSegment` 与 `ChineseG2P.MapPunctuation` 共享优先级映射（`?` > `!` > `…` > `.` > `,`）；三个及以上句点与重复 `…` 归一为单个 `…`，重复破折号映射为 `,`，括号/引号簇忽略后按优先级取一个音素，避免 `UNK` 与 `ZeroBert` 错位。
- **中文日期/时间/单位范围**：`ChineseTextNormalizer` 在日期/时间转换后展开已转为中文的日期、时间与单位范围（如 `10:30-12:00`、`2024年1月-2024年3月`、`3月1日-5日`、`十元-20元`）；Step 4 中文单位范围支持省略左侧单位（`10 - 20天`、`1-2个`），Step 13 负数规则同时豁免中文数字+单位，保持 `10月-20日`、`今天-5度`、`10 - 3 = 7` 等原语义。
- **英文/日文数字与单位**：`EnglishTextNormalizer` 单位匹配大小写不敏感并补齐 `ml/mm/mg/GHz/MHz/Hz/kW`，`-1984` 按基数词读，`1900s` 读作 `nineteen hundreds`；`JapaneseTextNormalizer` 支持 ISO `YYYY-MM-DD`/`YYYY-MM` 日期，展开 `km/h` 与全部路由 ASCII 单位（区分 `m`/`M`、`L`/`l`），并保留 `...` 为 `…`。

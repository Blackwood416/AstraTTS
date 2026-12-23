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
| `Hello World` | 英文词之间没有 `SP`（空格 token 导致插入逻辑失效） | 正确插入 `SP` |
| 用户自定义词典 | 会被 `polyphonic.json` / 变调覆盖 | 自定义词典最高优先级，原样生效 |
| `1/2 + 3.14 = 3.64`、`-5℃` | 符号原样进入音素 | `二分之一 加 三点一四 等于 三点六四`、`负五摄氏度` |

同时补全的中文正规化覆盖：年份逐位读、`YYYY-MM-DD`/`YYYY/MM/DD` 日期、`HH:MM(:SS)` 时间、
百分比/千分比、`￥/¥` 货币、`℃/℉` 温度、常见单位（`kg/km/cm/mm/ml/m/L/km/h/㎡/Hz/...`）、
分数、范围、负数、小数、`2` 在量词前读“两”、`200/2000/20000` 读“两百/两千/两万”、
长数字/手机号逐位读、`10001` 等中间零修复。英文侧补充 ISO 日期与 `℃/℉` 处理。

验证：
- `ChineseTextNormalizerTests` 16 条规则用例；
- `G2PNormalizationTests` 7 条混合语种/标点/英文 SP/字母名/单位/货币用例；
- 原有 `ChineseG2PTests`、`MixedLanguageG2PTests`、`JapaneseG2PTests` 全部通过；
- 共享前端并发一致性测试 `SharedG2P_ConcurrentProcessFrontend_MatchesSerialBaseline` 与
  `BertConcurrencyTests`（native RoBERTa 并发编码逐位一致）通过。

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
   少数几个词性消歧；缩写、数字、单位、所有格、OOV 依赖 POS/NeuralG2P；Seed-TTS 英文 WER 需要
   单独统计。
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
2. 建立 `tools/eval_seed_tts.py`（或扩展 `verify_asr.py`）：
   - 支持 Seed-TTS-Eval `test_zh` / `test_en` 文本与参考音频；
   - 评测前对参考文本和 ASR 文本统一做：全半角、繁简、标点、数字转写（中文数字/阿拉伯数字统一到
     同一读法）、英文大小写/缩写归一化；
   - 输出逐句 CER/WER、错误对齐，并把错误按“多音字/数字日期/中英混读/标点/声学/ASR 同音字”分类；
   - 对比修改前后 G2P 输出，形成回归门禁。
3. 建立 300–500 条硬文本 G2P 回归集（多音字、地名、数字、日期时间、单位货币、中英混合、引号
   标点、长句），锁定规范化文本与音素结果。

### 4.2 阶段二：中文多音字上下文消歧（质量主攻方向）

当前“大词典 + 静态多音字表 + Jieba”对常见词够用，但无法覆盖真实测试中的上下文多音字。建议
引入**可选的中文多音字消歧模型**，而不是继续无限扩词典：

- 方案 A（推荐）：接入开源 `g2pW` / BERT 多音字消歧模型（例如基于 BERT-base 的字符级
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

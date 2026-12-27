using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Frontend.BERT;
using AstraTTS.Core.Frontend.G2P;
using AstraTTS.Core.Frontend.G2P.Common;
using AstraTTS.Core.Frontend.G2P.Chinese;
using AstraTTS.Core.Frontend.G2P.English;
using AstraTTS.Core.Frontend.G2P.Japanese;
using AstraTTS.Core.Frontend.TextNorm;
using AstraTTS.Core.Utils;
using AstraTTS.Inference;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// V2 推理引擎实现（基于 GPT-SoVITS Minimal Inference 架构）。
    /// </summary>
    public class TtsEngineV2 : ITtsEngine
    {
        private readonly InferenceEngineV2 _engine = new();
        private RobertaFeatureExtractor? _bert;
        private ChineseG2P? _chineseG2p;
        private EnglishG2P? _englishG2p;
        private JapaneseG2P? _japaneseG2p;
        private MixedLanguageG2P? _mixedG2p;

        // 参考状态按请求准备成不可变快照并缓存；共享后端（SSL/VQ/Frontend）的准备过程
        // 由 _referenceLock 串行化，ShareResourcesFrom 时池内实例共享同一个锁对象。
        private object _referenceLock = new();
        private readonly ReferenceCache _referenceCache = new(ReferenceCache.DefaultCapacity);

        // 共享前端组件（Chinese/English/Japanese G2P、jieba PosSegmenter、Roberta tokenizer/BERT 提取器）
        // 不是线程安全的：G2P Process 与 BERT 特征提取用共享锁串行化；
        // 该锁不跨越 GPT/SoVITS/CFM 等重模型推理，避免池化并行时互相阻塞。
        // ShareResourcesFrom 时池内实例共享同一个锁对象。
        private object _frontendProcessLock = new();

        // 共享的 BERT leader-follower 合并批处理器：将并发请求聚合成 ragged [sumT, 1024] 批，
        // 摊薄 1.197 GB 权重读取，支持取消出队与 V5 gpt_step 活跃期线程上限。
        // ShareResourcesFrom 时池内实例共享同一个 BertBatcher 实例。
        private BertBatcher? _bertBatcher;

        private TTSConfig? _config;
        private V2ModelConfig? _modelConfig;

        // 前端可释放资源（BERT 提取器、日语 G2P）由引用计数持有者统一管理；
        // 共享实例 Acquire 同一持有者，Dispose 只释放自己的引用。
        private SharedFrontendResources? _frontendResources;
        private bool _ownsFrontendResources;
        private readonly object _resourceLock = new();
        private int _disposed;

        public int SamplingRate => _engine.SamplingRate;

        public async Task LoadAsync(TTSConfig config)
        {
            _config = config;

            // 验证 V2 模型目录
            if (!Directory.Exists(config.ModelsV2Dir))
            {
                throw new DirectoryNotFoundException(
                    $"V2 模型目录不存在: '{config.ModelsV2Dir}'。" +
                    $"请确保 resources/models_v2 目录存在，或将 UseEngineV2 设置为 false 以使用 V1 引擎。");
            }

            IBertEncoder? nativeBert = null;
            bool engineOwnsBert = false;
            try
            {
                await Task.Run(() =>
                {
                    // 加载模型配置与每实例符号表（不写入全局静态 Symbols._dynamicSymbolToId，避免多模型并发互相覆盖）
                    var modelConfigPath = Path.Combine(config.ModelsV2Dir, "config.json");
                    LoadModelConfig(modelConfigPath);

                    // 并行加载资源
                    // V2 引擎已移除 ONNX Runtime 路径：BERT 始终使用 native safetensors。
                    string bertBackend = (config.BertBackend ?? "safetensors").Trim();
                    if (bertBackend.Length > 0 && !bertBackend.Equals("safetensors", StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException(
                            $"BertBackend='{config.BertBackend}'：V2 引擎已移除 ONNX Runtime 后端，仅支持 safetensors");
                    string sharedBertPath = Path.Combine(Path.GetDirectoryName(config.BertModelPath)!, "bert.safetensors");
                    string modelBertPath = Path.Combine(config.ModelsV2Dir, "bert.safetensors");
                    string weightsPath = File.Exists(sharedBertPath) ? sharedBertPath : modelBertPath;
                    if (!File.Exists(weightsPath))
                    {
                        throw new FileNotFoundException(
                            $"safetensors BERT 模型缺少权重（查找过 {sharedBertPath} 和 {modelBertPath}）；" +
                            "V2 引擎已移除 ONNX Runtime 路径，请先运行 tools/converter/bert_safetensors.py 转换 bert.onnx");
                    }
                    nativeBert = SafetensorsBertEncoder.Load(weightsPath);
                    _bertBatcher = new BertBatcher(nativeBert, maxThreadsProvider: ResolveBertMaxThreads);
                    Console.WriteLine($"[V2] safetensors BERT (RoBERTa) 已加载（{nativeBert.ComputeBackend}，batchSize={_bertBatcher.MaxBatchSize}, maxTokens={_bertBatcher.MaxBatchTokens}）");
                    Parallel.Invoke(
                        () =>
                        {
                            _engine.LoadModels(config.ModelsV2Dir, config, nativeBert);
                            engineOwnsBert = true;
                        },
                        () =>
                        {
                            if (File.Exists(config.TokenizerJsonPath))
                                _bert = new RobertaFeatureExtractor(config.BertModelPath, config.TokenizerJsonPath, null, nativeBert, _bertBatcher);
                        },
                        () => _chineseG2p = new ChineseG2P(config.ChineseG2PDict, config.PinyinDict, config.CustomDictFullPath ?? "", config.PolyphonicJson, config.JiebaDictDir),
                        () => _englishG2p = new EnglishG2P(config.CmuDict, config.NeuralG2PModel, config.CustomDictFullPath,
                            config.EnglishPosTaggerDir, config.EnglishWordSegmentDir, config.EnglishSpecialDict, config.G2P.PriorityMode),
                        () =>
                        {
                            // 日语 G2P (可选 - 词典目录存在时加载)
                            if (Directory.Exists(config.JapaneseDictDir))
                            {
                                _japaneseG2p = new JapaneseG2P(config.JapaneseDictDir, config.CustomDictFullPath);
                            }
                        }
                    );
                });

                if (_chineseG2p == null || _englishG2p == null)
                    throw new Exception("G2P 核心初始化失败");

                _englishG2p.DebugMode = config.DebugMode;
                if (_japaneseG2p != null) _japaneseG2p.DebugMode = config.DebugMode;
                if (_bert != null) _bert.DebugMode = config.DebugMode;

                _mixedG2p = new MixedLanguageG2P(_chineseG2p, _englishG2p, _japaneseG2p, _config.G2P.Languages);
                _mixedG2p.DebugMode = config.DebugMode;

                _frontendResources = new SharedFrontendResources(_bert, _bertBatcher, _japaneseG2p);
                _ownsFrontendResources = true;

                // 预处理默认参考音频（保留加载时准备默认参考的行为；配置缺失只告警不阻塞加载）
                await Task.Run(PrepareDefaultReference);
            }
            catch
            {
                DisposeFailedLoad(nativeBert, engineOwnsBert);
                throw;
            }
        }

        internal void LoadModelConfig(string modelConfigPath)
        {
            if (File.Exists(modelConfigPath))
            {
                _modelConfig = V2ModelConfig.Load(modelConfigPath);
                if (_modelConfig.SymbolToId != null)
                {
                    Console.WriteLine($"[TtsEngineV2] 加载模型符号表: {_modelConfig.SymbolToId.Count} 个符号");
                }
            }
        }

        internal long[] ResolvePhoneIds(IEnumerable<string> phones)
        {
            var symbolToId = _modelConfig?.SymbolToId;
            return symbolToId != null
                ? Symbols.GetIdsV2(phones, symbolToId)
                : Symbols.GetIds(phones);
        }

        private void DisposeFailedLoad(IBertEncoder? nativeBert, bool engineOwnsBert)
        {
            var frontend = Interlocked.Exchange(ref _frontendResources, null);
            if (frontend != null)
            {
                frontend.Release();
            }
            else
            {
                _bert?.Dispose();
                _bertBatcher?.Dispose();
                _japaneseG2p?.Dispose();
            }

            _ownsFrontendResources = false;
            _bert = null;
            _bertBatcher = null;
            _japaneseG2p = null;
            _chineseG2p = null;
            _englishG2p = null;
            _mixedG2p = null;

            _engine.Dispose();
            if (!engineOwnsBert)
            {
                try { (nativeBert as IDisposable)?.Dispose(); }
                catch { /* best effort */ }
            }
        }

        /// <summary>
        /// 从另一个引擎实例共享核心资源（用于池化中的内存复用模式）
        /// </summary>
        public void ShareResourcesFrom(TtsEngineV2 other)
        {
            if (other == null) throw new ArgumentNullException(nameof(other));
            if (ReferenceEquals(this, other)) return;
            if (Volatile.Read(ref _disposed) != 0)
                throw new ObjectDisposedException(nameof(TtsEngineV2));

            SharedFrontendResources? frontend;
            RobertaFeatureExtractor? bert;
            ChineseG2P? chineseG2p;
            EnglishG2P? englishG2p;
            JapaneseG2P? japaneseG2p;
            MixedLanguageG2P? mixedG2p;
            V2ModelConfig? modelConfig;
            TTSConfig? config;
            object referenceLock;
            object frontendProcessLock;
            BertBatcher? bertBatcher;
            lock (other._resourceLock)
            {
                if (other._disposed != 0)
                    throw new ObjectDisposedException(nameof(TtsEngineV2));
                frontend = other._frontendResources;
                frontend?.Acquire();
                bert = other._bert;
                chineseG2p = other._chineseG2p;
                englishG2p = other._englishG2p;
                japaneseG2p = other._japaneseG2p;
                mixedG2p = other._mixedG2p;
                modelConfig = other._modelConfig;
                config = other._config;
                referenceLock = other._referenceLock;
                frontendProcessLock = other._frontendProcessLock;
                bertBatcher = other._bertBatcher;
            }

            try
            {
                _engine.ShareModelsFrom(other._engine);
            }
            catch
            {
                frontend?.Release();
                throw;
            }

            _bert = bert;
            _chineseG2p = chineseG2p;
            _englishG2p = englishG2p;
            _japaneseG2p = japaneseG2p;
            _mixedG2p = mixedG2p;
            _modelConfig = modelConfig;
            _config = config;

            var previousFrontend = Interlocked.Exchange(ref _frontendResources, frontend);
            previousFrontend?.Release();
            _ownsFrontendResources = false;

            // 池内实例共享 SSL/VQ/Frontend 后端，准备新参考必须用同一把锁串行化。
            // 参考缓存仍按实例保存，这里把模板已准备的快照（默认参考）复制过来，
            // 避免复用模式下实例的缓存为空而重复推理。
            _referenceLock = referenceLock;
            _frontendProcessLock = frontendProcessLock;
            _bertBatcher = bertBatcher;
            lock (_referenceLock)
            {
                _referenceCache.CopyFrom(other._referenceCache);
            }
        }

        private void PrepareDefaultReference()
        {
            if (_config == null) return;
            try
            {
                EnsureReference(null, null);
            }
            catch (TtsValidationException ex)
            {
                Console.WriteLine($"警告: {ex.Message}");
            }
        }

        /// <summary>
        /// 解析并准备（或命中缓存）指定音色/参考音频的不可变参考快照。
        /// </summary>
        internal ReferenceState EnsureReference(string? avatarId, string? referenceId)
        {
            if (_config == null)
                throw new InvalidOperationException("引擎尚未加载配置，无法准备参考音频。");

            var (avatar, reference) = ResolveReference(_config, avatarId, referenceId);

            lock (_referenceLock)
            {
                if (_referenceCache.TryGet(avatar.Id, reference.Id, out var cached))
                    return cached;

                var state = PrepareReferenceState(avatar, reference);
                _referenceCache.Add(avatar.Id, reference.Id, state);
                return state;
            }
        }

        internal static (Avatar Avatar, ReferenceAudio Reference) ResolveReference(
            TTSConfig config, string? avatarId, string? referenceId)
        {
            string effectiveAvatarId = string.IsNullOrWhiteSpace(avatarId) ? config.DefaultAvatarId : avatarId!;
            var avatar = config.Avatars?.FirstOrDefault(a => a.Id == effectiveAvatarId);
            // 兼容旧配置：DefaultAvatarId=default 但 Avatars 只有 chenxing 等条目时回退到默认音色。
            if (avatar == null && effectiveAvatarId == config.DefaultAvatarId)
                avatar = config.GetDefaultAvatar();
            if (avatar == null)
                throw new TtsValidationException(
                    $"未找到音色 '{effectiveAvatarId}'（DefaultAvatarId='{config.DefaultAvatarId}'）。请检查配置中的 Avatars。");

            ReferenceAudio? reference;
            if (string.IsNullOrWhiteSpace(referenceId))
            {
                reference = avatar.GetDefaultReference();
                if (reference == null)
                    throw new TtsValidationException($"音色 '{avatar.Id}' 未配置任何参考音频。");
            }
            else
            {
                reference = avatar.References?.FirstOrDefault(r => r.Id == referenceId);
                if (reference == null)
                    throw new TtsValidationException($"音色 '{avatar.Id}' 下不存在参考音频 '{referenceId}'。");
            }

            return (avatar, reference);
        }

        internal static string ResolveReferenceAudioPath(TTSConfig config, Avatar avatar, ReferenceAudio reference)
        {
            string refPath = reference.GetFullAudioPath(config.AvatarsDir, avatar.Id);
            if (string.IsNullOrWhiteSpace(refPath) || !File.Exists(refPath))
                throw new TtsValidationException(
                    $"参考音频文件不存在: '{refPath}'（音色 '{avatar.Id}'，参考音频 '{reference.Id}'）。");
            return refPath;
        }

        private ReferenceState PrepareReferenceState(Avatar avatar, ReferenceAudio reference)
        {
            var config = _config!;
            string refPath = ResolveReferenceAudioPath(config, avatar, reference);
            string refText = reference.Text ?? "";
            string? refLanguage = reference.Language;

            float[] audio16k = AudioHelper.ReadWav(refPath, 16000);

            // 提取特征
            var sslContent = _engine.ExtractSSL(audio16k);
            long[] promptCodes = _engine.EncodeVQ(sslContent);

            float[,] referSpec = new float[0, 0];
            float[]? v5ReferSpec = null;
            int v5ReferSpecLen = 0;
            float[]? v5ReferMel = null;
            int v5ReferMelLen = 0;

            if (_engine.IsV5)
            {
                // V5 的参考声学特征必须使用 32 kHz：
                //  - 线性幅度谱（ref_enc 输入，n_fft=2048 / hop=640 / center=false）
                //  - 100 通道 log-mel（CFM prompt，n_fft=1280 / hop=320），归一化到 [-1, 1]
                int referSr = _engine.V5Config.ReferSamplingRate;
                float[] audioRef = AudioHelper.ReadWav(refPath, referSr);
                var (spec, specLen, mel, melLen) = _engine.RunV5Frontend(audioRef);
                v5ReferSpec = spec;
                v5ReferSpecLen = specLen;
                v5ReferMel = mel;
                v5ReferMelLen = melLen;
                Console.WriteLine($"[V5] 参考音频前端完成: {audioRef.Length} 采样 @ {referSr}Hz, " +
                                  $"spec={specLen} 帧, mel={melLen} 帧");
            }
            else
            {
                float[] audioRef = AudioHelper.ReadWav(refPath, _engine.SamplingRate);
                referSpec = ComputeSpectrogram(audioRef, _engine.SamplingRate,
                    fftSize: _modelConfig?.Data?.FilterLength ?? 2048,
                    hopLength: _modelConfig?.Data?.HopLength ?? (_engine.SamplingRate == 48000 ? 512 : 640),
                    winLength: _modelConfig?.Data?.WinLength ?? 2048);
            }

            // Pro 版本处理说话人嵌入 (仅 v2Pro/v2ProPlus；V5 不使用 sv_emb)
            float[]? svEmb = null;
            if (!_engine.IsV5 && _engine.ModelVersion.Contains("Pro", StringComparison.OrdinalIgnoreCase))
            {
                // V2 引擎已移除 ONNX Runtime 路径（sv.onnx 推理），说话人嵌入必须由模型目录下的 sv_emb.npy 提供。
                string npyPath = Path.Combine(config.ModelsV2Dir, "sv_emb.npy");
                if (!File.Exists(npyPath))
                    throw new FileNotFoundException(
                        $"V2ProPlus 需要说话人嵌入文件 sv_emb.npy（sv.onnx 推理路径已移除）: {npyPath}");
                svEmb = LoadNpyFloat32(npyPath);
                if (svEmb == null || svEmb.Length != 20480)
                    throw new InvalidDataException($"sv_emb.npy 格式无效（期望 20480 个 float32）: {npyPath}");
            }

            // 为参考音频构建合适的 G2P（如果语种不在全局允许列表，临时扩展）
            if (_mixedG2p == null || _chineseG2p == null || _englishG2p == null)
                throw new InvalidOperationException("G2P 核心未初始化，无法准备参考音频。");
            MixedLanguageG2P refG2p = _mixedG2p;
            if (!string.IsNullOrEmpty(refLanguage))
            {
                var refLangs = new List<string>(config.G2P.Languages ?? new List<string> { "zh", "en" });
                var lower = refLanguage.ToLowerInvariant();
                if (!refLangs.Contains(lower))
                {
                    refLangs.Add(lower == "jp" ? "ja" : lower);
                    refG2p = new MixedLanguageG2P(_chineseG2p, _englishG2p, _japaneseG2p, refLangs);
                    refG2p.DebugMode = config.DebugMode;
                }
            }
            else
            {
                // 参考音频未设置语种 → 自动检测：如果文本包含假名或日语特征，临时允许日语
                bool hasJaHints = refText.Any(c => (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF) || c == 0x30FC || c == 0x300C || c == 0x300D || c == 0x3005);
                if (hasJaHints)
                {
                    refLanguage = "ja";
                    var refLangs = new List<string>(config.G2P.Languages ?? new List<string> { "zh", "en" });
                    if (!refLangs.Contains("ja")) refLangs.Add("ja");
                    refG2p = new MixedLanguageG2P(_chineseG2p, _englishG2p, _japaneseG2p, refLangs);
                    refG2p.DebugMode = config.DebugMode;
                }
            }

            G2PResult res;
            long[] refPhoneIds;
            float[,] refBert;
            // G2P 与 BERT 提取器为共享前端组件，需与 ProcessFrontend 用同一把锁串行化。
            lock (_frontendProcessLock)
            {
                res = refG2p.Process(refText, refLanguage);
                refPhoneIds = ResolvePhoneIds(res.Phones);
                refBert = ExtractMixedBertFeature(_bert, res);
            }

            V5PromptState? v5Prompt = null;
            if (_engine.IsV5)
            {
                if (v5ReferSpec == null || v5ReferMel == null)
                    throw new InvalidOperationException("V5 参考音频前端未执行");
                v5Prompt = new V5PromptState(promptCodes, refPhoneIds, v5ReferSpec, v5ReferSpecLen, v5ReferMel, v5ReferMelLen);
                Console.WriteLine($"[V5] 参考状态已准备: prompt_semantic={promptCodes.Length}, prompt_phones={refPhoneIds.Length}");
            }

            return new ReferenceState(avatar.Id, reference.Id, refPhoneIds, refBert, promptCodes, referSpec, svEmb, v5Prompt);
        }

        public Task<TtsResult> PredictAsync(string text, TtsOptions options)
            => PredictAsync(text, options, CancellationToken.None);

        public async Task<TtsResult> PredictAsync(string text, TtsOptions options, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var reference = EnsureReference(options.AvatarId, options.ReferenceId);

            return await Task.Run(() =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                _engine.Stats.Reset();
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();

                var (res, phoneIds, bertFeat) = ProcessFrontendCore(text, options, null, cancellationToken);
                _engine.Stats.FrontendMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
                cancellationToken.ThrowIfCancellationRequested();

                var semanticTokens = _engine.InferTokens(
                    reference.RefPhoneIds, ConvertTo2D(reference.RefBert),
                    phoneIds, ConvertTo2D(bertFeat),
                    reference.PromptCodes,
                    res.LanguageTags,
                    options,
                    topK: options.TopK,
                    temperature: options.Temperature
                );

                var audio = _engine.RunSoVITS(
                    semanticTokens,
                    phoneIds,
                    reference.ReferSpec,
                    reference.SvEmb,
                    options.NoiseScale,
                    options.Speed,
                    options.SampleSteps,
                    options.CfgRate,
                    v5Prompt: reference.V5Prompt
                );

                _engine.Stats.AudioSamples = audio.Length;
                _engine.Stats.SampleRate = _engine.SamplingRate;
                _engine.Stats.TotalMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

                return new TtsResult
                {
                    Audio = audio,
                    TokenCount = semanticTokens.Length,
                    SampleRate = _engine.SamplingRate,
                    Stats = _engine.Stats.Clone()
                };
            }, cancellationToken);
        }

        public async IAsyncEnumerable<float[]> PredictStreamAsync(string text, TtsOptions options, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var reference = EnsureReference(options.AvatarId, options.ReferenceId);

            _engine.Stats.Reset();

            var (res, phoneIds, bertFeat) = ProcessFrontendCore(text, options, null, cancellationToken);

            // V5 的真正流式（上游 stream_v5_windows 的移植）已经在 InferStream 的 v5 分支里，
            // 这里不再单独退化为整句合成。
            await foreach (var chunk in _engine.InferStream(
                reference.RefPhoneIds, ConvertTo2D(reference.RefBert),
                phoneIds, ConvertTo2D(bertFeat),
                reference.PromptCodes, reference.ReferSpec, reference.SvEmb,
                res.LanguageTags, options,
                topK: options.TopK,
                temperature: options.Temperature,
                noiseScale: options.NoiseScale,
                speed: options.Speed,
                chunkSize: options.StreamingChunkSize,
                cancellationToken: cancellationToken,
                v5Prompt: reference.V5Prompt).WithCancellation(cancellationToken))
            {
                if (chunk.Length > 0)
                {
                    yield return chunk;
                }
            }
        }

        internal static Action<string>? BertWarningSink { get; set; }

        private static void LogBertWarning(string stage, int textLength, int phoneCount, Exception ex, int? tokenLength = null)
        {
            string tokenPart = tokenLength.HasValue ? $" tokens={tokenLength.Value}" : "";
            string message = $"[TtsEngineV2] Warning: BERT failed stage={stage} textLen={textLength} phoneCount={phoneCount}{tokenPart} reason={ex.GetType().Name}: {ex.Message}";
            Console.Error.WriteLine(message);
            BertWarningSink?.Invoke(message);
        }

        private sealed record PreparedBertSegment(int StartPhoneIndex, int PhoneCount, int TextLength, RobertaFeatureExtractor.BertInput Input);

        private int ResolveBertMaxThreads()
        {
            if (!_engine.IsV5 || !_engine.IsGptStepActive)
                return 0;
            int procs = Math.Max(1, Environment.ProcessorCount);
            int gptThreads = _engine.GptStepWorkerThreads;
            int remaining = procs - gptThreads;
            return remaining >= 2 ? remaining : Math.Max(1, procs / 2);
        }

        private (G2PResult res, long[] phoneIds, float[,] bert) ProcessFrontend(
            string text, TtsOptions options, string? explicitLanguage = null)
            => ProcessFrontendCore(text, options, explicitLanguage, CancellationToken.None);

        private (G2PResult res, long[] phoneIds, float[,] bert) ProcessFrontendCore(
            string text, TtsOptions options, string? explicitLanguage, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();

            // 仅进行标点符号归一化，有助于后续语种识别
            string normalized = LanguageDetector.NormalizePunctuation(text);

            // 统一使用 MixedLanguageG2P 处理
            MixedLanguageG2P g2p = _mixedG2p!;
            if (options.Languages != null && options.Languages.Count > 0)
            {
                g2p = new MixedLanguageG2P(_chineseG2p!, _englishG2p!, _japaneseG2p, options.Languages);
                g2p.DebugMode = _config?.DebugMode ?? false;
            }

            G2PResult res;
            List<PreparedBertSegment> prepared = new();
            long[] phoneIds;
            bool timing = Environment.GetEnvironmentVariable("ASTRATTS_FRONTEND_TIMING") == "1";
            long t0 = timing ? Stopwatch.GetTimestamp() : 0;

            _bertBatcher?.EnterFrontendScope();
            try
            {
                // 共享 G2P（jieba/词典/日语 OpenJTalk）与 BERT tokenizer 非线程安全，持锁完成；
                // BERT native 编码通过共享 BertBatcher 合并成 ragged 批执行。
                lock (_frontendProcessLock)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    res = g2p.Process(normalized, explicitLanguage, options.G2PPriorityMode);

                    if (_bert != null && res.Segments != null)
                    {
                        foreach (var seg in res.Segments)
                        {
                            if (seg.Language == PhoneLanguage.Chinese && !string.IsNullOrWhiteSpace(seg.Text) && seg.Word2Ph.Length > 0)
                            {
                                try
                                {
                                    prepared.Add(new PreparedBertSegment(seg.StartPhoneIndex, seg.PhoneCount, seg.Text.Length, _bert.Prepare(seg.Text, seg.Word2Ph, seg.PhoneSpans)));
                                }
                                catch (Exception ex)
                                {
                                    LogBertWarning("ProcessFrontend", seg.Text.Length, seg.PhoneCount, ex);
                                }
                            }
                        }
                    }

                    phoneIds = ResolvePhoneIds(res.Phones);
                }
                long t1 = timing ? Stopwatch.GetTimestamp() : 0;

                float[,] bertFeat = new float[res.PhoneIds.Length, 1024];
                if (prepared.Count > 0)
                    EncodePreparedBertFeaturesCore(prepared, bertFeat, cancellationToken);
                if (timing)
                {
                    long t2 = Stopwatch.GetTimestamp();
                    Console.WriteLine($"[frontend_timing] lock={Stopwatch.GetElapsedTime(t0, t1).TotalMilliseconds:F1}ms bert={Stopwatch.GetElapsedTime(t1, t2).TotalMilliseconds:F1}ms segs={prepared.Count}");
                }
                return (res, phoneIds, bertFeat);
            }
            finally
            {
                _bertBatcher?.ExitFrontendScope();
            }
        }

        private void EncodePreparedBertFeatures(List<PreparedBertSegment> prepared, float[,] final)
            => EncodePreparedBertFeaturesCore(prepared, final, CancellationToken.None);

        private void EncodePreparedBertFeaturesCore(List<PreparedBertSegment> prepared, float[,] final, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (prepared.Count == 1)
            {
                var item = prepared[0];
                try
                {
                    var feat = _bert!.ExtractPrepared(item.Input, 0, cancellationToken);
                    CopyBertSegment(feat, item, final);
                }
                catch (OperationCanceledException)
                {
                    throw;
                }
                catch (Exception ex)
                {
                    LogBertWarning("EncodePreparedBertFeatures", item.TextLength, item.PhoneCount, ex, item.Input.Ids.Length);
                }
                return;
            }

            try
            {
                var inputs = new RobertaFeatureExtractor.BertInput[prepared.Count];
                for (int i = 0; i < prepared.Count; i++)
                    inputs[i] = prepared[i].Input;

                var features = _bert!.ExtractPreparedBatch(inputs, 0, cancellationToken);
                for (int i = 0; i < prepared.Count && i < features.Length; i++)
                    CopyBertSegment(features[i], prepared[i], final);
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch
            {
                // 隔离单段异常：回退到逐段提取，避免单个无效中文片段影响其余有效片段。
                foreach (var item in prepared)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    try
                    {
                        var feat = _bert!.ExtractPrepared(item.Input, 0, cancellationToken);
                        CopyBertSegment(feat, item, final);
                    }
                    catch (OperationCanceledException)
                    {
                        throw;
                    }
                    catch (Exception ex)
                    {
                        LogBertWarning("EncodePreparedBertFeatures", item.TextLength, item.PhoneCount, ex, item.Input.Ids.Length);
                    }
                }
            }
        }

        private static void CopyBertSegment(float[,] feat, PreparedBertSegment item, float[,] final)
        {
            int rows = Math.Min(feat.GetLength(0), item.PhoneCount);
            rows = Math.Min(rows, final.GetLength(0) - item.StartPhoneIndex);
            if (rows > 0)
                Buffer.BlockCopy(feat, 0, final, item.StartPhoneIndex * 1024 * sizeof(float), rows * 1024 * sizeof(float));
        }

        #region Helpers (Migrated from Program_V2)

        private static float[,] ComputeSpectrogram(float[] audio, int sampleRate, int fftSize = 2048, int hopLength = 640, int winLength = 2048)
        {
            int numBins = fftSize / 2 + 1;
            int padSize = (fftSize - hopLength) / 2;
            var paddedAudio = new float[audio.Length + padSize * 2];

            for (int i = 0; i < padSize; i++)
            {
                paddedAudio[i] = audio[Math.Min(padSize - i, audio.Length - 1)];
                paddedAudio[paddedAudio.Length - 1 - i] = audio[Math.Max(0, audio.Length - padSize + i - 1)];
            }
            Array.Copy(audio, 0, paddedAudio, padSize, audio.Length);

            int numFrames = (paddedAudio.Length - fftSize) / hopLength + 1;
            if (numFrames <= 0) numFrames = 1;

            var spec = new float[numBins, numFrames];
            var window = new float[winLength];
            for (int i = 0; i < winLength; i++) window[i] = 0.5f * (1 - MathF.Cos(2 * MathF.PI * i / winLength));

            for (int frame = 0; frame < numFrames; frame++)
            {
                int start = frame * hopLength;
                var real = new double[fftSize];
                for (int i = 0; i < fftSize && start + i < paddedAudio.Length; i++)
                    real[i] = paddedAudio[start + i] * (i < winLength ? window[i] : 0);

                for (int k = 0; k < numBins; k++)
                {
                    double sumReal = 0, sumImag = 0;
                    for (int n = 0; n < fftSize; n++)
                    {
                        double angle = -2.0 * Math.PI * k * n / fftSize;
                        sumReal += real[n] * Math.Cos(angle);
                        sumImag += real[n] * Math.Sin(angle);
                    }
                    spec[k, frame] = (float)Math.Sqrt(sumReal * sumReal + sumImag * sumImag + 1e-8);
                }
            }
            return spec;
        }


        private static float[,] ExtractMixedBertFeature(RobertaFeatureExtractor? bert, G2PResult res)
        {
            var final = new float[res.PhoneIds.Length, 1024];
            if (bert == null || res.Segments == null) return final;
            foreach (var seg in res.Segments)
            {
                if (seg.Language == PhoneLanguage.Chinese && !string.IsNullOrWhiteSpace(seg.Text) && seg.Word2Ph.Length > 0)
                {
                    try
                    {
                        var feat = bert.Extract(seg.Text, seg.Word2Ph, seg.PhoneSpans);
                        int rows = Math.Min(feat.GetLength(0), seg.PhoneCount);
                        rows = Math.Min(rows, res.PhoneIds.Length - seg.StartPhoneIndex);
                        if (rows > 0) Buffer.BlockCopy(feat, 0, final, seg.StartPhoneIndex * 1024 * sizeof(float), rows * 1024 * sizeof(float));
                    }
                    catch (Exception ex)
                    {
                        LogBertWarning("ExtractMixedBertFeature", seg.Text.Length, seg.PhoneCount, ex);
                    }
                }
            }
            return final;
        }

        private static float[,] ConvertTo2D(float[,] bert)
        {
            int rows = bert.GetLength(0);
            int cols = bert.GetLength(1);
            var transposed = new float[cols, rows];
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    transposed[j, i] = bert[i, j];
            return transposed;
        }

        private static float[]? LoadNpyFloat32(string path)
        {
            try
            {
                using var fs = File.OpenRead(path);
                using var br = new BinaryReader(fs);
                br.ReadBytes(6); // Magic
                byte major = br.ReadByte(); br.ReadByte(); // Version
                int headerLen = major == 1 ? br.ReadUInt16() : (int)br.ReadUInt32();
                var header = System.Text.Encoding.ASCII.GetString(br.ReadBytes(headerLen));
                int totalElements = 1;
                int shapeStart = header.IndexOf("'shape':");
                if (shapeStart >= 0)
                {
                    int pStart = header.IndexOf('(', shapeStart);
                    int pEnd = header.IndexOf(')', shapeStart);
                    if (pStart >= 0 && pEnd > pStart)
                    {
                        var dims = header.Substring(pStart + 1, pEnd - pStart - 1).Split(',', StringSplitOptions.RemoveEmptyEntries);
                        foreach (var dim in dims) if (int.TryParse(dim.Trim(), out int d)) totalElements *= d;
                    }
                }
                var data = new float[totalElements];
                for (int i = 0; i < totalElements; i++) data[i] = br.ReadSingle();
                return data;
            }
            catch { return null; }
        }

        #endregion

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;

            SharedFrontendResources? frontend;
            RobertaFeatureExtractor? bert;
            BertBatcher? bertBatcher;
            JapaneseG2P? japaneseG2p;
            lock (_resourceLock)
            {
                frontend = _frontendResources;
                bert = _bert;
                bertBatcher = _bertBatcher;
                japaneseG2p = _japaneseG2p;
                _frontendResources = null;
                _bert = null;
                _bertBatcher = null;
                _japaneseG2p = null;
                _chineseG2p = null;
                _englishG2p = null;
                _mixedG2p = null;
            }

            if (frontend != null)
            {
                frontend.Release();
            }
            else if (_ownsFrontendResources)
            {
                bert?.Dispose();
                bertBatcher?.Dispose();
                japaneseG2p?.Dispose();
            }
            _ownsFrontendResources = false;

            _engine.Dispose();
        }
    }

    /// <summary>
    /// 引用计数的前端资源持有者（BERT 提取器、日语 G2P 等可释放对象）。
    /// 模板引擎创建时初始引用计数为 1，共享实例通过 <see cref="Acquire"/> 增加引用，
    /// 最后一个引用释放时一次性释放全部前端资源。
    /// </summary>
    internal sealed class SharedFrontendResources : IDisposable
    {
        private readonly IDisposable?[] _resources;
        private int _refCount = 1;

        public SharedFrontendResources(params IDisposable?[] resources)
        {
            _resources = resources ?? Array.Empty<IDisposable?>();
        }

        internal int RefCount => Volatile.Read(ref _refCount);

        public void Acquire()
        {
            while (true)
            {
                int current = Volatile.Read(ref _refCount);
                if (current <= 0)
                    throw new ObjectDisposedException(nameof(SharedFrontendResources));
                if (Interlocked.CompareExchange(ref _refCount, current + 1, current) == current)
                    return;
            }
        }

        public void Release()
        {
            if (Interlocked.Decrement(ref _refCount) == 0)
                DisposeResources();
        }

        public void Dispose() => Release();

        private void DisposeResources()
        {
            foreach (var resource in _resources)
            {
                try { resource?.Dispose(); }
                catch { /* best effort */ }
            }
        }
    }

    /// <summary>
    /// 单次请求的参考音频/参考文本不可变快照。
    /// 推理期间只读取该快照，不再读写 TtsEngineV2 上的可变参考字段。
    /// </summary>
    internal sealed class ReferenceState
    {
        public ReferenceState(string avatarId, string referenceId,
            long[] refPhoneIds, float[,] refBert, long[] promptCodes,
            float[,] referSpec, float[]? svEmb, V5PromptState? v5Prompt)
        {
            AvatarId = avatarId;
            ReferenceId = referenceId;
            RefPhoneIds = refPhoneIds;
            RefBert = refBert;
            PromptCodes = promptCodes;
            ReferSpec = referSpec;
            SvEmb = svEmb;
            V5Prompt = v5Prompt;
        }

        public string AvatarId { get; }
        public string ReferenceId { get; }
        public long[] RefPhoneIds { get; }
        public float[,] RefBert { get; }
        public long[] PromptCodes { get; }
        public float[,] ReferSpec { get; }
        public float[]? SvEmb { get; }
        public V5PromptState? V5Prompt { get; }
    }

    /// <summary>
    /// 实例级参考快照缓存（FIFO 淘汰，最多 <see cref="DefaultCapacity"/> 项）。
    /// 调用方必须持有共享的参考锁后再访问。
    /// </summary>
    internal sealed class ReferenceCache
    {
        public const int DefaultCapacity = 4;

        private readonly int _capacity;
        private readonly Dictionary<(string AvatarId, string ReferenceId), ReferenceState> _entries = new();
        private readonly List<(string AvatarId, string ReferenceId)> _order = new();

        public ReferenceCache(int capacity = DefaultCapacity)
        {
            if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity));
            _capacity = capacity;
        }

        public int Count => _entries.Count;

        public bool TryGet(string avatarId, string referenceId, out ReferenceState state)
            => _entries.TryGetValue((avatarId, referenceId), out state!);

        public void Add(string avatarId, string referenceId, ReferenceState state)
        {
            var key = (avatarId, referenceId);
            if (_entries.ContainsKey(key))
            {
                _entries[key] = state;
                return;
            }

            while (_entries.Count >= _capacity && _order.Count > 0)
            {
                var oldest = _order[0];
                _order.RemoveAt(0);
                _entries.Remove(oldest);
            }

            _entries[key] = state;
            _order.Add(key);
        }

        public void CopyFrom(ReferenceCache other)
        {
            _entries.Clear();
            _order.Clear();
            foreach (var key in other._order)
            {
                if (other._entries.TryGetValue(key, out var state))
                {
                    _entries[key] = state;
                    _order.Add(key);
                }
            }
        }
    }
}

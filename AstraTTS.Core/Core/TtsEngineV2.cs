using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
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

        private long[] _refPhoneIds = Array.Empty<long>();
        private float[,] _refBert = new float[0, 0];
        private long[] _promptCodes = Array.Empty<long>();
        private float[,] _referSpec = new float[0, 0];
        private float[]? _svEmb;

        // V5 参考状态（32 kHz 线性谱 + 100 通道归一化 log-mel）
        private float[]? _v5ReferSpec;
        private int _v5ReferSpecLen;
        private float[]? _v5ReferMel;
        private int _v5ReferMelLen;

        private TTSConfig? _config;
        private V2ModelConfig? _modelConfig;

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

            await Task.Run(() =>
            {
                // 加载动态符号
                var modelConfigPath = Path.Combine(config.ModelsV2Dir, "config.json");
                if (File.Exists(modelConfigPath))
                {
                    _modelConfig = V2ModelConfig.Load(modelConfigPath);
                    if (_modelConfig.SymbolToId != null)
                    {
                        Symbols.LoadDynamicSymbols(_modelConfig.SymbolToId);
                    }
                }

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
                IBertEncoder nativeBert = SafetensorsBertEncoder.Load(weightsPath);
                Console.WriteLine($"[V2] safetensors BERT (RoBERTa) 已加载（{nativeBert.ComputeBackend}）");
                Parallel.Invoke(
                    () => _engine.LoadModels(config.ModelsV2Dir, config, nativeBert),
                    () =>
                    {
                        if (File.Exists(config.TokenizerJsonPath))
                            _bert = new RobertaFeatureExtractor(config.BertModelPath, config.TokenizerJsonPath, null, nativeBert);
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

            // 预处理参考音频
            await Task.Run(PrepareReference);
        }

        /// <summary>
        /// 从另一个引擎实例共享核心资源（用于池化中的内存复用模式）
        /// </summary>
        public void ShareResourcesFrom(TtsEngineV2 other)
        {
            _engine.ShareModelsFrom(other._engine);
            _bert = other._bert;
            _chineseG2p = other._chineseG2p;
            _englishG2p = other._englishG2p;
            _japaneseG2p = other._japaneseG2p;
            _mixedG2p = other._mixedG2p;
            _modelConfig = other._modelConfig;
            _config = other._config;

            // 参考特征/音素必须一起共享：复用模式下池内实例不会重新执行 PrepareReference，
            // 否则 _refPhoneIds / _promptCodes / _referSpec 为空，GPT 与 SoVITS 都会拿到空参考。
            _refPhoneIds = other._refPhoneIds;
            _refBert = other._refBert;
            _promptCodes = other._promptCodes;
            _referSpec = other._referSpec;
            _svEmb = other._svEmb;
            _v5ReferSpec = other._v5ReferSpec;
            _v5ReferSpecLen = other._v5ReferSpecLen;
            _v5ReferMel = other._v5ReferMel;
            _v5ReferMelLen = other._v5ReferMelLen;
        }


        private void PrepareReference()
        {
            if (_config == null) return;

            // 优先使用 Avatar 系统
            string refPath;
            string refText;
            string? refLanguage = null;

            var avatar = _config.GetDefaultAvatar();
            if (avatar != null)
            {
                var reference = avatar.GetDefaultReference();
                if (reference != null)
                {
                    refPath = reference.GetFullAudioPath(_config.AvatarsDir, avatar.Id);
                    refText = reference.Text;
                    refLanguage = reference.Language;
                }
                else
                {
                    Console.WriteLine("警告: 未配置参考音频，请在 Avatars 中添加配置。");
                    return;
                }
            }
            else
            {
                Console.WriteLine("警告: 未配置参考音频，请在 Avatars 中添加配置。");
                return;
            }

            if (!File.Exists(refPath))
            {
                Console.WriteLine($"警告: 参考音频文件不存在: {refPath}");
                return;
            }

            float[] audio16k = AudioHelper.ReadWav(refPath, 16000);

            // 提取特征
            var sslContent = _engine.ExtractSSL(audio16k);
            _promptCodes = _engine.EncodeVQ(sslContent);

            if (_engine.IsV5)
            {
                // V5 的参考声学特征必须使用 32 kHz：
                //  - 线性幅度谱（ref_enc 输入，n_fft=2048 / hop=640 / center=false）
                //  - 100 通道 log-mel（CFM prompt，n_fft=1280 / hop=320），归一化到 [-1, 1]
                int referSr = _engine.V5Config.ReferSamplingRate;
                float[] audioRef = AudioHelper.ReadWav(refPath, referSr);
                var (spec, specLen, mel, melLen) = _engine.RunV5Frontend(audioRef);
                _v5ReferSpec = spec;
                _v5ReferSpecLen = specLen;
                _v5ReferMel = mel;
                _v5ReferMelLen = melLen;
                _referSpec = new float[0, 0];
                Console.WriteLine($"[V5] 参考音频前端完成: {audioRef.Length} 采样 @ {referSr}Hz, " +
                                  $"spec={specLen} 帧, mel={melLen} 帧");
            }
            else
            {
                float[] audioRef = AudioHelper.ReadWav(refPath, _engine.SamplingRate);
                _referSpec = ComputeSpectrogram(audioRef, _engine.SamplingRate,
                    fftSize: _modelConfig?.Data?.FilterLength ?? 2048,
                    hopLength: _modelConfig?.Data?.HopLength ?? (_engine.SamplingRate == 48000 ? 512 : 640),
                    winLength: _modelConfig?.Data?.WinLength ?? 2048);
            }

            // Pro 版本处理说话人嵌入 (仅 v2Pro/v2ProPlus；V5 不使用 sv_emb)
            if (!_engine.IsV5 && _engine.ModelVersion.Contains("Pro", StringComparison.OrdinalIgnoreCase))
            {
                // V2 引擎已移除 ONNX Runtime 路径（sv.onnx 推理），说话人嵌入必须由模型目录下的 sv_emb.npy 提供。
                string npyPath = Path.Combine(_config.ModelsV2Dir, "sv_emb.npy");
                if (!File.Exists(npyPath))
                    throw new FileNotFoundException(
                        $"V2ProPlus 需要说话人嵌入文件 sv_emb.npy（sv.onnx 推理路径已移除）: {npyPath}");
                _svEmb = LoadNpyFloat32(npyPath);
                if (_svEmb == null || _svEmb.Length != 20480)
                    throw new InvalidDataException($"sv_emb.npy 格式无效（期望 20480 个 float32）: {npyPath}");
            }

            // 为参考音频构建合适的 G2P（如果语种不在全局允许列表，临时扩展）
            MixedLanguageG2P refG2p = _mixedG2p!;
            if (!string.IsNullOrEmpty(refLanguage))
            {
                var refLangs = new List<string>(_config.G2P.Languages ?? new List<string> { "zh", "en" });
                var lower = refLanguage.ToLowerInvariant();
                if (!refLangs.Contains(lower))
                {
                    refLangs.Add(lower == "jp" ? "ja" : lower);
                    refG2p = new MixedLanguageG2P(_chineseG2p!, _englishG2p!, _japaneseG2p, refLangs);
                    refG2p.DebugMode = _config.DebugMode;
                }
            }
            else
            {
                // 参考音频未设置语种 → 自动检测：如果文本包含假名或日语特征，临时允许日语
                bool hasJaHints = refText.Any(c => (c >= 0x3040 && c <= 0x309F) || (c >= 0x30A0 && c <= 0x30FF) || c == 0x30FC || c == 0x300C || c == 0x300D || c == 0x3005);
                if (hasJaHints)
                {
                    refLanguage = "ja";
                    var refLangs = new List<string>(_config.G2P.Languages ?? new List<string> { "zh", "en" });
                    if (!refLangs.Contains("ja")) refLangs.Add("ja");
                    refG2p = new MixedLanguageG2P(_chineseG2p!, _englishG2p!, _japaneseG2p, refLangs);
                    refG2p.DebugMode = _config.DebugMode;
                }
            }

            var res = refG2p.Process(refText, refLanguage);
            _refPhoneIds = Symbols.HasDynamicSymbols ? Symbols.GetIdsV2(res.Phones) : Symbols.GetIds(res.Phones);
            _refBert = ExtractMixedBertFeature(_bert, res);

            if (_engine.IsV5)
            {
                if (_v5ReferSpec == null || _v5ReferMel == null)
                    throw new InvalidOperationException("V5 参考音频前端未执行");
                _engine.SetV5Prompt(_promptCodes, _refPhoneIds, _v5ReferSpec, _v5ReferSpecLen, _v5ReferMel, _v5ReferMelLen);
                Console.WriteLine($"[V5] 参考状态已设置: prompt_semantic={_promptCodes.Length}, prompt_phones={_refPhoneIds.Length}");
            }
        }

        public async Task<TtsResult> PredictAsync(string text, TtsOptions options)
        {
            // 识别全文语言倾向
            var overallMode = LanguageDetector.DetectMode(text);
            string? globalLangHint = (overallMode == LanguageDetector.LanguageMode.Japanese) ? "ja" : null;

            return await Task.Run(() =>
            {
                _engine.Stats.Reset();
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();

                var (res, phoneIds, bertFeat) = ProcessFrontend(text, options, globalLangHint);
                _engine.Stats.FrontendMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

                var semanticTokens = _engine.InferTokens(
                    _refPhoneIds, ConvertTo2D(_refBert),
                    phoneIds, ConvertTo2D(bertFeat),
                    _promptCodes,
                    res.LanguageTags,
                    options,
                    topK: options.TopK,
                    temperature: options.Temperature
                );

                var audio = _engine.RunSoVITS(
                    semanticTokens,
                    phoneIds,
                    _referSpec,
                    _svEmb,
                    options.NoiseScale,
                    options.Speed,
                    options.SampleSteps,
                    options.CfgRate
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
            });
        }

        public async IAsyncEnumerable<float[]> PredictStreamAsync(string text, TtsOptions options, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            _engine.Stats.Reset();
            // 识别全文语言倾向
            var overallMode = LanguageDetector.DetectMode(text);
            string? globalLangHint = (overallMode == LanguageDetector.LanguageMode.Japanese) ? "ja" : null;

            var (res, phoneIds, bertFeat) = ProcessFrontend(text, options, globalLangHint);

            // V5 的真正流式（上游 stream_v5_windows 的移植）已经在 InferStream 的 v5 分支里，
            // 这里不再单独退化为整句合成。
            await foreach (var chunk in _engine.InferStream(
                _refPhoneIds, ConvertTo2D(_refBert),
                phoneIds, ConvertTo2D(bertFeat),
                _promptCodes, _referSpec, _svEmb,
                res.LanguageTags, options,
                topK: options.TopK,
                temperature: options.Temperature,
                noiseScale: options.NoiseScale,
                speed: options.Speed,
                chunkSize: options.StreamingChunkSize,
                cancellationToken: cancellationToken).WithCancellation(cancellationToken))
            {
                if (chunk.Length > 0)
                {
                    yield return chunk;
                }
            }
        }

        private (G2PResult res, long[] phoneIds, float[,] bert) ProcessFrontend(string text, TtsOptions options, string? explicitLanguage = null)
        {
            // 仅进行标点符号归一化，有助于后续语种识别
            string normalized = LanguageDetector.NormalizePunctuation(text);

            // 统一使用 MixedLanguageG2P 处理
            MixedLanguageG2P g2p = _mixedG2p!;
            if (options.Languages != null && options.Languages.Count > 0)
            {
                g2p = new MixedLanguageG2P(_chineseG2p!, _englishG2p!, _japaneseG2p, options.Languages);
                g2p.DebugMode = _config?.DebugMode ?? false;
            }

            var res = g2p.Process(normalized, explicitLanguage, options.G2PPriorityMode);

            var mode = LanguageDetector.DetectMode(res.NormalizedText);
            float[,] bertFeat;
            if (mode == LanguageDetector.LanguageMode.Chinese || mode == LanguageDetector.LanguageMode.Mixed)
                bertFeat = ExtractMixedBertFeature(_bert, res);
            else
                bertFeat = new float[res.PhoneIds.Length, 1024];

            long[] phoneIds = Symbols.HasDynamicSymbols ? Symbols.GetIdsV2(res.Phones) : Symbols.GetIds(res.Phones);
            return (res, phoneIds, bertFeat);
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
                        var feat = bert.Extract(seg.Text, seg.Word2Ph);
                        int rows = Math.Min(feat.GetLength(0), seg.PhoneCount);
                        rows = Math.Min(rows, res.PhoneIds.Length - seg.StartPhoneIndex);
                        if (rows > 0) Buffer.BlockCopy(feat, 0, final, seg.StartPhoneIndex * 1024 * sizeof(float), rows * 1024 * sizeof(float));
                    }
                    catch { }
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
            _engine.Dispose();
            _bert?.Dispose();
        }
    }
}

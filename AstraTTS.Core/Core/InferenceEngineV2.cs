using System.Buffers;
using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using AstraTTS.Core.Frontend.G2P.Common;

namespace AstraTTS.Core.Core
{
    /// <summary>
    /// 新版推理引擎 (基于 GPT-SoVITS_minimal_inference 架构)
    /// 支持:
    /// - 新的模型结构 (gpt_encoder + gpt_step + sovits)
    /// - KV-Cache 预分配
    /// - 语速调节
    /// - 流式推理
    /// </summary>
    public class InferenceEngineV2 : IDisposable
    {
        public bool DebugMode { get; set; } = false;

        /// <summary>
        /// 是否为共享模式。如果是共享模式，Dispose 不会释放 Session。
        /// </summary>
        public bool IsShared { get; set; } = false;

        private void DebugLog(string message)
        {
            if (DebugMode) Console.WriteLine($"[V2] {message}");
        }

        private AstraTTS.Core.Config.TTSConfig? _config;

        // ============================================================
        // ONNX Sessions
        // ============================================================
        private InferenceSession? _sslSession;       // ssl.onnx (HuBERT)
        private InferenceSession? _bertSession;      // bert.onnx
        private InferenceSession? _vqEncoderSession; // vq_encoder.onnx
        private InferenceSession? _gptEncoderSession;// gpt_encoder.onnx
        private InferenceSession? _gptStepSession;   // gpt_step.onnx
        private InferenceSession? _sovitsSession;    // sovits.onnx
        private InferenceSession? _svSession;        // sv.onnx (ERes2NetV2, V2ProPlus)
        private InferenceSession? _cfmStepSession;   // cfm_step.onnx (V5 Flow Matching)
        private InferenceSession? _vocoderSession;   // vocoder_48k.onnx / vocoder.onnx (V5 48kHz Vocoder)

        // ============================================================
        // 模型配置
        // ============================================================
        private Config.V2ModelConfig? _modelConfig;
        private int _maxKvLen = 2000; // 默认值改为 2000，与 minimal_inference 一致
        private int[] _kvCacheShape = { 24, 1, 2000, 512 }; // 从模型动态获取
        private string _modelVersion = "v2";
        private bool _isProVersion = false;
        private bool _isV5 = false;

        // ============================================================
        // 随机采样器
        // ============================================================
        private readonly Random _random = new Random();

        // ============================================================
        // 属性
        // ============================================================
        public int SamplingRate => _modelConfig?.Data?.SamplingRate ?? (_isV5 ? 48000 : 32000);
        public string ModelVersion => _modelVersion;
        public bool IsV5 => _isV5;
        public bool IsLoaded => _sslSession != null && (_sovitsSession != null || (_cfmStepSession != null && _vocoderSession != null));

        // ============================================================
        // Session 配置
        // ============================================================
        public SessionOptions CreateSessionOptions(AstraTTS.Core.Config.TTSConfig config)
        {
            var options = new SessionOptions();

            bool isMac = System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX);

            // 线程配置 (与 Win/Linux 保持一致，由用户在 config 显式指定)
            options.IntraOpNumThreads = config.IntraOpNumThreads;
            options.InterOpNumThreads = config.InterOpNumThreads;
            options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;

            // 图优化级别
            options.GraphOptimizationLevel = config.GraphOptimizationLevel switch
            {
                0 => GraphOptimizationLevel.ORT_DISABLE_ALL,
                1 => GraphOptimizationLevel.ORT_ENABLE_BASIC,
                2 => GraphOptimizationLevel.ORT_ENABLE_ALL,
                _ => GraphOptimizationLevel.ORT_DISABLE_ALL // V2 默认禁用以兼容旧模型
            };

            // 内存优化
            options.EnableCpuMemArena = true;

            // mac 调度延迟较大，开启 spinning 反而能降低延迟
            options.AddSessionConfigEntry("session.intra_op.allow_spinning", isMac ? "1" : "0");

            if (config.UseDirectML && System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.Windows))
            {
                options.EnableMemoryPattern = false;
                options.AppendExecutionProvider_DML(0);
                DebugLog("DirectML 加速已启用");
            }
            else if (isMac && config.UseCoreML)
            {
                options.EnableMemoryPattern = false;
                try
                {
                    var coremlOptions = new Dictionary<string, string>
                    {
                        ["EnableOnSubgraphs"] = (config.CoreMLFlags & 0x2) != 0 ? "1" : "0",
                        ["MLComputeUnits"] = (config.CoreMLFlags & 0x4) != 0 ? "ANEOnly" : "ALL",
                        ["ModelFormat"] = (config.CoreMLFlags & 0x10) != 0 ? "MLProgram" : "NeuralNetwork",
                        ["RequireStaticInputShapes"] = (config.CoreMLFlags & 0x8) != 0 ? "1" : "0",
                    };
                    options.AppendExecutionProvider("CoreML", coremlOptions);
                    DebugLog($"CoreML 加速已启用 (V2/macOS) flags=0x{config.CoreMLFlags:X}");
                }
                catch (Exception ex)
                {
                    DebugLog($"⚠️ CoreML 加速启用失败，已回退至 CPU: {ex.Message}");
                    options.EnableMemoryPattern = true;
                }
            }
            else
            {
                if (config.UseDirectML)
                    DebugLog("DirectML 仅在 Windows 上可用，当前环境将回退至 CPU");
                options.EnableMemoryPattern = true;
            }

            return options;
        }

        private static int GetMacPerformanceCoreCount()
        {
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = "sysctl",
                    Arguments = "-n hw.perflevel0.physicalcpu",
                    RedirectStandardOutput = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                using var p = Process.Start(psi);
                if (p != null)
                {
                    string output = p.StandardOutput.ReadToEnd().Trim();
                    p.WaitForExit(500);
                    if (int.TryParse(output, out int v) && v > 0) return v;
                }
            }
            catch { }
            return Math.Max(1, Environment.ProcessorCount / 2);
        }

        // ============================================================
        // 模型加载
        // ============================================================
        public void LoadModels(string modelDir, AstraTTS.Core.Config.TTSConfig config)
        {
            _config = config;
            this.DebugMode = config.DebugMode;
            var options = CreateSessionOptions(config);

            var sw = Stopwatch.StartNew();
            Console.WriteLine($"[V2] 加载模型目录: {modelDir}");

            // 加载配置
            var configPath = Path.Combine(modelDir, "config.json");
            _modelConfig = Config.V2ModelConfig.Load(configPath);
            _maxKvLen = _modelConfig.ExportOptions?.MaxLen ?? 1000;
            _modelVersion = _modelConfig.Model?.Version ?? "v2";
            _isProVersion = _modelVersion.Contains("Pro", StringComparison.OrdinalIgnoreCase);
            _isV5 = _modelVersion.Contains("v5", StringComparison.OrdinalIgnoreCase) || (_modelConfig.Data?.SamplingRate == 48000);

            Console.WriteLine($"[V2] 模型版本: {_modelVersion} (IsV5: {_isV5}), 采样率: {SamplingRate}Hz, KV-Cache 最大长度: {_maxKvLen}");

            // 并行加载所有模型
            var tasks = new List<Action>
            {
                () => _sslSession = new InferenceSession(Path.Combine(modelDir, "ssl.onnx"), options),
                () => _bertSession = new InferenceSession(Path.Combine(modelDir, "bert.onnx"), options),
                () => _vqEncoderSession = new InferenceSession(Path.Combine(modelDir, "vq_encoder.onnx"), options),
                () => _gptEncoderSession = new InferenceSession(Path.Combine(modelDir, "gpt_encoder.onnx"), options),
                () => _gptStepSession = new InferenceSession(Path.Combine(modelDir, "gpt_step.onnx"), options),
            };

            var sovitsPath = Path.Combine(modelDir, "sovits.onnx");
            if (File.Exists(sovitsPath))
            {
                tasks.Add(() => _sovitsSession = new InferenceSession(sovitsPath, options));
            }

            var cfmPath = Path.Combine(modelDir, "cfm_step.onnx");
            if (File.Exists(cfmPath))
            {
                tasks.Add(() => _cfmStepSession = new InferenceSession(cfmPath, options));
            }

            var vocoderPath = Path.Combine(modelDir, "vocoder_48k.onnx");
            if (!File.Exists(vocoderPath))
            {
                vocoderPath = Path.Combine(modelDir, "vocoder.onnx");
            }
            if (File.Exists(vocoderPath))
            {
                tasks.Add(() => _vocoderSession = new InferenceSession(vocoderPath, options));
            }

            Parallel.Invoke(tasks.ToArray());

            if (_sovitsSession != null)
                Console.WriteLine("[V2] SoVITS 模型已加载");
            if (_cfmStepSession != null && _vocoderSession != null)
                Console.WriteLine("[V2] V5 条件流匹配 (CFM) 与 48kHz 声码器模型已加载");

            // 加载 SV 模型 (V2ProPlus 需要)
            if (_isProVersion)
            {
                var svPath = Path.Combine(modelDir, "sv.onnx");
                if (File.Exists(svPath))
                {
                    _svSession = new InferenceSession(svPath, options);
                    Console.WriteLine("[V2] SV 模型 (ERes2NetV2) 已加载");
                }
                else
                {
                    Console.WriteLine("[V2] ⚠️ 未找到 sv.onnx，V2ProPlus 颠音功能可能受限");
                }
            }

            // 从 gpt_step 模型获取实际的 KV Cache 形状
            try
            {
                var kCacheInput = _gptStepSession!.InputMetadata["k_cache"];
                var dims = kCacheInput.Dimensions;
                if (dims.Length == 4)
                {
                    // 处理动态维度：ONNX 用 -1 表示动态维度，需要替换为实际值
                    int layers = dims[0] > 0 ? dims[0] : 24;      // 层数
                    int batchSize = dims[1] > 0 ? dims[1] : 1;    // 批次大小，通常为 1
                    int maxLen = dims[2] > 0 ? dims[2] : 2000;    // 最大序列长度
                    int headDim = dims[3] > 0 ? dims[3] : 512;    // 注意力头维度

                    _kvCacheShape = new[] { layers, batchSize, maxLen, headDim };
                    _maxKvLen = maxLen;
                    Console.WriteLine($"[V2] KV Cache 形状: [{layers}, {batchSize}, {maxLen}, {headDim}] (原始: [{dims[0]}, {dims[1]}, {dims[2]}, {dims[3]}])");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[V2] ⚠️ 无法从模型读取 KV Cache 形状，使用默认值: {ex.Message}");
            }

            sw.Stop();
            Console.WriteLine($"[V2] 模型加载完成，耗时: {sw.ElapsedMilliseconds}ms");
        }

        /// <summary>
        /// 从另一个实例共享模型会话
        /// </summary>
        public void ShareModelsFrom(InferenceEngineV2 other)
        {
            _sslSession = other._sslSession;
            _bertSession = other._bertSession;
            _vqEncoderSession = other._vqEncoderSession;
            _gptEncoderSession = other._gptEncoderSession;
            _gptStepSession = other._gptStepSession;
            _sovitsSession = other._sovitsSession;
            _svSession = other._svSession;
            _cfmStepSession = other._cfmStepSession;
            _vocoderSession = other._vocoderSession;
            _modelConfig = other._modelConfig;
            _maxKvLen = other._maxKvLen;
            _kvCacheShape = other._kvCacheShape;
            _modelVersion = other._modelVersion;
            _isProVersion = other._isProVersion;
            _isV5 = other._isV5;
            _config = other._config;
            IsShared = true;
        }

        // ============================================================
        // SSL 特征提取 (HuBERT)
        // ============================================================
        public float[] ExtractSSL(float[] audio16k)
        {
            if (_sslSession == null) throw new InvalidOperationException("SSL 模型未加载");

            var inputTensor = new DenseTensor<float>(audio16k, new[] { 1, audio16k.Length });
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("audio", inputTensor)
            };

            using var results = _sslSession.Run(inputs);
            var output = results.First().AsTensor<float>();

            // 输出形状: [1, 768, T]
            DebugLog($"SSL 输出形状: [1, {output.Dimensions[1]}, {output.Dimensions[2]}]");

            return output.ToArray();
        }

        // ============================================================
        // VQ 编码
        // ============================================================
        public long[] EncodeVQ(float[] sslContent)
        {
            if (_vqEncoderSession == null) throw new InvalidOperationException("VQ Encoder 未加载");

            int T = sslContent.Length / 768;
            var inputTensor = new DenseTensor<float>(sslContent, new[] { 1, 768, T });
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("ssl_content", inputTensor)
            };

            using var results = _vqEncoderSession.Run(inputs);
            var codes = results.First().AsTensor<long>();

            DebugLog($"VQ 编码输出: {codes.Dimensions[2]} tokens");

            // 返回 [T] 形状的 codes
            return codes.ToArray();
        }

        // ============================================================
        // BERT 特征提取
        // ============================================================
        public float[] ExtractBERT(long[] inputIds, long[] attentionMask, long[] tokenTypeIds)
        {
            if (_bertSession == null) throw new InvalidOperationException("BERT 模型未加载");

            int seqLen = inputIds.Length;
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(inputIds, new[] { 1, seqLen })),
                NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(attentionMask, new[] { 1, seqLen })),
                NamedOnnxValue.CreateFromTensor("token_type_ids", new DenseTensor<long>(tokenTypeIds, new[] { 1, seqLen }))
            };

            using var results = _bertSession.Run(inputs);
            var hiddenStates = results.First().AsTensor<float>();

            DebugLog($"BERT 输出形状: [{hiddenStates.Dimensions[0]}, {hiddenStates.Dimensions[1]}, {hiddenStates.Dimensions[2]}]");

            return hiddenStates.ToArray();
        }

        // ============================================================
        // 计算 FBank 特征 (Kaldi 风格 80-bin)
        // ============================================================
        /// <summary>
        /// 计算 Kaldi 风格的 FBank 特征，用于 SV 模型
        /// </summary>
        /// <param name="audio16k">16kHz 单声道音频</param>
        /// <returns>FBank 特征 [T, 80]</returns>
        public float[,] ComputeFBank(float[] audio16k)
        {
            // FBank 参数 (Kaldi 默认值)
            const int sampleRate = 16000;
            const int numMelBins = 80;
            const float frameLengthMs = 25.0f;
            const float frameShiftMs = 10.0f;
            const int nFft = 512;

            int frameLength = (int)(sampleRate * frameLengthMs / 1000);  // 400
            int frameShift = (int)(sampleRate * frameShiftMs / 1000);    // 160
            int numFrames = (audio16k.Length - frameLength) / frameShift + 1;

            if (numFrames <= 0)
            {
                return new float[1, numMelBins];  // 音频太短
            }

            var fbank = new float[numFrames, numMelBins];

            // 简化实现：使用基本的 FFT 和 Mel 滤波器
            // 实际应用中应使用与 Python Kaldi 一致的实现
            var melFilters = CreateMelFilterBank(nFft / 2 + 1, numMelBins, sampleRate, 20, sampleRate / 2);
            var window = CreateHannWindow(frameLength);

            for (int frame = 0; frame < numFrames; frame++)
            {
                int offset = frame * frameShift;

                // 加窗
                var windowed = new double[nFft];
                for (int i = 0; i < frameLength && offset + i < audio16k.Length; i++)
                {
                    windowed[i] = audio16k[offset + i] * window[i];
                }

                // FFT (简化版本 - 使用 MathNet 或其他库效果更好)
                var spectrum = ComputePowerSpectrum(windowed);

                // Mel 滤波器组
                for (int mel = 0; mel < numMelBins; mel++)
                {
                    double sum = 0;
                    for (int k = 0; k < spectrum.Length; k++)
                    {
                        sum += spectrum[k] * melFilters[mel, k];
                    }
                    fbank[frame, mel] = (float)Math.Log(Math.Max(sum, 1e-10));
                }
            }

            DebugLog($"FBank 特征: [{numFrames}, {numMelBins}]");
            return fbank;
        }

        // 创建 Hann 窗函数
        private static double[] CreateHannWindow(int length)
        {
            var window = new double[length];
            for (int i = 0; i < length; i++)
            {
                window[i] = 0.5 * (1 - Math.Cos(2 * Math.PI * i / (length - 1)));
            }
            return window;
        }

        // 创建 Mel 滤波器组
        private static double[,] CreateMelFilterBank(int numFftBins, int numMelBins, int sampleRate, double lowFreq, double highFreq)
        {
            var filters = new double[numMelBins, numFftBins];

            // Hz to Mel
            Func<double, double> hzToMel = hz => 1127.0 * Math.Log(1 + hz / 700.0);
            Func<double, double> melToHz = mel => 700.0 * (Math.Exp(mel / 1127.0) - 1);

            double melLow = hzToMel(lowFreq);
            double melHigh = hzToMel(highFreq);
            double melStep = (melHigh - melLow) / (numMelBins + 1);

            var melPoints = new double[numMelBins + 2];
            for (int i = 0; i < melPoints.Length; i++)
            {
                melPoints[i] = melLow + i * melStep;
            }

            var hzPoints = melPoints.Select(m => melToHz(m)).ToArray();
            var binPoints = hzPoints.Select(hz => (int)Math.Floor((numFftBins - 1) * 2 * hz / sampleRate)).ToArray();

            for (int m = 0; m < numMelBins; m++)
            {
                int left = binPoints[m];
                int center = binPoints[m + 1];
                int right = binPoints[m + 2];

                for (int k = left; k <= center && k < numFftBins; k++)
                {
                    if (center != left)
                        filters[m, k] = (double)(k - left) / (center - left);
                }
                for (int k = center; k <= right && k < numFftBins; k++)
                {
                    if (right != center)
                        filters[m, k] = (double)(right - k) / (right - center);
                }
            }

            return filters;
        }

        // 计算功率谱 (简化版 FFT)
        private static double[] ComputePowerSpectrum(double[] signal)
        {
            int n = signal.Length;
            int halfN = n / 2 + 1;
            var spectrum = new double[halfN];

            // 简化 DFT (实际应用应使用 FFT 库)
            for (int k = 0; k < halfN; k++)
            {
                double realSum = 0, imagSum = 0;
                for (int t = 0; t < n; t++)
                {
                    double angle = -2 * Math.PI * k * t / n;
                    realSum += signal[t] * Math.Cos(angle);
                    imagSum += signal[t] * Math.Sin(angle);
                }
                spectrum[k] = (realSum * realSum + imagSum * imagSum) / n;
            }

            return spectrum;
        }

        // ============================================================
        // 说话人嵌入提取 (SV / ERes2NetV2)
        // ============================================================
        /// <summary>
        /// 从 16kHz 音频提取说话人嵌入 (20480 维)
        /// 仅适用于 V2ProPlus 模型
        /// </summary>
        public float[]? ExtractSpeakerEmbedding(float[] audio16k)
        {
            if (_svSession == null)
            {
                DebugLog("SV 模型未加载，无法提取说话人嵌入");
                return null;
            }

            // 1. 计算 FBank 特征
            var fbank = ComputeFBank(audio16k);
            int numFrames = fbank.GetLength(0);
            int numMelBins = fbank.GetLength(1);

            // 2. 运行 SV 模型
            var fbankTensor = new DenseTensor<float>(Flatten(fbank), new[] { 1, numFrames, numMelBins });
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("fbank_feat", fbankTensor)
            };

            using var results = _svSession.Run(inputs);
            var svEmb = results.First().AsTensor<float>().ToArray();

            DebugLog($"说话人嵌入提取完成: {svEmb.Length} 维");

            // 3. 处理维度 (确保 20480 维)
            const int expectedDim = 20480;
            if (svEmb.Length != expectedDim)
            {
                var padded = new float[expectedDim];
                Array.Copy(svEmb, padded, Math.Min(svEmb.Length, expectedDim));
                return padded;
            }

            return svEmb;
        }

        // ============================================================
        // Top-K 采样
        // ============================================================
        private long SampleTopK(float[] topkValues, long[] topkIndices, float temperature = 1.0f)
        {
            int k = topkValues.Length;

            // 应用温度
            if (Math.Abs(temperature - 1.0f) > 0.001f)
            {
                for (int i = 0; i < k; i++)
                {
                    topkValues[i] /= temperature;
                }
            }

            // Softmax
            float maxVal = topkValues.Max();
            float sum = 0;
            for (int i = 0; i < k; i++)
            {
                topkValues[i] = MathF.Exp(topkValues[i] - maxVal);
                sum += topkValues[i];
            }
            for (int i = 0; i < k; i++)
            {
                topkValues[i] /= sum;
            }

            // 采样
            float r = (float)_random.NextDouble();
            float cumulative = 0;
            for (int i = 0; i < k; i++)
            {
                cumulative += topkValues[i];
                if (r <= cumulative)
                {
                    return topkIndices[i];
                }
            }

            return topkIndices[k - 1];
        }

        // ============================================================
        // 流式推理 (生成器模式)
        // ============================================================
        /// <summary>
        /// 流式推理：生成音频块
        /// </summary>
        /// <param name="phonemeIds">音素 ID 序列</param>
        /// <param name="bertFeature">BERT 特征 [1024, T]</param>
        /// <param name="promptCodes">参考音频的 VQ codes</param>
        /// <param name="referSpec">参考音频的频谱</param>
        /// <param name="svEmb">说话人嵌入 (V2ProPlus 需要)</param>
        /// <param name="topK">Top-K 采样</param>
        /// <param name="temperature">采样温度</param>
        /// <param name="noiseScale">噪声系数</param>
        /// <param name="speed">语速 (0.5-2.0)</param>
        /// <param name="chunkSize">每多少 token 输出一次</param>
        /// <param name="onAudioChunk">音频块回调</param>
        public async IAsyncEnumerable<float[]> InferStream(
            long[] refPhonemeIds, float[,] refBertFeature,
            long[] phonemeIds, float[,] bertFeature,
            long[] promptCodes, float[,] referSpec, float[]? svEmb,
            PhoneLanguage[]? languageTags = null, TtsOptions? options = null,
            int topK = 15, float temperature = 1.0f, float noiseScale = 0.35f,
            float speed = 1.0f, int chunkSize = 24)
        {
            options = ApplyConfig(options);
            if (_gptEncoderSession == null || _gptStepSession == null || _sovitsSession == null)
                throw new InvalidOperationException("模型未加载");

            var sw = Stopwatch.StartNew();

            // 拼接参考和目标词 ID (用于 SoVITS)
            var generatedTokens = new List<long>();

            // ========== 1. GPT Encoder ==========
            DebugLog("运行 GPT Encoder...");

            // 拼接参考和目标音素 (Python: phones1 + phones2)
            var allPhonemeIds = refPhonemeIds.Concat(phonemeIds).ToArray();

            // 拼接参考和目标 BERT 特征 (Python: concatenate([bert1, bert2], axis=1))
            int bertDim = bertFeature.GetLength(0);  // 1024
            int refBertLen = refBertFeature.GetLength(1);
            int targetBertLen = bertFeature.GetLength(1);
            int totalBertLen = refBertLen + targetBertLen;

            var allBertFeature = new float[bertDim, totalBertLen];
            // 复制参考 BERT
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < refBertLen; t++)
                    allBertFeature[d, t] = refBertFeature[d, t];
            // 复制目标 BERT
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < targetBertLen; t++)
                    allBertFeature[d, refBertLen + t] = bertFeature[d, t];

            DebugLog($"音素拼接: ref={refPhonemeIds.Length} + target={phonemeIds.Length} = {allPhonemeIds.Length}");
            DebugLog($"BERT 拼接: ref={refBertLen} + target={targetBertLen} = {totalBertLen}");

            int textLen = allPhonemeIds.Length;
            int promptLen = promptCodes.Length;

            var encoderInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("phoneme_ids", new DenseTensor<long>(allPhonemeIds, new[] { 1, textLen })),
                NamedOnnxValue.CreateFromTensor("prompts", new DenseTensor<long>(promptCodes, new[] { 1, promptLen })),
                NamedOnnxValue.CreateFromTensor("bert_feature", new DenseTensor<float>(Flatten(allBertFeature), new[] { 1, bertDim, totalBertLen }))
            };

            float[] topkValues, kCache, vCache;
            long[] topkIndices, xLen, yLen;

            using (var encoderResults = _gptEncoderSession.Run(encoderInputs))
            {
                topkValues = encoderResults.First(r => r.Name == "topk_values").AsTensor<float>().ToArray();
                topkIndices = encoderResults.First(r => r.Name == "topk_indices").AsTensor<long>().ToArray();
                kCache = encoderResults.First(r => r.Name == "k_cache").AsTensor<float>().ToArray();
                vCache = encoderResults.First(r => r.Name == "v_cache").AsTensor<float>().ToArray();
                xLen = encoderResults.First(r => r.Name == "x_len").AsTensor<long>().ToArray();
                yLen = encoderResults.First(r => r.Name == "y_len").AsTensor<long>().ToArray();
            }

            DebugLog($"GPT Encoder 完成，耗时: {sw.ElapsedMilliseconds}ms");

            // ========== 2. GPT Step Loop with Retry ==========
            int minExpectedTokens = CalculateMinExpectedTokens(phonemeIds, languageTags, options);
            int maxRetries = options.MaxRetries!.Value;
            int retryCount = 0;
            bool success = false;

            while (retryCount < maxRetries)
            {
                retryCount++;
                generatedTokens.Clear();
                GPT_KV_Cache? gptKvCache = null;
                try
                {
                    if (DebugMode) DebugLog($"[V2 Stream] Retry {retryCount}/{maxRetries}, clearing previous audio...");

                    long currentToken = SampleTopK(topkValues, topkIndices, temperature);
                    generatedTokens.Add(currentToken);

                    int lastEmitPosition = 0;
                    int lastAudioLength = 0;
                    const int maxSteps = 1500;
                    const long EOS_TOKEN = 1024;

                    gptKvCache = new GPT_KV_Cache(kCache, vCache, GetKvCacheShape());

                    for (int step = 0; step < maxSteps; step++)
                    {
                        var stepInputs = new List<NamedOnnxValue>
                        {
                            NamedOnnxValue.CreateFromTensor("samples", new DenseTensor<long>(new[] { currentToken }, new[] { 1, 1 })),
                            NamedOnnxValue.CreateFromTensor("k_cache", gptKvCache.KCacheTensor),
                            NamedOnnxValue.CreateFromTensor("v_cache", gptKvCache.VCacheTensor),
                            NamedOnnxValue.CreateFromTensor("x_len", new DenseTensor<long>(xLen, new[] { 1 })),
                            NamedOnnxValue.CreateFromTensor("y_len", new DenseTensor<long>(yLen, new[] { 1 })),
                            NamedOnnxValue.CreateFromTensor("idx", new DenseTensor<long>(new[] { (long)step }, new[] { 1 }))
                        };

                        using var stepResults = _gptStepSession.Run(stepInputs);

                        var topkValuesNext = stepResults.First(r => r.Name == "topk_values").AsTensor<float>().ToArray();
                        var topkIndicesNext = stepResults.First(r => r.Name == "topk_indices").AsTensor<long>().ToArray();

                        var newKCache = stepResults.First(r => r.Name == "k_cache_new").AsTensor<float>();
                        var newVCache = stepResults.First(r => r.Name == "v_cache_new").AsTensor<float>();
                        gptKvCache.Update(newKCache, newVCache);

                        currentToken = SampleTopK(topkValuesNext, topkIndicesNext, temperature);
                        generatedTokens.Add(currentToken);

                        // 检查是否应该输出音频块
                        bool isEOS = currentToken >= EOS_TOKEN;
                        bool shouldEmit = (generatedTokens.Count - lastEmitPosition) >= chunkSize;

                        if ((shouldEmit || isEOS))
                        {
                            var tokensForVocoder = generatedTokens.Where(t => t < EOS_TOKEN).ToArray();
                            if (tokensForVocoder.Length > 0)
                            {
                                var fullAudio = RunSoVITS(tokensForVocoder, phonemeIds, referSpec, svEmb, noiseScale, speed, options?.SampleSteps, options?.CfgRate);
                                int newSamplesCount = fullAudio.Length - lastAudioLength;
                                if (newSamplesCount > 0)
                                {
                                    float[] chunk = new float[newSamplesCount];
                                    Array.Copy(fullAudio, lastAudioLength, chunk, 0, newSamplesCount);
                                    await foreach (var item in AsyncEnumerable.Repeat(chunk, 1))
                                    {
                                        yield return item;
                                    }
                                    lastAudioLength = fullAudio.Length;
                                }
                                else if (isEOS && (generatedTokens.Count >= minExpectedTokens))
                                {
                                    await foreach (var item in AsyncEnumerable.Repeat(Array.Empty<float>(), 1))
                                    {
                                        yield return item;
                                    }
                                }

                                lastEmitPosition = generatedTokens.Count;
                            }
                        }

                        if (isEOS) break;
                    }

                    if (generatedTokens.Count >= minExpectedTokens)
                    {
                        success = true;
                        break;
                    }
                    if (DebugMode) DebugLog($"[InferStream] Insufficient tokens ({generatedTokens.Count} < {minExpectedTokens}), retrying {retryCount}/{maxRetries}...");
                }
                finally
                {
                    gptKvCache?.Dispose();
                }
            }

            if (!success)
            {
                throw new Exception($"流式推理失败：在 {options.MaxRetries} 次重试后仍未能生成有效的语义序列。");
            }

            sw.Stop();
            DebugLog($"推理完成，总耗时: {sw.ElapsedMilliseconds}ms，生成 {generatedTokens.Count} tokens");
        }

        /// <summary>
        /// 非流式推理：一次性返回所有 semantic tokens
        /// </summary>
        /// <param name="refPhonemeIds">参考文本音素 ID</param>
        /// <param name="refBertFeature">参考文本 BERT 特征 [1024, T_ref]</param>
        /// <param name="phonemeIds">目标文本音素 ID</param>
        /// <param name="bertFeature">目标文本 BERT 特征 [1024, T_target]</param>
        /// <param name="promptCodes">参考音频的 VQ codes</param>
        /// <param name="topK">Top-K 采样</param>
        /// <param name="temperature">采样温度</param>
        public long[] InferTokens(
            long[] refPhonemeIds, float[,] refBertFeature,
            long[] phonemeIds, float[,] bertFeature,
            long[] promptCodes,
            PhoneLanguage[]? languageTags = null, TtsOptions? options = null,
            int topK = 15, float temperature = 1.0f)
        {
            options = ApplyConfig(options);
            if (_gptEncoderSession == null || _gptStepSession == null)
                throw new InvalidOperationException("模型未加载");

            // 拼接参考和目标音素
            var allPhonemeIds = refPhonemeIds.Concat(phonemeIds).ToArray();

            // 拼接参考和目标 BERT 特征
            int bertDim = bertFeature.GetLength(0);  // 1024
            int refBertLen = refBertFeature.GetLength(1);
            int targetBertLen = bertFeature.GetLength(1);
            int totalBertLen = refBertLen + targetBertLen;

            var allBertFeature = new float[bertDim, totalBertLen];
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < refBertLen; t++)
                    allBertFeature[d, t] = refBertFeature[d, t];
            for (int d = 0; d < bertDim; d++)
                for (int t = 0; t < targetBertLen; t++)
                    allBertFeature[d, refBertLen + t] = bertFeature[d, t];

            int textLen = allPhonemeIds.Length;
            int promptLen = promptCodes.Length;

            var encoderInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("phoneme_ids", new DenseTensor<long>(allPhonemeIds, new[] { 1, textLen })),
                NamedOnnxValue.CreateFromTensor("prompts", new DenseTensor<long>(promptCodes, new[] { 1, promptLen })),
                NamedOnnxValue.CreateFromTensor("bert_feature", new DenseTensor<float>(Flatten(allBertFeature), new[] { 1, bertDim, totalBertLen }))
            };

            float[] topkValues, kCache, vCache;
            long[] topkIndices, xLen, yLen;

            using (var encoderResults = _gptEncoderSession.Run(encoderInputs))
            {
                topkValues = encoderResults.First(r => r.Name == "topk_values").AsTensor<float>().ToArray();
                topkIndices = encoderResults.First(r => r.Name == "topk_indices").AsTensor<long>().ToArray();
                kCache = encoderResults.First(r => r.Name == "k_cache").AsTensor<float>().ToArray();
                vCache = encoderResults.First(r => r.Name == "v_cache").AsTensor<float>().ToArray();
                xLen = encoderResults.First(r => r.Name == "x_len").AsTensor<long>().ToArray();
                yLen = encoderResults.First(r => r.Name == "y_len").AsTensor<long>().ToArray();
            }

            int minExpectedTokens = CalculateMinExpectedTokens(phonemeIds, languageTags, options);
            int maxRetries = options.MaxRetries!.Value;
            int retryCount = 0;
            bool success = false;
            long[]? finalResult = null;

            while (retryCount < maxRetries)
            {
                retryCount++;
                var generatedTokens = new List<long>();
                long currentToken = SampleTopK(topkValues.ToArray(), topkIndices.ToArray(), temperature);
                generatedTokens.Add(currentToken);

                using var gptKvCache = new GPT_KV_Cache(kCache, vCache, GetKvCacheShape());

                const int maxSteps = 1500;
                const long EOS_TOKEN = 1024;

                for (int step = 0; step < maxSteps; step++)
                {
                    var stepInputs = new List<NamedOnnxValue>
                    {
                        NamedOnnxValue.CreateFromTensor("samples", new DenseTensor<long>(new[] { currentToken }, new[] { 1, 1 })),
                        NamedOnnxValue.CreateFromTensor("k_cache", gptKvCache.KCacheTensor),
                        NamedOnnxValue.CreateFromTensor("v_cache", gptKvCache.VCacheTensor),
                        NamedOnnxValue.CreateFromTensor("x_len", new DenseTensor<long>(xLen, new[] { 1 })),
                        NamedOnnxValue.CreateFromTensor("y_len", new DenseTensor<long>(yLen, new[] { 1 })),
                        NamedOnnxValue.CreateFromTensor("idx", new DenseTensor<long>(new[] { (long)step }, new[] { 1 }))
                    };

                    using var stepResults = _gptStepSession.Run(stepInputs);

                    var topkValuesNext = stepResults.First(r => r.Name == "topk_values").AsTensor<float>().ToArray();
                    var topkIndicesNext = stepResults.First(r => r.Name == "topk_indices").AsTensor<long>().ToArray();

                    var newKCache = stepResults.First(r => r.Name == "k_cache_new").AsTensor<float>();
                    var newVCache = stepResults.First(r => r.Name == "v_cache_new").AsTensor<float>();
                    gptKvCache.Update(newKCache, newVCache);

                    currentToken = SampleTopK(topkValuesNext, topkIndicesNext, temperature);
                    if (currentToken >= EOS_TOKEN) break;
                    generatedTokens.Add(currentToken);
                }

                if (generatedTokens.Count >= minExpectedTokens)
                {
                    success = true;
                    finalResult = generatedTokens.ToArray();
                    break;
                }
                if (DebugMode) DebugLog($"[InferTokens] Insufficient tokens ({generatedTokens.Count} < {minExpectedTokens}), retrying {retryCount}/{maxRetries}...");
            }

            if (!success || finalResult == null)
            {
                throw new Exception($"推理失败：在 {options.MaxRetries} 次重试后仍未能生成有效的语义序列。");
            }

            // 设置最后一个 token 为 0
            if (finalResult.Length > 0) finalResult[finalResult.Length - 1] = 0;
            return finalResult;
        }

        // ============================================================
        // SoVITS 音频合成
        // ============================================================
        public float[] RunSoVITS(long[] predSemantic, long[] textSeq, float[,] referSpec, float[]? svEmb, float noiseScale = 0.35f, float speed = 1.0f, int? sampleSteps = null, float? cfgRate = null)
        {
            if (Math.Abs(speed - 1.0f) > 0.01f)
            {
                DebugLog($"执行语义 Token 插值变速: {speed}x");
                predSemantic = StretchSemanticTokens(predSemantic, speed);
            }

            // 若存在解耦的 V5 CFM 步进与声码器，优先执行 ODE 积分流程
            if (_isV5 && _cfmStepSession != null && _vocoderSession != null)
            {
                return RunCfmOde(predSemantic, textSeq, referSpec, svEmb, sampleSteps, cfgRate);
            }

            if (_sovitsSession == null) throw new InvalidOperationException("SoVITS 模型未加载 (或 V5 CFM/Vocoder 缺失)");

            int specDim = referSpec.GetLength(0);
            int specLen = referSpec.GetLength(1);

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("pred_semantic", new DenseTensor<long>(predSemantic, new[] { 1, 1, predSemantic.Length })),
                NamedOnnxValue.CreateFromTensor("text_seq", new DenseTensor<long>(textSeq, new[] { 1, textSeq.Length })),
                NamedOnnxValue.CreateFromTensor("refer_spec", new DenseTensor<float>(Flatten(referSpec), new[] { 1, specDim, specLen })),
                NamedOnnxValue.CreateFromTensor("noise_scale", new DenseTensor<float>(new[] { noiseScale }, new[] { 1 }))
            };

            if (_sovitsSession.InputMetadata.ContainsKey("speed"))
            {
                inputs.Add(NamedOnnxValue.CreateFromTensor("speed", new DenseTensor<float>(new[] { 1.0f }, new[] { 1 })));
            }

            if (_sovitsSession.InputMetadata.ContainsKey("sample_steps"))
            {
                int steps = sampleSteps ?? _modelConfig?.ExportOptions?.SampleSteps ?? _config?.Inference?.SampleSteps ?? 4;
                inputs.Add(NamedOnnxValue.CreateFromTensor("sample_steps", new DenseTensor<int>(new[] { steps }, new[] { 1 })));
            }

            if (_sovitsSession.InputMetadata.ContainsKey("cfg_rate"))
            {
                float cfg = cfgRate ?? _modelConfig?.ExportOptions?.CfgRate ?? _config?.Inference?.CfgRate ?? 0.0f;
                inputs.Add(NamedOnnxValue.CreateFromTensor("cfg_rate", new DenseTensor<float>(new[] { cfg }, new[] { 1 })));
            }

            if (_sovitsSession.InputMetadata.ContainsKey("sv_emb"))
            {
                var inputMeta = _sovitsSession.InputMetadata["sv_emb"];
                int svEmbDim = (inputMeta.Dimensions.Length >= 2 && inputMeta.Dimensions[1] > 0) ? inputMeta.Dimensions[1] : 20480;
                var emb = (svEmb != null && svEmb.Length == svEmbDim) ? svEmb : new float[svEmbDim];
                inputs.Add(NamedOnnxValue.CreateFromTensor("sv_emb", new DenseTensor<float>(emb, new[] { 1, svEmbDim })));
            }

            using var results = _sovitsSession.Run(inputs);
            return results.First().AsTensor<float>().ToArray();
        }

        /// <summary>
        /// 执行 V5 条件流匹配 (CFM) 的 Euler ODE 数值积分并由 48kHz 声码器还原为波形
        /// </summary>
        public float[] RunCfmOde(long[] predSemantic, long[] textSeq, float[,] referSpec, float[]? svEmb, int? sampleSteps = null, float? cfgRate = null)
        {
            if (_cfmStepSession == null || _vocoderSession == null)
                throw new InvalidOperationException("CFM step 或 48kHz 声码器模型未加载");

            int steps = sampleSteps ?? _modelConfig?.ExportOptions?.SampleSteps ?? _config?.Inference?.SampleSteps ?? 4;
            float cfg = cfgRate ?? _modelConfig?.ExportOptions?.CfgRate ?? _config?.Inference?.CfgRate ?? 0.0f;

            int nMels = _modelConfig?.Data?.NMelChannels ?? 100;
            // 25Hz semantic -> 48kHz / hop(512) ~= 93.75Hz (~3.75 frames per semantic token)
            int melLen = (int)Math.Max(16, Math.Round(predSemantic.Length * 3.75f));

            DebugLog($"[V5] 运行 CFM ODE 积分: steps={steps}, cfg={cfg}, melLen={melLen}, nMels={nMels}");

            // 1. 初始化标准正态高斯噪声 x_0 ~ N(0, I)
            float[] currentMel = GenerateGaussianNoise(1 * nMels * melLen);
            float dt = 1.0f / steps;

            int promptLen = referSpec.GetLength(1);
            int specDim = referSpec.GetLength(0);

            // 获取 spk_emb 维度
            int spkEmbDim = 512;
            if (_cfmStepSession.InputMetadata.ContainsKey("spk_emb"))
            {
                var dims = _cfmStepSession.InputMetadata["spk_emb"].Dimensions;
                if (dims.Length >= 2 && dims[1] > 0) spkEmbDim = dims[1];
            }
            float[] spk = (svEmb != null && svEmb.Length >= spkEmbDim) ? svEmb[..spkEmbDim] : new float[spkEmbDim];

            // 2. Euler 积分步进循环
            for (int step = 0; step < steps; step++)
            {
                float t = step * dt;
                var stepInputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("x", new DenseTensor<float>(currentMel, new[] { 1, nMels, melLen })),
                    NamedOnnxValue.CreateFromTensor("t", new DenseTensor<float>(new[] { t }, new[] { 1 })),
                };

                if (_cfmStepSession.InputMetadata.ContainsKey("semantic"))
                {
                    var semDims = _cfmStepSession.InputMetadata["semantic"].Dimensions;
                    if (semDims.Length == 3)
                        stepInputs.Add(NamedOnnxValue.CreateFromTensor("semantic", new DenseTensor<long>(predSemantic, new[] { 1, 1, predSemantic.Length })));
                    else
                        stepInputs.Add(NamedOnnxValue.CreateFromTensor("semantic", new DenseTensor<long>(predSemantic, new[] { 1, predSemantic.Length })));
                }

                if (_cfmStepSession.InputMetadata.ContainsKey("prompt_mel"))
                {
                    // 裁剪或适配 prompt mel 通道
                    int promptChannels = Math.Min(specDim, nMels);
                    float[] promptData = new float[1 * nMels * promptLen];
                    for (int c = 0; c < promptChannels; c++)
                    {
                        for (int p = 0; p < promptLen; p++)
                        {
                            promptData[c * promptLen + p] = referSpec[c, p];
                        }
                    }
                    stepInputs.Add(NamedOnnxValue.CreateFromTensor("prompt_mel", new DenseTensor<float>(promptData, new[] { 1, nMels, promptLen })));
                }

                if (_cfmStepSession.InputMetadata.ContainsKey("spk_emb"))
                {
                    stepInputs.Add(NamedOnnxValue.CreateFromTensor("spk_emb", new DenseTensor<float>(spk, new[] { 1, spkEmbDim })));
                }

                using var stepResults = _cfmStepSession.Run(stepInputs);
                var vTensor = stepResults.First().AsTensor<float>();
                float[] velocity = vTensor.ToArray();

                // 欧拉步进: x_{t+dt} = x_t + dt * v_t
                int updateLen = Math.Min(currentMel.Length, velocity.Length);
                for (int i = 0; i < updateLen; i++)
                {
                    currentMel[i] += dt * velocity[i];
                }
            }

            // 3. 神经声码器解码目标梅尔谱生成 48kHz 音频波形
            DebugLog("[V5] 声码器解码生成 48kHz 波形...");
            var vocoderInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("mel", new DenseTensor<float>(currentMel, new[] { 1, nMels, melLen }))
            };

            using var vocoderResults = _vocoderSession.Run(vocoderInputs);
            return vocoderResults.First().AsTensor<float>().ToArray();
        }

        private float[] GenerateGaussianNoise(int length)
        {
            var noise = new float[length];
            for (int i = 0; i < length; i += 2)
            {
                double u1 = 1.0 - _random.NextDouble();
                double u2 = 1.0 - _random.NextDouble();
                double randStdNormal = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
                noise[i] = (float)randStdNormal;
                if (i + 1 < length)
                {
                    double randStdNormal2 = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                    noise[i + 1] = (float)randStdNormal2;
                }
            }
            return noise;
        }

        // ============================================================
        // 辅助方法与类
        // ============================================================
        private int[] GetKvCacheShape() => _kvCacheShape;

        private static float[] Flatten(float[,] array)
        {
            int rows = array.GetLength(0), cols = array.GetLength(1);
            float[] flat = new float[rows * cols];
            Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
            return flat;
        }

        private long[] StretchSemanticTokens(long[] tokens, float speed)
        {
            if (tokens == null || tokens.Length == 0) return tokens!;
            int newLen = Math.Max(1, (int)Math.Round(tokens.Length / speed));
            long[] result = new long[newLen];
            for (int i = 0; i < newLen; i++)
            {
                int oldIdx = (int)Math.Floor(i * speed);
                result[i] = tokens[Math.Min(oldIdx, tokens.Length - 1)];
            }
            return result;
        }

        /// <summary>
        /// 根据音素的语种属性动态计算最小预期 Token 数量。
        /// </summary>
        private int CalculateMinExpectedTokens(long[] phonemeIds, PhoneLanguage[]? languageTags, TtsOptions options)
        {
            if (languageTags == null || languageTags.Length == 0)
                return Math.Max(8, (int)(phonemeIds.Length * (double)options.MinTokenMultiplierChinese!.Value));

            double expected = 0;
            for (int i = 0; i < phonemeIds.Length; i++)
            {
                var lang = i < languageTags.Length ? languageTags[i] : PhoneLanguage.Chinese;
                expected += lang switch
                {
                    PhoneLanguage.Chinese => (double)options.MinTokenMultiplierChinese!.Value,
                    PhoneLanguage.Japanese => (double)options.MinTokenMultiplierJapanese!.Value,
                    PhoneLanguage.English => (double)options.MinTokenMultiplierEnglish!.Value,
                    _ => (double)options.MinTokenMultiplierOther!.Value
                };
            }
            return Math.Max(8, (int)expected);
        }

        private TtsOptions ApplyConfig(TtsOptions? options)
        {
            options ??= TtsOptions.Default;
            if (_config == null) return options;

            options.DebugMode ??= _config.DebugMode;
            options.MaxRetries ??= _config.Inference.MaxRetries;
            options.MinTokenMultiplierChinese ??= _config.Inference.MinTokenMultiplierChinese;
            options.MinTokenMultiplierJapanese ??= _config.Inference.MinTokenMultiplierJapanese;
            options.MinTokenMultiplierEnglish ??= _config.Inference.MinTokenMultiplierEnglish;
            options.MinTokenMultiplierOther ??= _config.Inference.MinTokenMultiplierOther;

            // 同步 DebugMode 实例状态，以便 DebugLog 工作
            this.DebugMode = options.DebugMode.Value;

            return options;
        }

        private class GPT_KV_Cache : IDisposable
        {
            public DenseTensor<float> KCacheTensor { get; private set; }
            public DenseTensor<float> VCacheTensor { get; private set; }

            public GPT_KV_Cache(float[] kData, float[] vData, int[] shape)
            {
                KCacheTensor = new DenseTensor<float>(kData.ToArray(), shape);
                VCacheTensor = new DenseTensor<float>(vData.ToArray(), shape);
            }

            public void Update(Tensor<float> newK, Tensor<float> newV)
            {
                KCacheTensor = newK.Clone() as DenseTensor<float> ?? throw new Exception("KV Cache clone failed");
                VCacheTensor = newV.Clone() as DenseTensor<float> ?? throw new Exception("KV Cache clone failed");
            }

            public void Dispose() { }
        }

        public void Dispose()
        {
            if (IsShared) return;

            _sslSession?.Dispose();
            _bertSession?.Dispose();
            _vqEncoderSession?.Dispose();
            _gptEncoderSession?.Dispose();
            _gptStepSession?.Dispose();
            _sovitsSession?.Dispose();
            _svSession?.Dispose();
            _cfmStepSession?.Dispose();
            _vocoderSession?.Dispose();
        }
    }
}

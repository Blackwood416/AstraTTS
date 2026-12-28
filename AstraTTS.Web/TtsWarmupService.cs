using AstraTTS.Core.Core;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace AstraTTS.Web
{
    public class TtsWarmupService : BackgroundService
    {
        private readonly AstraTtsSdk _sdk;
        private readonly ILogger<TtsWarmupService> _logger;
        private readonly TaskCompletionSource _warmupStarted = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private string? _startupError;

        public TtsWarmupService(AstraTtsSdk sdk, ILogger<TtsWarmupService> logger)
        {
            _sdk = sdk ?? throw new ArgumentNullException(nameof(sdk));
            _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        }

        /// <summary>
        /// 最近一次后台预热初始化失败的错误信息（无错误或已成功时为 null）。
        /// </summary>
        public string? StartupError => Volatile.Read(ref _startupError);

        /// <summary>
        /// 在后台预热任务完成初始让出并进入预热执行体时完成。
        /// </summary>
        internal Task WarmupStarted => _warmupStarted.Task;

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            // 立即让出执行权，确保 StartAsync 快速返回，不阻塞 Kestrel 启动。
            await Task.Yield();

            try
            {
                _warmupStarted.TrySetResult();
                _logger.LogInformation("[AstraTTS] Starting SDK warmup initialization...");
                await _sdk.InitializeAsync(stoppingToken).ConfigureAwait(false);
                Volatile.Write(ref _startupError, null);
                _logger.LogInformation("[AstraTTS] SDK warmup initialized successfully.");
            }
            catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
            {
                _logger.LogInformation("[AstraTTS] SDK warmup initialization cancelled due to host shutdown.");
            }
            catch (Exception ex)
            {
                var errorMessage = string.IsNullOrWhiteSpace(ex.Message) ? ex.GetType().Name : ex.Message;
                Volatile.Write(ref _startupError, errorMessage);
                _logger.LogError(ex, "[AstraTTS] SDK warmup initialization failed; host will stay alive for diagnostics or config reload.");
            }
        }
    }
}

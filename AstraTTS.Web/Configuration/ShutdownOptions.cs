namespace AstraTTS.Web.Configuration
{
    public sealed class ShutdownOptions
    {
        public const string SectionName = "Shutdown";
        public const double DefaultDrainGracePeriodSeconds = 20;
        public const double DefaultHostShutdownTimeoutSeconds = 30;

        /// <summary>
        /// 收到停机信号（ApplicationStopping）后，/readyz 立即返回 503 并拒绝新流会话，
        /// 同时保留在途音频流与合成请求继续完成的宽限期（秒）。
        /// 必须严格小于 <see cref="HostShutdownTimeoutSeconds"/>。
        /// </summary>
        public double DrainGracePeriodSeconds { get; set; } = DefaultDrainGracePeriodSeconds;

        /// <summary>
        /// 绑定到 <see cref="Microsoft.Extensions.Hosting.HostOptions.ShutdownTimeout"/> 的宿主停机超时（秒）。
        /// </summary>
        public double HostShutdownTimeoutSeconds { get; set; } = DefaultHostShutdownTimeoutSeconds;

        public TimeSpan DrainGracePeriod => TimeSpan.FromSeconds(DrainGracePeriodSeconds);

        public TimeSpan HostShutdownTimeout => TimeSpan.FromSeconds(HostShutdownTimeoutSeconds);

        /// <summary>
        /// 规范化配置，确保 HostShutdownTimeoutSeconds &gt; 0 且 0 &lt;= DrainGracePeriodSeconds &lt; HostShutdownTimeoutSeconds。
        /// </summary>
        public ShutdownOptions Normalize()
        {
            double hostTimeout = double.IsFinite(HostShutdownTimeoutSeconds) && HostShutdownTimeoutSeconds > 0
                ? HostShutdownTimeoutSeconds
                : DefaultHostShutdownTimeoutSeconds;

            double drainGrace = double.IsFinite(DrainGracePeriodSeconds)
                ? Math.Max(0, DrainGracePeriodSeconds)
                : DefaultDrainGracePeriodSeconds;

            if (drainGrace >= hostTimeout)
            {
                double safetyBuffer = Math.Min(1.0, hostTimeout * 0.25);
                drainGrace = Math.Max(0, hostTimeout - safetyBuffer);
                if (drainGrace >= hostTimeout)
                {
                    drainGrace = 0;
                }
            }

            return new ShutdownOptions
            {
                DrainGracePeriodSeconds = drainGrace,
                HostShutdownTimeoutSeconds = hostTimeout
            };
        }
    }
}

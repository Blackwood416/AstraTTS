using System.Net;
using AstraTTS.Core.Core;
using AstraTTS.Core.Config;
using AstraTTS.Web;
using AstraTTS.Web.Configuration;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.HttpOverrides;

var builder = WebApplication.CreateBuilder(args);

var fallbackUrl = ServerBindingResolver.ResolveFallbackUrl(args);
if (!string.IsNullOrEmpty(fallbackUrl))
{
    builder.WebHost.UseUrls(fallbackUrl);
}

// 限制请求体大小（默认 1 MiB，可通过 Kestrel:Limits:MaxRequestBodySize 覆盖）
builder.WebHost.ConfigureAstraKestrelLimits(builder.Configuration);

// Parse config path from args
string? configPath = null;
for (int i = 0; i < args.Length; i++)
{
    string arg = args[i];
    if (arg.StartsWith("-"))
    {
        string flag = arg;
        string? value = null;

        if (arg.Contains('='))
        {
            var parts = arg.Split('=', 2);
            flag = parts[0];
            value = parts[1];
        }

        switch (flag.ToLower())
        {
            case "-c":
            case "--config":
                if (value == null)
                {
                    if (i + 1 < args.Length && !args[i + 1].StartsWith("-")) value = args[++i];
                    else
                    {
                        Console.WriteLine("Error: Missing value for config flag.");
                        return;
                    }
                }
                configPath = value;
                break;
                // 其他未知参数忽略，因为可能是 ASP.NET Core 的参数 (如 --urls, --environment)
        }
    }
}

TTSConfig config;
try
{
    config = configPath != null ? TTSConfig.LoadOrCreate(configPath) : TTSConfig.Load();
}
catch (Exception ex)
{
    Console.Error.WriteLine($"[AstraTTS.Web] Failed to load config: {ex.Message}");
    Environment.ExitCode = 1;
    return;
}
Console.WriteLine($"[AstraTTS.Web] Loading config from: {TTSConfig.LoadedPath}");

// Add services to the container.
builder.Services.AddControllers()
    .AddJsonOptions(options =>
    {
        options.JsonSerializerOptions.PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.CamelCase;
        options.JsonSerializerOptions.WriteIndented = true;
    });

// Register ShutdownCoordinator and bind HostOptions.ShutdownTimeout
builder.Services.AddAstraGracefulShutdown(builder.Configuration);

// Register StreamSessionManager as Singleton
builder.Services.AddSingleton<StreamSessionManager>();

// 管理端点访问策略（EnableAdminEndpoints / AdminApiKey）
builder.Services.AddSingleton<AstraTTS.Web.Middleware.AdminEndpointGuard>();

// OpenAI 兼容端点访问策略（OpenAIApiKey）
builder.Services.AddSingleton<AstraTTS.Web.Middleware.OpenAIApiKeyGuard>();

// Register AstraTTS.Core SDK as Singleton
builder.Services.AddSingleton<AstraTtsSdk>(sp =>
{
    var sdk = new AstraTtsSdk(config);
    // 异步初始化 (在后台运行，或由应用启动逻辑等待)
    // 注意：在 ASP.NET Core 中通常推荐在 Startup Filter 或 HostedService 中执行重量级异步初始化
    // 这里简单起见，我们确保第一次请求前初始化完成
    return sdk;
});

// OpenAI Audio ffmpeg 并发限流器
builder.Services.AddSingleton<FfmpegProcessLimiter>();

// 使用 BackgroundService 进行后台预热初始化，并注册为单例供健康检查读取启动错误状态
builder.Services.AddSingleton<TtsWarmupService>();
builder.Services.AddHostedService(sp => sp.GetRequiredService<TtsWarmupService>());
builder.Services.AddHostedService<StreamBackgroundService>();

// 合成端点按客户端 IP 限流（/healthz 与 /readyz 豁免）
builder.Services.AddAstraRateLimiting(builder.Configuration);

// 反向代理后部署时可选启用 X-Forwarded-For 解析，避免所有客户端共用代理 IP 限流桶。
if (builder.Configuration.GetValue<bool>("RateLimiting:TrustForwardedHeaders"))
{
    builder.Services.Configure<ForwardedHeadersOptions>(options =>
    {
        options.ForwardedHeaders = ForwardedHeaders.XForwardedFor | ForwardedHeaders.XForwardedProto;
        var knownProxies = builder.Configuration.GetSection("RateLimiting:KnownProxies").Get<string[]>() ?? Array.Empty<string>();
        if (knownProxies.Length > 0)
        {
            options.KnownProxies.Clear();
            options.KnownIPNetworks.Clear();
            foreach (var proxy in knownProxies)
            {
                if (IPAddress.TryParse(proxy, out var address)) options.KnownProxies.Add(address);
            }
        }
        else
        {
            // Explicit opt-in with no proxy list: trust all forwarding peers. Only use when the
            // service is not directly reachable from untrusted networks.
            options.KnownProxies.Clear();
            options.KnownIPNetworks.Clear();
        }
    });
}

// Learn more about configuring OpenAPI at https://aka.ms/aspnet/openapi
builder.Services.AddAstraApiDocs(builder.Environment, builder.Configuration);

var app = builder.Build();

// Configure the HTTP request pipeline.
app.UseMiddleware<AstraTTS.Web.Middleware.TtsExceptionMiddleware>();
app.UseMiddleware<AstraTTS.Web.Middleware.WebUiCspMiddleware>();
app.UseDefaultFiles();
app.UseStaticFiles();
if (builder.Configuration.GetValue<bool>("RateLimiting:TrustForwardedHeaders"))
{
    app.UseForwardedHeaders();
}
app.UseRateLimiter();

app.MapAstraApiDocs();
app.MapControllers();

app.Run();

public partial class Program { }

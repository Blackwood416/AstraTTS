using System.Globalization;
using System.Threading.RateLimiting;
using Microsoft.AspNetCore.RateLimiting;
using Scalar.AspNetCore;

namespace AstraTTS.Web.Configuration
{
    public static class HttpHardeningExtensions
    {
        public static bool IsApiDocsEnabled(IHostEnvironment environment, IConfiguration configuration)
        {
            return environment.IsDevelopment()
                || configuration.GetValue<bool>($"{SecurityOptions.SectionName}:{nameof(SecurityOptions.EnableApiDocs)}");
        }

        public static long ResolveMaxRequestBodySize(IConfiguration configuration)
        {
            var configured = configuration.GetValue<long?>("Kestrel:Limits:MaxRequestBodySize");
            return configured is > 0 ? configured.Value : HttpHardeningDefaults.MaxRequestBodySizeBytes;
        }

        public static void ConfigureAstraKestrelLimits(this IWebHostBuilder webHost, IConfiguration configuration)
        {
            var maxRequestBodySize = ResolveMaxRequestBodySize(configuration);
            webHost.ConfigureKestrel(options =>
            {
                options.Limits.MaxRequestBodySize = maxRequestBodySize;
            });
        }

        public static IServiceCollection AddAstraRateLimiting(this IServiceCollection services, IConfiguration configuration)
        {
            var rateLimitConfig = new RateLimitingOptions();
            configuration.GetSection(RateLimitingOptions.SectionName).Bind(rateLimitConfig);

            var permitLimit = Math.Max(1, rateLimitConfig.PermitLimit);
            var windowSeconds = Math.Max(1, rateLimitConfig.WindowSeconds);
            var queueLimit = Math.Max(0, rateLimitConfig.QueueLimit);

            services.AddRateLimiter(options =>
            {
                options.RejectionStatusCode = StatusCodes.Status429TooManyRequests;
                options.OnRejected = async (context, cancellationToken) =>
                {
                    context.HttpContext.Response.StatusCode = StatusCodes.Status429TooManyRequests;
                    context.HttpContext.Response.ContentType = "application/json";

                    if (context.Lease.TryGetMetadata(MetadataName.RetryAfter, out var retryAfter))
                    {
                        context.HttpContext.Response.Headers.RetryAfter =
                            Math.Ceiling(retryAfter.TotalSeconds).ToString(CultureInfo.InvariantCulture);
                    }

                    await context.HttpContext.Response.WriteAsJsonAsync(new
                    {
                        success = false,
                        message = "Too many requests. Please try again later.",
                        type = "RateLimitExceeded"
                    }, cancellationToken);
                };

                options.AddPolicy(RateLimitingPolicyNames.Synthesis, httpContext =>
                {
                    if (!rateLimitConfig.Enabled)
                    {
                        return RateLimitPartition.GetNoLimiter("disabled");
                    }

                    var clientIp = httpContext.Connection.RemoteIpAddress?.ToString() ?? "unknown";
                    return RateLimitPartition.GetFixedWindowLimiter(clientIp, _ => new FixedWindowRateLimiterOptions
                    {
                        PermitLimit = permitLimit,
                        Window = TimeSpan.FromSeconds(windowSeconds),
                        QueueProcessingOrder = QueueProcessingOrder.OldestFirst,
                        QueueLimit = queueLimit,
                        AutoReplenishment = true
                    });
                });
            });

            return services;
        }

        public static IServiceCollection AddAstraApiDocs(
            this IServiceCollection services,
            IHostEnvironment environment,
            IConfiguration configuration)
        {
            if (IsApiDocsEnabled(environment, configuration))
            {
                services.AddOpenApi();
            }

            return services;
        }

        public static void MapAstraApiDocs(this WebApplication app)
        {
            if (IsApiDocsEnabled(app.Environment, app.Configuration))
            {
                app.MapOpenApi();
                app.MapScalarApiReference();
            }
        }
    }
}

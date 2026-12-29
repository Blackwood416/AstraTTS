using System.Globalization;
using System.Net;
using System.Threading.RateLimiting;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.HttpOverrides;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Filters;
using Microsoft.AspNetCore.Mvc.Infrastructure;
using Microsoft.AspNetCore.RateLimiting;
using Scalar.AspNetCore;

namespace AstraTTS.Web.Configuration
{
    public static class HttpHardeningExtensions
    {
        public static IMvcBuilder ConfigureAstraOpenAIModelValidation(this IMvcBuilder mvcBuilder)
        {
            mvcBuilder.Services.PostConfigure<ApiBehaviorOptions>(options =>
            {
                var defaultFactory = options.InvalidModelStateResponseFactory;
                options.InvalidModelStateResponseFactory = context =>
                {
                    if (OpenAIErrorResponses.IsOpenAIRoute(context.HttpContext))
                    {
                        return OpenAIErrorResponses.CreateInvalidModelStateResult(context);
                    }

                    return defaultFactory != null
                        ? defaultFactory(context)
                        : new BadRequestObjectResult(new ValidationProblemDetails(context.ModelState));
                };
            });

            mvcBuilder.AddMvcOptions(options =>
            {
                options.Filters.Add(new OpenAIClientErrorResultFilter());
            });

            return mvcBuilder;
        }

        public static IApplicationBuilder UseAstraOpenAIStatusCodePages(this IApplicationBuilder app)
        {
            app.UseStatusCodePages(async statusCodeContext =>
            {
                var httpContext = statusCodeContext.HttpContext;
                if (!OpenAIErrorResponses.IsOpenAIRoute(httpContext))
                    return;

                if (httpContext.Response.HasStarted || httpContext.RequestAborted.IsCancellationRequested)
                    return;

                int statusCode = httpContext.Response.StatusCode;
                if (statusCode < 400 || statusCode >= 600 || statusCode == 499)
                    return;

                await OpenAIErrorResponses.WriteStatusCodeAsync(
                    httpContext,
                    statusCode,
                    httpContext.RequestAborted);
            });

            return app;
        }

        private sealed class OpenAIClientErrorResultFilter : IAlwaysRunResultFilter, IOrderedFilter
        {
            // Run before ASP.NET Core's ClientErrorResultFilter (Order = -2000) so /v1/* client
            // errors (such as 415 UnsupportedMediaTypeResult) emit OpenAI error JSON instead of ProblemDetails.
            public int Order => -3000;

            public void OnResultExecuting(ResultExecutingContext context)
            {
                if (!OpenAIErrorResponses.IsOpenAIRoute(context.HttpContext))
                    return;

                if (context.Result is IClientErrorActionResult clientError
                    && clientError.StatusCode is int statusCode and >= 400 and < 500)
                {
                    context.Result = OpenAIErrorResponses.CreateStatusCodeResult(
                        statusCode,
                        context.HttpContext.Request);
                }
            }

            public void OnResultExecuted(ResultExecutedContext context)
            {
            }
        }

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

                    const string message = "Too many requests. Please try again later.";
                    if (OpenAIErrorResponses.IsOpenAIRoute(context.HttpContext))
                    {
                        await OpenAIErrorResponses.WriteAsync(
                            context.HttpContext,
                            StatusCodes.Status429TooManyRequests,
                            message,
                            OpenAIErrorResponses.RateLimitError,
                            cancellationToken: cancellationToken);
                        return;
                    }

                    await context.HttpContext.Response.WriteAsJsonAsync(new
                    {
                        success = false,
                        message,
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

        public static IServiceCollection AddAstraForwardedHeaders(
            this IServiceCollection services,
            IConfiguration configuration)
        {
            if (!IsTrustForwardedHeadersEnabled(configuration))
            {
                return services;
            }

            services.Configure<ForwardedHeadersOptions>(options =>
            {
                options.ForwardedHeaders = ForwardedHeaders.XForwardedFor | ForwardedHeaders.XForwardedProto;
                var knownProxies = ParseKnownProxies(configuration);
                if (knownProxies.Count > 0)
                {
                    options.KnownProxies.Clear();
                    options.KnownIPNetworks.Clear();
                    foreach (var address in knownProxies)
                    {
                        options.KnownProxies.Add(address);
                    }
                }
            });

            return services;
        }

        public static WebApplication UseAstraForwardedHeaders(this WebApplication app)
        {
            if (!IsTrustForwardedHeadersEnabled(app.Configuration))
            {
                return app;
            }

            var knownProxies = ParseKnownProxies(app.Configuration);
            if (knownProxies.Count == 0)
            {
                var logger = app.Services.GetService<ILoggerFactory>()
                    ?.CreateLogger(typeof(HttpHardeningExtensions).FullName!);
                logger?.LogWarning(
                    "[AstraTTS.Web] RateLimiting:TrustForwardedHeaders is enabled but RateLimiting:KnownProxies is empty. " +
                    "Retaining ASP.NET Core default loopback proxy trust. Configure explicit proxy IPs in RateLimiting:KnownProxies " +
                    "if deploying behind a non-loopback reverse proxy.");
            }

            app.Use(async (context, next) =>
            {
                PreForwardingConnectionSnapshot.Capture(context);
                await next();
            });
            app.UseForwardedHeaders();

            return app;
        }

        private static bool IsTrustForwardedHeadersEnabled(IConfiguration configuration)
        {
            return configuration.GetValue<bool>(
                $"{RateLimitingOptions.SectionName}:{nameof(RateLimitingOptions.TrustForwardedHeaders)}");
        }

        private static List<IPAddress> ParseKnownProxies(IConfiguration configuration)
        {
            var rawProxies = configuration
                .GetSection($"{RateLimitingOptions.SectionName}:{nameof(RateLimitingOptions.KnownProxies)}")
                .Get<string[]>() ?? Array.Empty<string>();

            var parsed = new List<IPAddress>();
            foreach (var proxy in rawProxies)
            {
                if (!string.IsNullOrWhiteSpace(proxy) && IPAddress.TryParse(proxy.Trim(), out var address))
                {
                    parsed.Add(address);
                }
            }

            return parsed;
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

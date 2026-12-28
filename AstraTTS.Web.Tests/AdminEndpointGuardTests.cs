using System.Net;
using System.Reflection;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Abstractions;
using Microsoft.AspNetCore.Mvc.Filters;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class AdminEndpointGuardTests
    {
        private static (AdminEndpointGuard Guard, AstraTtsSdk Sdk) CreateGuard(bool enabled, string? key)
        {
            var config = new TTSConfig
            {
                EnableAdminEndpoints = enabled,
                AdminApiKey = key
            };
            var sdk = new AstraTtsSdk(config);
            var guard = new AdminEndpointGuard(sdk, NullLogger<AdminEndpointGuard>.Instance);
            return (guard, sdk);
        }

        private static DefaultHttpContext CreateContext(Action<HttpRequest>? configure = null, IPAddress? remoteIp = null)
        {
            var context = new DefaultHttpContext();
            context.Connection.RemoteIpAddress = remoteIp;
            configure?.Invoke(context.Request);
            return context;
        }

        private static AuthorizationFilterContext CreateFilterContext(AdminEndpointGuard guard, DefaultHttpContext httpContext)
        {
            httpContext.RequestServices = new ServiceCollection()
                .AddSingleton(guard)
                .BuildServiceProvider();

            var actionContext = new ActionContext(httpContext, new RouteData(), new ActionDescriptor());
            return new AuthorizationFilterContext(actionContext, new List<IFilterMetadata>());
        }

        [Fact]
        public void ListAvatarDirectories_RequiresAdminEndpoint()
        {
            var method = typeof(TtsController).GetMethod(nameof(TtsController.ListAvatarDirectories));
            Assert.NotNull(method);
            Assert.NotNull(method!.GetCustomAttribute<AdminEndpointAttribute>());
        }

        [Fact]
        public void Disabled_Returns403_EvenWhenKeyMatches()
        {
            var (guard, sdk) = CreateGuard(enabled: false, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Admin-Key"] = "secret");

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
            Assert.Contains("disabled", failure.Value.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void Disabled_Returns403_WhenNoKeyConfigured()
        {
            var (guard, sdk) = CreateGuard(enabled: false, key: null);
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext(remoteIp: IPAddress.Loopback));

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData(null, "127.0.0.1")]
        [InlineData("", "127.0.0.1")]
        [InlineData(null, "::1")]
        [InlineData("", "::1")]
        [InlineData(null, "::ffff:127.0.0.1")]
        public void EmptyKey_DirectLoopback_AllowsRequest(string? configuredKey, string ipText)
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: configuredKey);
            using var _ = sdk;
            var context = CreateContext(remoteIp: IPAddress.Parse(ipText));

            Assert.Null(guard.Authorize(context));
        }

        [Theory]
        [InlineData("192.168.1.10")]
        [InlineData("10.0.0.5")]
        [InlineData("203.0.113.10")]
        [InlineData("2001:db8::1")]
        [InlineData("::ffff:192.168.1.10")]
        public void EmptyKey_NonLoopbackIp_Returns403(string ipText)
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: null);
            using var _ = sdk;
            var context = CreateContext(remoteIp: IPAddress.Parse(ipText));

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Fact]
        public void EmptyKey_NullRemoteIp_Returns403()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: null);
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext(remoteIp: null));

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData("127.0.0.1", "X-Forwarded-For", "203.0.113.10")]
        [InlineData("127.0.0.1", "X-Forwarded-For", "127.0.0.1")]
        [InlineData("::1", "Forwarded", "for=203.0.113.10")]
        [InlineData("127.0.0.1", "X-Real-IP", "203.0.113.10")]
        [InlineData("127.0.0.1", "X-Original-For", "203.0.113.10:54321")]
        [InlineData("127.0.0.1", "X-Original-For", "127.0.0.1:54321")]
        [InlineData("::1", "X-Original-For", "[::1]:54321")]
        [InlineData("127.0.0.1", "X-Original-Proto", "https")]
        [InlineData("::ffff:127.0.0.1", "X-Original-Proto", "http")]
        public void EmptyKey_LoopbackWithProxyHeader_Returns403(string ipText, string headerName, string headerValue)
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: null);
            using var _ = sdk;
            var context = CreateContext(
                r => r.Headers[headerName] = headerValue,
                remoteIp: IPAddress.Parse(ipText));

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData("203.0.113.10", "127.0.0.1")]
        [InlineData("2001:db8::1", "::1")]
        [InlineData("::ffff:192.168.1.10", "::ffff:127.0.0.1")]
        public void EmptyKey_SnapshotNonLoopbackPeer_Returns403_EvenWhenConnectionIpRewrittenToLoopback(
            string rawPeerIp,
            string rewrittenIp)
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: null);
            using var _ = sdk;
            var context = CreateContext(remoteIp: IPAddress.Parse(rewrittenIp));
            PreForwardingConnectionSnapshot.Set(
                context,
                new PreForwardingConnectionSnapshot(IPAddress.Parse(rawPeerIp), HasProxyForwardedHeaders: false));

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Fact]
        public void EmptyKey_SnapshotNullPeer_Returns403_EvenWhenConnectionIpIsLoopback()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: null);
            using var _ = sdk;
            var context = CreateContext(remoteIp: IPAddress.Loopback);
            PreForwardingConnectionSnapshot.Set(
                context,
                new PreForwardingConnectionSnapshot(RemoteIpAddress: null, HasProxyForwardedHeaders: false));

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData("127.0.0.1")]
        [InlineData("::1")]
        [InlineData("::ffff:127.0.0.1")]
        public void EmptyKey_SnapshotWithProxyHeaders_Returns403_EvenWhenHeadersStripped(string ipText)
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: null);
            using var _ = sdk;
            var ip = IPAddress.Parse(ipText);
            var context = CreateContext(remoteIp: ip);
            PreForwardingConnectionSnapshot.Set(
                context,
                new PreForwardingConnectionSnapshot(ip, HasProxyForwardedHeaders: true));

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Theory]
        [InlineData("127.0.0.1")]
        [InlineData("::1")]
        [InlineData("::ffff:127.0.0.1")]
        public void EmptyKey_SnapshotDirectLoopbackWithoutProxyHeaders_AllowsRequest(string ipText)
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: null);
            using var _ = sdk;
            var ip = IPAddress.Parse(ipText);
            var context = CreateContext(remoteIp: ip);
            PreForwardingConnectionSnapshot.Set(
                context,
                new PreForwardingConnectionSnapshot(ip, HasProxyForwardedHeaders: false));

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void ValidKey_AllowsNonLoopbackAndProxyHeaders()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(
                r =>
                {
                    r.Headers["X-Admin-Key"] = "secret";
                    r.Headers["X-Forwarded-For"] = "203.0.113.10";
                },
                remoteIp: IPAddress.Parse("192.168.1.50"));

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void ValidXAdminKey_Allows()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Admin-Key"] = "secret");

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void ValidXAdminKey_IsTrimmed()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Admin-Key"] = "  secret  ");

            Assert.Null(guard.Authorize(context));
        }

        [Theory]
        [InlineData("Bearer secret")]
        [InlineData("bearer secret")]
        [InlineData("BEARER   secret  ")]
        public void ValidBearer_Allows(string authorization)
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers.Authorization = authorization);

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void MissingKey_Returns401()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;

            var failure = guard.Authorize(CreateContext());

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status401Unauthorized, failure!.Value.StatusCode);
            Assert.Contains("required", failure.Value.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void NonBearerAuthorization_IsTreatedAsMissingKey()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers.Authorization = "Basic secret");

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status401Unauthorized, failure!.Value.StatusCode);
        }

        [Fact]
        public void WrongXAdminKey_Returns403()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers["X-Admin-Key"] = "wrong");

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
            Assert.Contains("Invalid admin API key", failure.Value.Message, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public void WrongBearer_Returns403()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r => r.Headers.Authorization = "Bearer wrong");

            var failure = guard.Authorize(context);

            Assert.NotNull(failure);
            Assert.Equal(StatusCodes.Status403Forbidden, failure!.Value.StatusCode);
        }

        [Fact]
        public void AnyValidProvidedKey_Allows()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var context = CreateContext(r =>
            {
                r.Headers["X-Admin-Key"] = "wrong";
                r.Headers.Authorization = "Bearer secret";
            });

            Assert.Null(guard.Authorize(context));
        }

        [Fact]
        public void Filter_Writes401WithWWWAuthenticate()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var httpContext = CreateContext();
            var filterContext = CreateFilterContext(guard, httpContext);

            new AdminEndpointAttribute().OnAuthorization(filterContext);

            var result = Assert.IsType<ObjectResult>(filterContext.Result);
            Assert.Equal(StatusCodes.Status401Unauthorized, result.StatusCode);
            Assert.Equal("Bearer", httpContext.Response.Headers.WWWAuthenticate.ToString());
        }

        [Fact]
        public void Filter_Disabled_Returns403WithoutWWWAuthenticate()
        {
            var (guard, sdk) = CreateGuard(enabled: false, key: null);
            using var _ = sdk;
            var httpContext = CreateContext();
            var filterContext = CreateFilterContext(guard, httpContext);

            new AdminEndpointAttribute().OnAuthorization(filterContext);

            var result = Assert.IsType<ObjectResult>(filterContext.Result);
            Assert.Equal(StatusCodes.Status403Forbidden, result.StatusCode);
            Assert.True(string.IsNullOrEmpty(httpContext.Response.Headers.WWWAuthenticate.ToString()));
        }

        [Fact]
        public void Filter_ValidKey_Allows()
        {
            var (guard, sdk) = CreateGuard(enabled: true, key: "secret");
            using var _ = sdk;
            var httpContext = CreateContext(r => r.Headers["X-Admin-Key"] = "secret");
            var filterContext = CreateFilterContext(guard, httpContext);

            new AdminEndpointAttribute().OnAuthorization(filterContext);

            Assert.Null(filterContext.Result);
        }
    }
}

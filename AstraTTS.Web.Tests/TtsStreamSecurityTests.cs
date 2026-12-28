using System.Reflection;
using System.Text.Json;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Web.Controllers;
using AstraTTS.Web.Middleware;
using AstraTTS.Web.Models;
using AstraTTS.Web.Services;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Abstractions;
using Microsoft.AspNetCore.Mvc.Filters;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;

namespace AstraTTS.Web.Tests
{
    public class TtsStreamSecurityTests
    {
        private static readonly JsonSerializerOptions CamelCaseOptions = new()
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        };

        private sealed class FakeEngine : ITtsEngine
        {
            private readonly Func<TTSConfig, Task>? _onLoadAsync;

            public FakeEngine(Func<TTSConfig, Task>? onLoadAsync = null)
            {
                _onLoadAsync = onLoadAsync;
            }

            public int SamplingRate => 32000;

            public Task LoadAsync(TTSConfig config)
                => _onLoadAsync != null ? _onLoadAsync(config) : Task.CompletedTask;

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new float[16], TokenCount = 1, SampleRate = SamplingRate });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text,
                TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new float[16];
            }

            public void Dispose() { }
        }

        private sealed class TestFixture : IDisposable
        {
            public string Root { get; }
            public TTSConfig Config { get; }
            public AstraTtsSdk Sdk { get; }
            public StreamSessionManager SessionManager { get; }
            public AdminEndpointGuard AdminGuard { get; }

            private TestFixture(string root, TTSConfig config, AstraTtsSdk sdk, StreamSessionManager sessionManager)
            {
                Root = root;
                Config = config;
                Sdk = sdk;
                SessionManager = sessionManager;
                AdminGuard = new AdminEndpointGuard(sdk, NullLogger<AdminEndpointGuard>.Instance);
            }

            public static async Task<TestFixture> CreateAsync(
                bool enableAdminEndpoints = true,
                string? adminApiKey = null,
                int maxSessions = StreamSessionManager.DefaultMaxSessions,
                IEnumerable<Avatar>? extraAvatars = null,
                Func<TTSConfig, ITtsEngine>? engineFactory = null)
            {
                var root = Path.Combine(Path.GetTempPath(), "astratts-stream-sec-" + Guid.NewGuid().ToString("N"));
                Directory.CreateDirectory(Path.Combine(root, "models_v2", "default"));
                var avatars = new List<Avatar> { new() { Id = "default" } };
                if (extraAvatars != null)
                {
                    foreach (var avatar in extraAvatars)
                    {
                        avatars.Add(avatar);
                        var modelId = string.IsNullOrWhiteSpace(avatar.ModelId) ? avatar.Id : avatar.ModelId;
                        if (!string.IsNullOrWhiteSpace(modelId))
                        {
                            Directory.CreateDirectory(Path.Combine(root, "models_v2", modelId));
                        }
                    }
                }
                var config = new TTSConfig
                {
                    ResourcesDir = root,
                    DefaultAvatarId = "default",
                    UseEngineV2 = true,
                    PoolCapacity = 1,
                    EnableAdminEndpoints = enableAdminEndpoints,
                    AdminApiKey = adminApiKey,
                    Avatars = avatars
                };
                var sdk = new AstraTtsSdk(config, engineFactory ?? (_ => new FakeEngine()));
                await sdk.InitializeAsync();
                return new TestFixture(root, config, sdk, new StreamSessionManager(maxSessions));
            }

            public (TtsController Controller, DefaultHttpContext Http, MemoryStream Body) CreateController(
                Action<HttpRequest>? configureRequest = null)
            {
                var http = new DefaultHttpContext();
                var body = new MemoryStream();
                http.Response.Body = body;
                configureRequest?.Invoke(http.Request);
                var controller = new TtsController(Sdk, SessionManager, AdminGuard)
                {
                    ControllerContext = new ControllerContext { HttpContext = http }
                };
                return (controller, http, body);
            }

            public void Dispose()
            {
                Sdk.Dispose();
                try
                {
                    if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true);
                }
                catch
                {
                    // best effort
                }
            }
        }

        [Fact]
        public void GetStreamSessions_HasAdminEndpointAndIgnoreApiAttributes()
        {
            var method = typeof(TtsController).GetMethod(nameof(TtsController.GetStreamSessions));
            Assert.NotNull(method);
            Assert.NotNull(method!.GetCustomAttribute<AdminEndpointAttribute>());
            var explorer = method.GetCustomAttribute<ApiExplorerSettingsAttribute>();
            Assert.NotNull(explorer);
            Assert.True(explorer!.IgnoreApi);
        }

        [Fact]
        public async Task GetStreamSessions_EnforcesAdminEndpointProtection_AndDoesNotExposeTokens()
        {
            using var fixture = await TestFixture.CreateAsync(enableAdminEndpoints: true, adminApiKey: "admin-secret");

            // 未提供密钥 -> 401
            var httpMissing = new DefaultHttpContext();
            httpMissing.RequestServices = new ServiceCollection().AddSingleton(fixture.AdminGuard).BuildServiceProvider();
            var filterMissing = new AuthorizationFilterContext(
                new ActionContext(httpMissing, new RouteData(), new ActionDescriptor()),
                new List<IFilterMetadata>());
            new AdminEndpointAttribute().OnAuthorization(filterMissing);
            var missingResult = Assert.IsType<ObjectResult>(filterMissing.Result);
            Assert.Equal(StatusCodes.Status401Unauthorized, missingResult.StatusCode);

            // 错误密钥 -> 403
            var httpWrong = new DefaultHttpContext();
            httpWrong.Request.Headers["X-Admin-Key"] = "wrong-secret";
            httpWrong.RequestServices = new ServiceCollection().AddSingleton(fixture.AdminGuard).BuildServiceProvider();
            var filterWrong = new AuthorizationFilterContext(
                new ActionContext(httpWrong, new RouteData(), new ActionDescriptor()),
                new List<IFilterMetadata>());
            new AdminEndpointAttribute().OnAuthorization(filterWrong);
            var wrongResult = Assert.IsType<ObjectResult>(filterWrong.Result);
            Assert.Equal(StatusCodes.Status403Forbidden, wrongResult.StatusCode);

            // 禁用管理端点 -> 403
            fixture.Config.EnableAdminEndpoints = false;
            var httpDisabled = new DefaultHttpContext();
            httpDisabled.Request.Headers["X-Admin-Key"] = "admin-secret";
            httpDisabled.RequestServices = new ServiceCollection().AddSingleton(fixture.AdminGuard).BuildServiceProvider();
            var filterDisabled = new AuthorizationFilterContext(
                new ActionContext(httpDisabled, new RouteData(), new ActionDescriptor()),
                new List<IFilterMetadata>());
            new AdminEndpointAttribute().OnAuthorization(filterDisabled);
            var disabledResult = Assert.IsType<ObjectResult>(filterDisabled.Result);
            Assert.Equal(StatusCodes.Status403Forbidden, disabledResult.StatusCode);

            // 列表响应绝不包含 sessionToken 或 tokenHash
            var created = fixture.SessionManager.CreateSession("secret synthesis text", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var (controller, _, _) = fixture.CreateController();
            var ok = Assert.IsType<OkObjectResult>(controller.GetStreamSessions());
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            Assert.Contains(created.SessionId, json, StringComparison.Ordinal);
            Assert.DoesNotContain(created.SessionToken, json, StringComparison.Ordinal);
            Assert.DoesNotContain("tokenHash", json, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("sessionToken", json, StringComparison.OrdinalIgnoreCase);
        }

        [Fact]
        public async Task CreateStreamSession_ReturnsSessionToken_AndEnforcesMaxTextLength()
        {
            using var fixture = await TestFixture.CreateAsync();
            var (controller, _, _) = fixture.CreateController();

            // 超过上限 -> 400
            var tooLong = new string('a', TtsController.MaxStreamTextLength + 1);
            var badResult = await controller.CreateStreamSession(new TtsRequest { Text = tooLong });
            Assert.IsType<BadRequestObjectResult>(badResult);

            // 恰好等于上限 -> 200 并返回 sessionId, sessionToken, streamUrl
            var atLimit = new string('a', TtsController.MaxStreamTextLength);
            var okResult = await controller.CreateStreamSession(new TtsRequest { Text = atLimit });
            var ok = Assert.IsType<OkObjectResult>(okResult);
            var json = JsonSerializer.Serialize(ok.Value, CamelCaseOptions);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            var sessionId = root.GetProperty("sessionId").GetString();
            var sessionToken = root.GetProperty("sessionToken").GetString();
            var streamUrl = root.GetProperty("streamUrl").GetString();

            Assert.False(string.IsNullOrWhiteSpace(sessionId));
            Assert.False(string.IsNullOrWhiteSpace(sessionToken));
            Assert.False(string.IsNullOrWhiteSpace(streamUrl));
            Assert.DoesNotContain(sessionToken!, streamUrl!, StringComparison.Ordinal);
        }

        [Fact]
        public async Task CreateStreamSession_WhenAll256StreamsActive_Returns429WithRetryAfter_AndPreservesActiveStreams()
        {
            using var fixture = await TestFixture.CreateAsync(maxSessions: StreamSessionManager.DefaultMaxSessions);
            var activeSessions = new List<StreamSession>(StreamSessionManager.DefaultMaxSessions);

            for (int i = 0; i < StreamSessionManager.DefaultMaxSessions; i++)
            {
                var created = fixture.SessionManager.CreateSession($"stream-{i}", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
                Assert.Equal(
                    StreamSessionAccessResult.Success,
                    fixture.SessionManager.TryStartSession(created.SessionId, created.SessionToken, out var session));
                activeSessions.Add(session!);
            }

            var (controller, http, _) = fixture.CreateController();
            var result = await controller.CreateStreamSession(new TtsRequest { Text = "overflow" });

            var statusResult = Assert.IsType<ObjectResult>(result);
            Assert.Equal(StatusCodes.Status429TooManyRequests, statusResult.StatusCode);
            Assert.False(string.IsNullOrWhiteSpace(http.Response.Headers.RetryAfter.ToString()));

            // 全部 256 路活跃流保持运行、未被取消
            Assert.Equal(StreamSessionManager.DefaultMaxSessions, fixture.SessionManager.GetAllSessions().Count());
            Assert.All(activeSessions, s =>
            {
                Assert.True(s.IsActive);
                Assert.False(s.IsCompleted);
                Assert.True(s.TryGetCancellationToken(out var ct));
                Assert.False(ct.IsCancellationRequested);
            });
        }

        [Fact]
        public async Task GetStream_RequiresValidTokenHeader_RejectsMissingInvalidAndQueryString()
        {
            using var fixture = await TestFixture.CreateAsync();
            var created = fixture.SessionManager.CreateSession("hello stream", null, null, 1f, 0.35f, 1f, 15, 22, null, null);

            // 1. 缺少令牌 -> 401 + WWW-Authenticate: Bearer
            var (cMissing, httpMissing, _) = fixture.CreateController();
            await cMissing.GetStream(created.SessionId);
            Assert.Equal(StatusCodes.Status401Unauthorized, httpMissing.Response.StatusCode);
            Assert.Equal("Bearer", httpMissing.Response.Headers.WWWAuthenticate.ToString());

            // 2. 仅放在查询参数中 -> 拒绝 (401)
            var (cQuery, httpQuery, _) = fixture.CreateController(r =>
                r.QueryString = new QueryString($"?token={created.SessionToken}&sessionToken={created.SessionToken}"));
            await cQuery.GetStream(created.SessionId);
            Assert.Equal(StatusCodes.Status401Unauthorized, httpQuery.Response.StatusCode);

            // 3. 错误令牌 -> 403
            var (cWrong, httpWrong, _) = fixture.CreateController(r => r.Headers["X-Stream-Token"] = "wrong-token");
            await cWrong.GetStream(created.SessionId);
            Assert.Equal(StatusCodes.Status403Forbidden, httpWrong.Response.StatusCode);

            // 4. 合法 X-Stream-Token -> 200 并输出 PCM 数据
            var (cValidHeader, httpValidHeader, bodyValidHeader) = fixture.CreateController(r =>
                r.Headers["X-Stream-Token"] = created.SessionToken);
            await cValidHeader.GetStream(created.SessionId);
            Assert.Equal(StatusCodes.Status200OK, httpValidHeader.Response.StatusCode);
            Assert.Equal("audio/pcm", httpValidHeader.Response.ContentType);
            Assert.True(bodyValidHeader.Length > 0);

            // 5. 合法 Authorization: Bearer -> 200 并输出 PCM 数据
            var created2 = fixture.SessionManager.CreateSession("hello bearer", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var (cBearer, httpBearer, bodyBearer) = fixture.CreateController(r =>
                r.Headers.Authorization = $"Bearer {created2.SessionToken}");
            await cBearer.GetStream(created2.SessionId);
            Assert.Equal(StatusCodes.Status200OK, httpBearer.Response.StatusCode);
            Assert.True(bodyBearer.Length > 0);
        }

        [Fact]
        public async Task CancelStreamSession_RequiresMatchingTokenOrValidAdminCredentials()
        {
            using var fixture = await TestFixture.CreateAsync(enableAdminEndpoints: true, adminApiKey: "admin-secret");
            var created = fixture.SessionManager.CreateSession("cancel me", null, null, 1f, 0.35f, 1f, 15, 22, null, null);

            // 1. 无凭据 -> 401
            var (cMissing, httpMissing, _) = fixture.CreateController();
            Assert.IsType<UnauthorizedObjectResult>(cMissing.CancelStreamSession(created.SessionId));
            Assert.Equal("Bearer", httpMissing.Response.Headers.WWWAuthenticate.ToString());
            Assert.NotNull(fixture.SessionManager.GetSession(created.SessionId));

            // 2. 错误会话令牌 -> 403
            var (cWrongToken, _, _) = fixture.CreateController(r => r.Headers["X-Stream-Token"] = "wrong-token");
            var wrongTokenResult = Assert.IsType<ObjectResult>(cWrongToken.CancelStreamSession(created.SessionId));
            Assert.Equal(StatusCodes.Status403Forbidden, wrongTokenResult.StatusCode);
            Assert.NotNull(fixture.SessionManager.GetSession(created.SessionId));

            // 3. 错误管理员密钥 -> 403
            var (cWrongAdmin, _, _) = fixture.CreateController(r => r.Headers["X-Admin-Key"] = "wrong-admin");
            var wrongAdminResult = Assert.IsType<ObjectResult>(cWrongAdmin.CancelStreamSession(created.SessionId));
            Assert.Equal(StatusCodes.Status403Forbidden, wrongAdminResult.StatusCode);
            Assert.NotNull(fixture.SessionManager.GetSession(created.SessionId));

            // 4. 合法会话令牌 -> 200
            var (cValidToken, _, _) = fixture.CreateController(r => r.Headers.Authorization = $"Bearer {created.SessionToken}");
            Assert.IsType<OkObjectResult>(cValidToken.CancelStreamSession(created.SessionId));
            Assert.Null(fixture.SessionManager.GetSession(created.SessionId));

            // 5. 合法管理员密钥 -> 200（可取消任意会话）
            var created2 = fixture.SessionManager.CreateSession("admin cancel", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var (cAdmin, _, _) = fixture.CreateController(r => r.Headers["X-Admin-Key"] = "admin-secret");
            Assert.IsType<OkObjectResult>(cAdmin.CancelStreamSession(created2.SessionId));
            Assert.Null(fixture.SessionManager.GetSession(created2.SessionId));

            // 6. 管理端点禁用时，管理员密钥被拒绝 (403)，但会话自身令牌仍可取消
            fixture.Config.EnableAdminEndpoints = false;
            var created3 = fixture.SessionManager.CreateSession("self cancel when admin disabled", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var (cAdminDisabled, _, _) = fixture.CreateController(r => r.Headers["X-Admin-Key"] = "admin-secret");
            var disabledResult = Assert.IsType<ObjectResult>(cAdminDisabled.CancelStreamSession(created3.SessionId));
            Assert.Equal(StatusCodes.Status403Forbidden, disabledResult.StatusCode);
            Assert.NotNull(fixture.SessionManager.GetSession(created3.SessionId));

            var (cSelfCancel, _, _) = fixture.CreateController(r => r.Headers["X-Stream-Token"] = created3.SessionToken);
            Assert.IsType<OkObjectResult>(cSelfCancel.CancelStreamSession(created3.SessionId));
            Assert.Null(fixture.SessionManager.GetSession(created3.SessionId));
        }

        [Fact]
        public async Task CancelStreamSession_WhenAdminApiKeyUnset_StillRequiresSessionToken()
        {
            using var fixture = await TestFixture.CreateAsync(enableAdminEndpoints: true, adminApiKey: null);
            var created = fixture.SessionManager.CreateSession("default config", null, null, 1f, 0.35f, 1f, 15, 22, null, null);

            // 未配置 AdminApiKey 时不得绕过会话令牌校验
            var (cMissing, _, _) = fixture.CreateController();
            Assert.IsType<UnauthorizedObjectResult>(cMissing.CancelStreamSession(created.SessionId));
            Assert.NotNull(fixture.SessionManager.GetSession(created.SessionId));

            var (cValid, _, _) = fixture.CreateController(r => r.Headers["X-Stream-Token"] = created.SessionToken);
            Assert.IsType<OkObjectResult>(cValid.CancelStreamSession(created.SessionId));
            Assert.Null(fixture.SessionManager.GetSession(created.SessionId));
        }

        [Fact]
        public async Task GetStream_WhenGetSamplingRateThrowsInvalidOperation_RethrowsAndReleasesSessionAndCts()
        {
            using var fixture = await TestFixture.CreateAsync(
                maxSessions: 1,
                extraAvatars: new[] { new Avatar { Id = "broken", ModelId = "broken" } },
                engineFactory: cfg => new FakeEngine(c =>
                    string.Equals(c.DefaultAvatarId, "broken", StringComparison.Ordinal)
                        ? Task.FromException(new InvalidOperationException("Simulated model load failure"))
                        : Task.CompletedTask));

            var created = fixture.SessionManager.CreateSession("fail on sample rate", "broken", null, 1f, 0.35f, 1f, 15, 22, null, null);
            var session = fixture.SessionManager.GetSession(created.SessionId);
            Assert.NotNull(session);

            var (controller, _, _) = fixture.CreateController(r => r.Headers["X-Stream-Token"] = created.SessionToken);
            var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => controller.GetStream(created.SessionId));
            Assert.Contains("Simulated model load failure", ex.Message, StringComparison.Ordinal);

            // 会话槽位立即释放、CTS 立即销毁
            Assert.Null(fixture.SessionManager.GetSession(created.SessionId));
            Assert.Empty(fixture.SessionManager.GetAllSessions());
            Assert.False(session!.TryGetCancellationToken(out _));

            // 容量为 1 时，后续创建新会话不应返回 429
            var (nextController, _, _) = fixture.CreateController();
            var nextResult = await nextController.CreateStreamSession(new TtsRequest { Text = "recovered" });
            Assert.IsType<OkObjectResult>(nextResult);
        }

        [Fact]
        public async Task GetStream_WhenGetSamplingRateThrowsValidationException_RethrowsAndReleasesSessionAndCts()
        {
            using var fixture = await TestFixture.CreateAsync(
                maxSessions: 1,
                extraAvatars: new[] { new Avatar { Id = "invalid-model", ModelId = "invalid-model" } },
                engineFactory: cfg => new FakeEngine(c =>
                    string.Equals(c.DefaultAvatarId, "invalid-model", StringComparison.Ordinal)
                        ? Task.FromException(new TtsValidationException("Invalid model metadata"))
                        : Task.CompletedTask));

            var created = fixture.SessionManager.CreateSession("fail on validation", "invalid-model", null, 1f, 0.35f, 1f, 15, 22, null, null);
            var session = fixture.SessionManager.GetSession(created.SessionId);
            Assert.NotNull(session);

            var (controller, _, _) = fixture.CreateController(r => r.Headers["X-Stream-Token"] = created.SessionToken);
            var ex = await Assert.ThrowsAsync<TtsValidationException>(() => controller.GetStream(created.SessionId));
            Assert.Contains("Invalid model metadata", ex.Message, StringComparison.Ordinal);

            // 会话槽位立即释放、CTS 立即销毁
            Assert.Null(fixture.SessionManager.GetSession(created.SessionId));
            Assert.Empty(fixture.SessionManager.GetAllSessions());
            Assert.False(session!.TryGetCancellationToken(out _));

            // 容量为 1 时，后续创建新会话不应返回 429
            var (nextController, _, _) = fixture.CreateController();
            var nextResult = await nextController.CreateStreamSession(new TtsRequest { Text = "recovered after validation error" });
            Assert.IsType<OkObjectResult>(nextResult);
        }

        [Fact]
        public async Task GetStream_WhenCancelledBeforeSamplingRate_Returns499AndReleasesSessionAndCts()
        {
            using var fixture = await TestFixture.CreateAsync(maxSessions: 1);
            var created = fixture.SessionManager.CreateSession("cancelled early", null, null, 1f, 0.35f, 1f, 15, 22, null, null);
            var session = fixture.SessionManager.GetSession(created.SessionId);
            Assert.NotNull(session);

            using var abortedCts = new CancellationTokenSource();
            abortedCts.Cancel();

            var (controller, http, _) = fixture.CreateController(r => r.Headers["X-Stream-Token"] = created.SessionToken);
            http.RequestAborted = abortedCts.Token;

            await controller.GetStream(created.SessionId);

            Assert.Equal(499, http.Response.StatusCode);
            Assert.Null(fixture.SessionManager.GetSession(created.SessionId));
            Assert.Empty(fixture.SessionManager.GetAllSessions());
            Assert.False(session!.TryGetCancellationToken(out _));

            // 容量为 1 时，后续创建新会话不应返回 429
            var (nextController, _, _) = fixture.CreateController();
            var nextResult = await nextController.CreateStreamSession(new TtsRequest { Text = "recovered after cancel" });
            Assert.IsType<OkObjectResult>(nextResult);
        }
    }
}

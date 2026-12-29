using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using Xunit;

namespace AstraTTS.Tests
{
    public class EngineeringCoreTests
    {
        private sealed class FakeEngine : ITtsEngine
        {
            private readonly int _loadDelayMs;
            private readonly bool _failLoad;
            public int LoadCount;
            public int DisposeCount;
            public Action? OnDispose;
            public int SamplingRate => 32000;

            public FakeEngine(int loadDelayMs = 0, bool failLoad = false)
            {
                _loadDelayMs = loadDelayMs;
                _failLoad = failLoad;
            }

            public async Task LoadAsync(TTSConfig config)
            {
                Interlocked.Increment(ref LoadCount);
                if (_loadDelayMs > 0) await Task.Delay(_loadDelayMs);
                if (_failLoad) throw new InvalidOperationException("fake load failure");
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = 32000 });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text, TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new[] { 0.1f };
            }

            public void Dispose()
            {
                Interlocked.Increment(ref DisposeCount);
                OnDispose?.Invoke();
            }
        }

        [Fact]
        public async Task Pool_ConcurrentInitialize_LoadsTemplateOnce_AndLeasesCapacity()
        {
            var config = new TTSConfig { PoolCapacity = 2, ReuseMemory = true };
            var engines = new List<FakeEngine>();
            var pool = new TtsEnginePool(config, _ =>
            {
                var e = new FakeEngine(loadDelayMs: 30);
                lock (engines) engines.Add(e);
                return e;
            });

            try
            {
                await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => pool.InitializeAsync()));
                Assert.Equal(2, engines.Count);
                Assert.Equal(1, engines[0].LoadCount);
                Assert.Equal(0, engines[1].LoadCount);
                Assert.Equal(2, pool.Available);
                Assert.Equal(0, pool.ActiveLeases);

                using var lease1 = await pool.LeaseAsync();
                using var lease2 = await pool.LeaseAsync();
                Assert.Equal(2, pool.ActiveLeases);
                Assert.Equal(0, pool.Available);

                using var cts = new CancellationTokenSource(50);
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => pool.LeaseAsync(cts.Token));
            }
            finally
            {
                pool.Dispose();
            }
        }

        [Fact]
        public async Task Pool_ReuseMemory_Dispose_DisposesSharedCopiesBeforeTemplateOnce()
        {
            var engines = new List<FakeEngine>();
            var disposeOrder = new List<int>();
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 2, ReuseMemory = true }, _ =>
            {
                var e = new FakeEngine();
                lock (engines)
                {
                    int index = engines.Count;
                    engines.Add(e);
                    e.OnDispose = () => { lock (disposeOrder) disposeOrder.Add(index); };
                }
                return e;
            });

            await pool.InitializeAsync();
            Assert.Equal(2, engines.Count);
            Assert.Equal(1, engines[0].LoadCount);
            Assert.Equal(0, engines[1].LoadCount);

            pool.Dispose();
            Assert.Equal(new[] { 1, 0 }, disposeOrder);
            Assert.All(engines, e => Assert.Equal(1, e.DisposeCount));

            pool.Dispose();
            Assert.All(engines, e => Assert.Equal(1, e.DisposeCount));
        }

        [Fact]
        public async Task Pool_LoadFailure_DisposesPartiallyCreatedTemplate()
        {
            var engines = new List<FakeEngine>();
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 1 }, _ =>
            {
                var e = new FakeEngine(failLoad: true);
                engines.Add(e);
                return e;
            });

            await Assert.ThrowsAsync<InvalidOperationException>(() => pool.InitializeAsync());
            Assert.Single(engines);
            Assert.Equal(1, engines[0].LoadCount);
            Assert.Equal(1, engines[0].DisposeCount);
            pool.Dispose();
        }

        [Fact]
        public async Task Pool_DisposeWithOutstandingLease_DefersEngineDisposalUntilReturn()
        {
            FakeEngine? engine = null;
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 1 }, _ =>
            {
                engine = new FakeEngine();
                return engine;
            });

            await pool.InitializeAsync();
            var lease = await pool.LeaseAsync();
            pool.Dispose();

            Assert.NotNull(engine);
            Assert.Equal(0, engine!.DisposeCount);
            await Assert.ThrowsAsync<ObjectDisposedException>(() => pool.LeaseAsync());

            lease.Dispose();
            Assert.Equal(1, engine.DisposeCount);
            Assert.Equal(0, pool.ActiveLeases);
            lease.Dispose(); // idempotent
            Assert.Equal(1, engine.DisposeCount);
        }

        [Fact]
        public void Config_YamlSave_DoesNotSerializeDerivedPaths()
        {
            string temp = Path.Combine(Path.GetTempPath(), $"astratts_cfg_{Guid.NewGuid():N}.yaml");
            try
            {
                var cfg = new TTSConfig { ResourcesDir = "./resources", DefaultAvatarId = "default" };
                cfg.Save(temp);
                string yaml = File.ReadAllText(temp);
                Assert.Contains("ResourcesDir", yaml);
                Assert.DoesNotContain("SharedDir:", yaml);
                Assert.DoesNotContain("ModelsV1Dir:", yaml);
                Assert.DoesNotContain("ModelsV2Dir:", yaml);
                Assert.DoesNotContain("G2PModelsDir:", yaml);
                Assert.DoesNotContain("AvatarsDir:", yaml);
            }
            finally
            {
                if (File.Exists(temp)) File.Delete(temp);
            }
        }

        [Fact]
        public void InferenceStats_CloneIsIndependentSnapshot()
        {
            var stats = new InferenceStats { GptSteps = 3, TotalMs = 100, AudioSamples = 16000, SampleRate = 32000 };
            var snapshot = stats.Clone();
            stats.Reset();
            Assert.Equal(0, stats.GptSteps);
            Assert.Equal(3, snapshot.GptSteps);
            Assert.Equal(100, snapshot.TotalMs);
            Assert.Equal(0.5, snapshot.AudioSeconds, 3);
        }

        [Fact]
        public async Task Pool_DisposeWithQueuedWaiters_WakesWaitersImmediatelyWithObjectDisposedException()
        {
            FakeEngine? engine = null;
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 1 }, _ =>
            {
                engine = new FakeEngine();
                return engine;
            });

            await pool.InitializeAsync();
            var activeLease = await pool.LeaseAsync();

            var waiter1 = pool.LeaseAsync();
            var waiter2 = pool.LeaseAsync();

            // Give waiters a moment to enter _semaphore.WaitAsync
            await Task.Delay(30);
            Assert.False(waiter1.IsCompleted);
            Assert.False(waiter2.IsCompleted);

            // Disposing while activeLease is still held must wake queued waiters immediately
            pool.Dispose();

            var timeout = Task.Delay(TimeSpan.FromSeconds(10));
            var allWaiters = Task.WhenAll(waiter1, waiter2);
            var completed = await Task.WhenAny(allWaiters, timeout);
            Assert.Same(allWaiters, completed);

            // Observe the WhenAll task too; otherwise its AggregateException (with two
            // ObjectDisposedExceptions) can surface later via TaskScheduler.UnobservedTaskException
            // during GC in an unrelated test.
            Assert.True(allWaiters.IsFaulted);
            var allEx = allWaiters.Exception;
            Assert.NotNull(allEx);
            Assert.Equal(2, allEx!.InnerExceptions.Count);
            Assert.All(allEx.InnerExceptions, ex => Assert.IsType<ObjectDisposedException>(ex));
            await Assert.ThrowsAsync<ObjectDisposedException>(() => waiter1);
            await Assert.ThrowsAsync<ObjectDisposedException>(() => waiter2);

            // Active engine disposal remains deferred until activeLease is returned
            Assert.NotNull(engine);
            Assert.Equal(0, engine!.DisposeCount);

            activeLease.Dispose();
            Assert.Equal(1, engine.DisposeCount);
            Assert.Equal(0, pool.ActiveLeases);
        }

        [Fact]
        public async Task Pool_CallerCancellationDuringDispose_PreservesOperationCanceledException()
        {
            var pool = new TtsEnginePool(new TTSConfig { PoolCapacity = 1 }, _ => new FakeEngine());
            await pool.InitializeAsync();
            var activeLease = await pool.LeaseAsync();

            try
            {
                using var cts = new CancellationTokenSource();
                var waiter = pool.LeaseAsync(cts.Token);
                await Task.Delay(30);
                Assert.False(waiter.IsCompleted);

                cts.Cancel();
                pool.Dispose();

                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiter);
            }
            finally
            {
                activeLease.Dispose();
                pool.Dispose();
            }
        }

        [Fact]
        public async Task Config_Save_IsAtomicAndCleansUpTempFileOnFailure()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_cfg_atomic_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            string configPath = Path.Combine(tempDir, "config.yaml");
            string dirAsTarget = Path.Combine(tempDir, "existing_dir.yaml");
            Directory.CreateDirectory(dirAsTarget);

            try
            {
                var cfg = new TTSConfig { DefaultAvatarId = "v1", Speed = 1.25f };
                cfg.Save(configPath);

                // No stray temp files after successful atomic save
                Assert.Empty(Directory.GetFiles(tempDir, "*.tmp"));
                var reloaded = TTSConfig.DeserializeFile(configPath);
                Assert.Equal("v1", reloaded.DefaultAvatarId);
                Assert.Equal(1.25f, reloaded.Speed);

                // Concurrent saves and loads should never see truncated/corrupt files
                var exceptions = new System.Collections.Concurrent.ConcurrentBag<Exception>();
                using var cts = new CancellationTokenSource();
                var writerTask = Task.Run(() =>
                {
                    try
                    {
                        for (int i = 0; i < 40; i++)
                        {
                            var next = cfg.Clone();
                            next.DefaultAvatarId = $"v{i}";
                            next.Save(configPath);
                        }
                    }
                    finally
                    {
                        // Always stop the reader loop so a failed Save fails the test instead of hanging.
                        cts.Cancel();
                    }
                });

                var readerTask = Task.Run(() =>
                {
                    while (!cts.IsCancellationRequested)
                    {
                        try
                        {
                            var loaded = TTSConfig.DeserializeFile(configPath);
                            Assert.StartsWith("v", loaded.DefaultAvatarId);
                        }
                        catch (Exception ex)
                        {
                            exceptions.Add(ex);
                        }
                    }
                });

                await Task.WhenAll(writerTask, readerTask);
                Assert.Empty(exceptions);
                Assert.Empty(Directory.GetFiles(tempDir, "*.tmp"));

                // Saving over a directory should fail and clean up any temp file
                var saveError = Assert.ThrowsAny<Exception>(() => cfg.Save(dirAsTarget));
                Assert.True(saveError is IOException || saveError is UnauthorizedAccessException, $"Unexpected save exception: {saveError.GetType().Name}");
                Assert.Empty(Directory.GetFiles(tempDir, "*.tmp"));
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public void Config_WindowsFileSharingRetry_RetriesTransientErrorsAndFailsFastOnPermanentErrors()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_cfg_retry_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            string fileTarget = Path.Combine(tempDir, "config.yaml");

            try
            {
                // Transient IOException and UnauthorizedAccessException succeed with bounded backoff on Windows
                var delays = new List<int>();
                int attempts = 0;
                var result = TTSConfig.ExecuteWithWindowsFileSharingRetry(
                    fileTarget,
                    () =>
                    {
                        attempts++;
                        if (attempts == 1) throw new IOException("sharing violation");
                        if (attempts == 2) throw new UnauthorizedAccessException("access denied");
                        return "ok";
                    },
                    isWindows: () => true,
                    sleep: ms => delays.Add(ms));

                Assert.Equal("ok", result);
                Assert.Equal(3, attempts);
                Assert.Equal(new[] { 5, 10 }, delays);

                // Exhausting transient failures stops after 6 attempts with total backoff under 200ms
                delays.Clear();
                attempts = 0;
                Assert.Throws<IOException>(() => TTSConfig.ExecuteWithWindowsFileSharingRetry(
                    fileTarget,
                    () =>
                    {
                        attempts++;
                        throw new IOException("persistent lock");
                    },
                    isWindows: () => true,
                    sleep: ms => delays.Add(ms)));
                Assert.Equal(6, attempts);
                Assert.Equal(5, delays.Count);
                Assert.True(delays.Sum() < 200, $"Expected total retry backoff under 200ms, got {delays.Sum()}ms");

                // Permanent errors fail fast without retrying even on Windows
                foreach (var permanentEx in new Exception[]
                {
                    new FileNotFoundException("missing"),
                    new DirectoryNotFoundException("missing dir"),
                    new InvalidDataException("empty")
                })
                {
                    delays.Clear();
                    attempts = 0;
                    var thrown = Assert.ThrowsAny<Exception>(() => TTSConfig.ExecuteWithWindowsFileSharingRetry(
                        fileTarget,
                        () =>
                        {
                            attempts++;
                            throw permanentEx;
                        },
                        isWindows: () => true,
                        sleep: ms => delays.Add(ms)));
                    Assert.Same(permanentEx, thrown);
                    Assert.Equal(1, attempts);
                    Assert.Empty(delays);
                }

                // Existing directory targets fail fast without retrying even on Windows
                delays.Clear();
                attempts = 0;
                Assert.Throws<UnauthorizedAccessException>(() => TTSConfig.ExecuteWithWindowsFileSharingRetry(
                    tempDir,
                    () =>
                    {
                        attempts++;
                        throw new UnauthorizedAccessException("target is directory");
                    },
                    isWindows: () => true,
                    sleep: ms => delays.Add(ms)));
                Assert.Equal(1, attempts);
                Assert.Empty(delays);

                // Non-Windows platforms do not retry
                delays.Clear();
                attempts = 0;
                Assert.Throws<IOException>(() => TTSConfig.ExecuteWithWindowsFileSharingRetry(
                    fileTarget,
                    () =>
                    {
                        attempts++;
                        throw new IOException("non-windows error");
                    },
                    isWindows: () => false,
                    sleep: ms => delays.Add(ms)));
                Assert.Equal(1, attempts);
                Assert.Empty(delays);
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public void Config_Clone_ProducesDeepIndependentCopy()
        {
            var original = new TTSConfig
            {
                ResourcesDir = "./resources",
                DefaultAvatarId = "a1",
                Avatars = new List<Avatar>
                {
                    new Avatar
                    {
                        Id = "a1",
                        Name = "Avatar 1",
                        References = new List<ReferenceAudio>
                        {
                            new ReferenceAudio { Id = "r1", AudioPath = "r1.wav", Text = "hello" }
                        }
                    }
                },
                AllowedBrowseRoots = new List<string> { "/tmp" },
                G2P = new TTSConfig.G2PConfig { Languages = new List<string> { "zh", "en" } },
                Inference = new TTSConfig.InferenceConfig { MaxRetries = 5, SampleSteps = 8 }
            };

            var clone = original.Clone();
            clone.DefaultAvatarId = "a2";
            clone.Avatars[0].Name = "Modified";
            clone.Avatars[0].References.Add(new ReferenceAudio { Id = "r2", AudioPath = "r2.wav", Text = "world" });
            clone.Avatars.Add(new Avatar { Id = "a2" });
            clone.AllowedBrowseRoots!.Add("/var");
            clone.G2P.Languages.Add("ja");
            clone.Inference.MaxRetries = 9;

            Assert.Equal("a1", original.DefaultAvatarId);
            Assert.Single(original.Avatars);
            Assert.Equal("Avatar 1", original.Avatars[0].Name);
            Assert.Single(original.Avatars[0].References);
            Assert.Single(original.AllowedBrowseRoots!);
            Assert.Equal(2, original.G2P.Languages.Count);
            Assert.Equal(5, original.Inference.MaxRetries);
        }
    }

    [CollectionDefinition("ConfigGlobalState", DisableParallelization = true)]
    public sealed class ConfigGlobalStateCollectionDefinition { }

    [Collection("ConfigGlobalState")]
    public class EngineeringCoreConfigGlobalStateTests
    {
        [Fact]
        public async Task Sdk_ConcurrentApplyAndReload_SerializesRouterInitialization()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_sdk_reload_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            string configPath = Path.Combine(tempDir, "config.yaml");

            int activeLoads = 0;
            int maxConcurrentLoads = 0;
            int totalLoads = 0;

            var initialConfig = new TTSConfig
            {
                ResourcesDir = tempDir,
                DefaultAvatarId = "default",
                PoolCapacity = 1,
                Avatars = new List<Avatar> { new Avatar { Id = "default" } }
            };
            initialConfig.Save(configPath);
            var loadedConfig = TTSConfig.Load(configPath);

            var sdk = new AstraTtsSdk(loadedConfig, _ => new TrackingFakeEngine(
                loadDelayMs: 40,
                onLoadStart: () =>
                {
                    int current = Interlocked.Increment(ref activeLoads);
                    Interlocked.Increment(ref totalLoads);
                    while (true)
                    {
                        int snapshot = Volatile.Read(ref maxConcurrentLoads);
                        if (current <= snapshot) break;
                        if (Interlocked.CompareExchange(ref maxConcurrentLoads, current, snapshot) == snapshot) break;
                    }
                },
                onLoadEnd: () => Interlocked.Decrement(ref activeLoads)));

            try
            {
                await sdk.InitializeAsync();
                Volatile.Write(ref maxConcurrentLoads, 0);
                Volatile.Write(ref totalLoads, 0);

                var tasks = new List<Task>
                {
                    sdk.ApplyConfigAsync(loadedConfig.Clone()),
                    sdk.ReloadConfigAsync(),
                    sdk.ApplyConfigAsync(loadedConfig.Clone()),
                    sdk.ReloadConfigAsync()
                };

                await Task.WhenAll(tasks);

                Assert.Equal(4, totalLoads);
                Assert.Equal(1, maxConcurrentLoads);
            }
            finally
            {
                sdk.Dispose();
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public async Task Config_SaveLoadAndDeserialize_SucceedWithSharedDeleteReaderAndFailCleanlyOnInvalidTargets()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_cfg_shared_delete_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);
            string configPath = Path.Combine(tempDir, "config.yaml");
            string bomConfigPath = Path.Combine(tempDir, "config_bom.yaml");
            string badYamlPath = Path.Combine(tempDir, "bad.yaml");
            string emptyYamlPath = Path.Combine(tempDir, "empty.yaml");
            string dirAsTarget = Path.Combine(tempDir, "dir_target.yaml");
            Directory.CreateDirectory(dirAsTarget);

            try
            {
                var initial = new TTSConfig { DefaultAvatarId = "v0", Speed = 1.15f };
                initial.Save(configPath);

                // Hold an active shared-delete read handle while Save, Load, and DeserializeFile run concurrently
                using (var heldReader = new FileStream(
                    configPath,
                    FileMode.Open,
                    FileAccess.Read,
                    FileShare.ReadWrite | FileShare.Delete))
                {
                    var exceptions = new System.Collections.Concurrent.ConcurrentBag<Exception>();
                    using var cts = new CancellationTokenSource();

                    var writerTask = Task.Run(() =>
                    {
                        try
                        {
                            for (int i = 1; i <= 30; i++)
                            {
                                var next = initial.Clone();
                                next.DefaultAvatarId = $"v{i}";
                                next.Save(configPath);
                            }
                        }
                        finally
                        {
                            // Always stop the reader loops so a failed Save fails the test instead of hanging.
                            cts.Cancel();
                        }
                    });

                    var loadTask = Task.Run(() =>
                    {
                        while (!cts.IsCancellationRequested)
                        {
                            try
                            {
                                var loaded = TTSConfig.Load(configPath);
                                Assert.StartsWith("v", loaded.DefaultAvatarId);
                            }
                            catch (Exception ex)
                            {
                                exceptions.Add(ex);
                            }
                        }
                    });

                    var deserializeTask = Task.Run(() =>
                    {
                        while (!cts.IsCancellationRequested)
                        {
                            try
                            {
                                var deserialized = TTSConfig.DeserializeFile(configPath);
                                Assert.StartsWith("v", deserialized.DefaultAvatarId);
                            }
                            catch (Exception ex)
                            {
                                exceptions.Add(ex);
                            }
                        }
                    });

                    await Task.WhenAll(writerTask, loadTask, deserializeTask);
                    Assert.Empty(exceptions);
                    Assert.True(heldReader.CanRead);
                }

                Assert.Empty(Directory.GetFiles(tempDir, "*.tmp"));

                // UTF-8 BOM files deserialize cleanly through the shared-delete reader
                var bomBytes = new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: true)
                    .GetBytes("DefaultAvatarId: bom_avatar\nSpeed: 1.5\n");
                File.WriteAllBytes(bomConfigPath, bomBytes);
                var bomConfig = TTSConfig.DeserializeFile(bomConfigPath);
                Assert.Equal("bom_avatar", bomConfig.DefaultAvatarId);
                Assert.Equal(1.5f, bomConfig.Speed);

                // Invalid and empty files still fail strictly
                File.WriteAllText(badYamlPath, "Avatars: [unterminated");
                Assert.ThrowsAny<Exception>(() => TTSConfig.DeserializeFile(badYamlPath));

                File.WriteAllText(emptyYamlPath, "   ");
                Assert.Throws<InvalidDataException>(() => TTSConfig.DeserializeFile(emptyYamlPath));

                // Directory targets still fail and clean up any temporary file
                var dirSaveError = Assert.ThrowsAny<Exception>(() => initial.Save(dirAsTarget));
                Assert.True(dirSaveError is IOException || dirSaveError is UnauthorizedAccessException, $"Unexpected save exception: {dirSaveError.GetType().Name}");
                Assert.Empty(Directory.GetFiles(tempDir, "*.tmp"));
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        [Fact]
        public void Config_Load_ThrowsOnCorruptOrEmptyExistingFile()
        {
            string tempDir = Path.Combine(Path.GetTempPath(), $"astratts_cfg_strict_{Guid.NewGuid():N}");
            Directory.CreateDirectory(tempDir);

            try
            {
                string badYaml = Path.Combine(tempDir, "bad.yaml");
                File.WriteAllText(badYaml, "Avatars: [unterminated");
                Assert.ThrowsAny<Exception>(() => TTSConfig.Load(badYaml));

                string badJson = Path.Combine(tempDir, "bad.json");
                File.WriteAllText(badJson, "{ \"DefaultAvatarId\": ");
                Assert.ThrowsAny<Exception>(() => TTSConfig.Load(badJson));

                string emptyYaml = Path.Combine(tempDir, "empty.yaml");
                File.WriteAllText(emptyYaml, "   ");
                Assert.Throws<InvalidDataException>(() => TTSConfig.Load(emptyYaml));

                // Missing file still returns defaults (and LoadOrCreate still creates file)
                string missingYaml = Path.Combine(tempDir, "missing.yaml");
                var created = TTSConfig.LoadOrCreate(missingYaml);
                Assert.NotNull(created);
                Assert.True(File.Exists(missingYaml));
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        private sealed class TrackingFakeEngine : ITtsEngine
        {
            private readonly int _loadDelayMs;
            private readonly Action _onLoadStart;
            private readonly Action _onLoadEnd;
            public int SamplingRate => 32000;

            public TrackingFakeEngine(int loadDelayMs, Action onLoadStart, Action onLoadEnd)
            {
                _loadDelayMs = loadDelayMs;
                _onLoadStart = onLoadStart;
                _onLoadEnd = onLoadEnd;
            }

            public async Task LoadAsync(TTSConfig config)
            {
                _onLoadStart();
                try
                {
                    await Task.Delay(_loadDelayMs);
                }
                finally
                {
                    _onLoadEnd();
                }
            }

            public Task<TtsResult> PredictAsync(string text, TtsOptions options)
                => Task.FromResult(new TtsResult { Audio = new[] { 0.1f }, TokenCount = 1, SampleRate = 32000 });

            public async IAsyncEnumerable<float[]> PredictStreamAsync(
                string text, TtsOptions options,
                [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
            {
                await Task.Yield();
                yield return new[] { 0.1f };
            }

            public void Dispose() { }
        }
    }
}

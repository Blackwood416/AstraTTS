using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Config;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    /// <summary>
    /// 共享资源引用计数与所有权测试：不需要真实模型权重，使用可观察的假可释放对象验证
    /// InferenceEngineV2 / TtsEngineV2 的共享释放顺序与失败回滚。
    /// </summary>
    public class SharedResourceOwnershipTests
    {
        private sealed class CountingDisposable : IDisposable
        {
            private int _disposeCount;
            public int DisposeCount => Volatile.Read(ref _disposeCount);
            public void Dispose() => Interlocked.Increment(ref _disposeCount);
        }

        private sealed class FakeBertEncoder : IBertEncoder, IDisposable
        {
            private int _disposeCount;
            public int DisposeCount => Volatile.Read(ref _disposeCount);
            public string ComputeBackend => "fake";
            public float[] Encode(long[] inputIds, long[] attentionMask, long[] tokenTypeIds) => Array.Empty<float>();
            public float[] EncodePhoneFeatures(long[] inputIds, long[] attentionMask, long[] repeats) => Array.Empty<float>();
            public void Dispose() => Interlocked.Increment(ref _disposeCount);
        }

        private static void SetPrivateField<T>(object target, string name, T value)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            field.SetValue(target, value);
        }

        private static T GetPrivateField<T>(object target, string name)
        {
            var field = target.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic)
                ?? throw new InvalidOperationException($"找不到私有字段 {name}");
            return (T)field.GetValue(target)!;
        }

        [Fact]
        public void SharedModelResources_ReleasesResourcesOnceAfterLastReference()
        {
            var ssl = new CountingDisposable();
            var gptStep = new CountingDisposable();
            var holder = new InferenceEngineV2.SharedModelResources(ssl, gptStep);

            holder.Acquire();
            holder.Release();
            Assert.Equal(0, ssl.DisposeCount);

            holder.Release();
            Assert.Equal(1, ssl.DisposeCount);
            Assert.Equal(1, gptStep.DisposeCount);

            holder.Dispose();
            Assert.Equal(1, ssl.DisposeCount);
            Assert.Equal(1, gptStep.DisposeCount);
            Assert.Throws<ObjectDisposedException>(() => holder.Acquire());
        }

        [Fact]
        public async Task SharedModelResources_ConcurrentAcquireRelease_DisposesExactlyOnce()
        {
            var resource = new CountingDisposable();
            var holder = new InferenceEngineV2.SharedModelResources(resource);

            var tasks = Enumerable.Range(0, 8).Select(_ => Task.Run(() =>
            {
                for (int i = 0; i < 200; i++)
                {
                    holder.Acquire();
                    holder.Release();
                }
            })).ToArray();

            await Task.WhenAll(tasks);
            Assert.Equal(0, resource.DisposeCount);

            holder.Release();
            Assert.Equal(1, resource.DisposeCount);
        }

        [Fact]
        public void InferenceEngineV2_ShareModelsFrom_KeepsResourcesAliveUntilLastOwnerDisposed()
        {
            var resource = new CountingDisposable();
            var template = new InferenceEngineV2();
            SetPrivateField(template, "_sharedResources", new InferenceEngineV2.SharedModelResources(resource));

            var follower = new InferenceEngineV2();
            follower.ShareModelsFrom(template);
            Assert.True(follower.IsShared);

            template.Dispose();
            Assert.Equal(0, resource.DisposeCount);

            follower.Dispose();
            Assert.Equal(1, resource.DisposeCount);

            follower.Dispose();
            template.Dispose();
            Assert.Equal(1, resource.DisposeCount);
        }

        [Fact]
        public void InferenceEngineV2_DisposingSharedCopyFirst_KeepsTemplateResourcesAlive()
        {
            var resource = new CountingDisposable();
            var template = new InferenceEngineV2();
            SetPrivateField(template, "_sharedResources", new InferenceEngineV2.SharedModelResources(resource));

            var follower = new InferenceEngineV2();
            follower.ShareModelsFrom(template);

            follower.Dispose();
            Assert.Equal(0, resource.DisposeCount);

            template.Dispose();
            Assert.Equal(1, resource.DisposeCount);
        }

        [Fact]
        public void InferenceEngineV2_ShareModelsFrom_DisposedTemplate_Throws()
        {
            var template = new InferenceEngineV2();
            SetPrivateField(template, "_sharedResources",
                new InferenceEngineV2.SharedModelResources(new CountingDisposable()));
            template.Dispose();

            var follower = new InferenceEngineV2();
            Assert.Throws<ObjectDisposedException>(() => follower.ShareModelsFrom(template));
            follower.Dispose();
        }

        [Fact]
        public void TtsEngineV2_SharedCopy_DoesNotDisposeTemplateFrontendUntilLastOwner()
        {
            var bert = new CountingDisposable();
            var japaneseG2p = new CountingDisposable();
            var template = new TtsEngineV2();
            SetPrivateField(template, "_frontendResources", new SharedFrontendResources(bert, japaneseG2p));

            var follower = new TtsEngineV2();
            follower.ShareResourcesFrom(template);

            template.Dispose();
            Assert.Equal(0, bert.DisposeCount);
            Assert.Equal(0, japaneseG2p.DisposeCount);

            follower.Dispose();
            Assert.Equal(1, bert.DisposeCount);
            Assert.Equal(1, japaneseG2p.DisposeCount);

            follower.Dispose();
            template.Dispose();
            Assert.Equal(1, bert.DisposeCount);
        }

        [Fact]
        public void TtsEngineV2_DisposingSharedCopyFirst_KeepsTemplateFrontendAlive()
        {
            var bert = new CountingDisposable();
            var template = new TtsEngineV2();
            SetPrivateField(template, "_frontendResources", new SharedFrontendResources(bert));

            var follower = new TtsEngineV2();
            follower.ShareResourcesFrom(template);

            follower.Dispose();
            Assert.Equal(0, bert.DisposeCount);

            template.Dispose();
            Assert.Equal(1, bert.DisposeCount);
        }

        [Fact]
        public void TtsEngineV2_ShareResourcesFrom_SharesEngineAndFrontendReferences()
        {
            var modelResource = new CountingDisposable();
            var frontendResource = new CountingDisposable();
            var template = new TtsEngineV2();
            var templateEngine = GetPrivateField<InferenceEngineV2>(template, "_engine");
            SetPrivateField(templateEngine, "_sharedResources",
                new InferenceEngineV2.SharedModelResources(modelResource));
            SetPrivateField(template, "_frontendResources", new SharedFrontendResources(frontendResource));

            var follower = new TtsEngineV2();
            follower.ShareResourcesFrom(template);

            template.Dispose();
            Assert.Equal(0, modelResource.DisposeCount);
            Assert.Equal(0, frontendResource.DisposeCount);

            follower.Dispose();
            Assert.Equal(1, modelResource.DisposeCount);
            Assert.Equal(1, frontendResource.DisposeCount);
        }

        [Fact]
        public void TtsEngineV2_ShareResourcesFrom_DisposedTemplate_Throws()
        {
            var template = new TtsEngineV2();
            template.Dispose();

            var follower = new TtsEngineV2();
            Assert.Throws<ObjectDisposedException>(() => follower.ShareResourcesFrom(template));
            follower.Dispose();
        }

        [Fact]
        public void InferenceEngineV2_LoadModels_FileFailure_RollsBackWithoutDisposingSharedBert()
        {
            string root = Path.Combine(Path.GetTempPath(), $"astratts_v2_rollback_{Guid.NewGuid():N}");
            string modelDir = Path.Combine(root, "models_v2", "default");
            Directory.CreateDirectory(modelDir);
            try
            {
                File.WriteAllText(Path.Combine(modelDir, "config.json"), "{}");
                File.WriteAllBytes(Path.Combine(modelDir, "gpt_step.safetensors"), Array.Empty<byte>());
                File.WriteAllBytes(Path.Combine(modelDir, "gpt_encoder.safetensors"), Array.Empty<byte>());

                var config = new TTSConfig
                {
                    ResourcesDir = root,
                    DefaultAvatarId = "default",
                    V2Accelerator = "cpu"
                };
                var sharedBert = new FakeBertEncoder();
                using var engine = new InferenceEngineV2();

                Assert.Throws<FileNotFoundException>(() => engine.LoadModels(modelDir, config, sharedBert));

                Assert.Equal(0, sharedBert.DisposeCount);
                Assert.False(engine.IsLoaded);
                Assert.Null(GetPrivateField<object?>(engine, "_sharedResources"));
                Assert.Null(GetPrivateField<object?>(engine, "_bertBackend"));
            }
            finally
            {
                if (Directory.Exists(root)) Directory.Delete(root, true);
            }
        }
    }
}

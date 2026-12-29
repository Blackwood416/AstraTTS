using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using AstraTTS.Vulkan;
using Vortice.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    [Collection("Vulkan")]
    public class VulkanStagingTests
    {
        private readonly record struct RecordedBarrier(
            VkPipelineStageFlags SrcStage,
            VkAccessFlags SrcAccess,
            VkPipelineStageFlags DstStage,
            VkAccessFlags DstAccess);

        [Fact]
        public void StageUpload_DecodeEncpThreeUploads_CoalescesIntoTwoBarriersAndThreeCopies()
        {
            var events = new List<string>();
            var barriers = new List<RecordedBarrier>();
            var copies = new List<ulong>();

            using var staging = new VulkanStaging(
                (srcStage, srcAccess, dstStage, dstAccess) =>
                {
                    barriers.Add(new RecordedBarrier(srcStage, srcAccess, dstStage, dstAccess));
                    events.Add($"B:{srcStage}->{dstStage}");
                },
                (_, _, _, _, size) =>
                {
                    copies.Add(size);
                    events.Add($"C:{size}");
                });

            staging.Begin(reserveUploadBytes: 4096);

            // Simulate VulkanV5Encp.DecodeEncp staging 3 independent host buffers outside GPU lock:
            // codes (int[]), bert (float[]), phones (int[])
            var codes = new byte[128];
            var bert = new byte[1024];
            var phones = new byte[64];

            staging.StageUpload(VulkanBufferSlice.CreateForTest(0, 128), codes);
            staging.StageUpload(VulkanBufferSlice.CreateForTest(256, 1024), bert);
            staging.StageUpload(VulkanBufferSlice.CreateForTest(2048, 64), phones);

            // No barriers or copies emitted before FlushUploads.
            Assert.Empty(events);
            Assert.Equal(0, staging.UploadBarrierCount);
            Assert.Equal(0, staging.UploadCopyCount);

            staging.FlushUploads(null);

            Assert.Equal(2, staging.UploadBarrierCount);
            Assert.Equal(3, staging.UploadCopyCount);
            Assert.Equal(new ulong[] { 128, 1024, 64 }, copies);
            Assert.Equal(new[]
            {
                "B:Host->Transfer",
                "C:128",
                "C:1024",
                "C:64",
                "B:Transfer->ComputeShader",
            }, events);

            Assert.Equal(VkAccessFlags.HostWrite, barriers[0].SrcAccess);
            Assert.Equal(VkAccessFlags.TransferRead, barriers[0].DstAccess);
            Assert.Equal(VkAccessFlags.TransferWrite, barriers[1].SrcAccess);
            Assert.Equal(VkAccessFlags.ShaderRead, barriers[1].DstAccess);
        }

        [Fact]
        public void BeginUploads_EncodeFlowDecodeFourUploads_CoalescesIntoTwoBarriersAndFourCopies()
        {
            var events = new List<string>();

            using var staging = new VulkanStaging(
                (srcStage, _, dstStage, _) => events.Add($"B:{srcStage}->{dstStage}"),
                (_, _, _, _, size) => events.Add($"C:{size}"));

            staging.Begin(reserveUploadBytes: 8192);
            staging.BeginUploads();

            // Simulate VulkanSovits.EncodeFlowDecode staging 4 inputs: codes, text, ge, svEmb
            staging.Upload(null!, VulkanBufferSlice.CreateForTest(0, 256), new byte[256]);
            staging.Upload(null!, VulkanBufferSlice.CreateForTest(256, 512), new byte[512]);
            staging.Upload(null!, VulkanBufferSlice.CreateForTest(1024, 1024), new byte[1024]);
            staging.Upload(null!, VulkanBufferSlice.CreateForTest(2048, 2048), new byte[2048]);

            Assert.Empty(events);

            staging.FlushUploads(null);

            Assert.Equal(2, staging.UploadBarrierCount);
            Assert.Equal(4, staging.UploadCopyCount);
            Assert.Equal(new[]
            {
                "B:Host->Transfer",
                "C:256",
                "C:512",
                "C:1024",
                "C:2048",
                "B:Transfer->ComputeShader",
            }, events);
        }

        [Fact]
        public void BeginDownloads_TwoDownloads_CoalescesIntoTwoBarriersAndTwoCopies()
        {
            var events = new List<string>();
            var barriers = new List<RecordedBarrier>();

            using var staging = new VulkanStaging(
                (srcStage, srcAccess, dstStage, dstAccess) =>
                {
                    barriers.Add(new RecordedBarrier(srcStage, srcAccess, dstStage, dstAccess));
                    events.Add($"B:{srcStage}->{dstStage}");
                },
                (_, _, _, _, size) => events.Add($"C:{size}"));

            staging.Begin(reserveDownloadBytes: 4096);
            staging.BeginDownloads();

            staging.Download(null, VulkanBufferSlice.CreateForTest(0, 512), 512);
            staging.Download(null, VulkanBufferSlice.CreateForTest(512, 1024), 1024);

            Assert.Empty(events);
            Assert.Equal(0, staging.DownloadBarrierCount);
            Assert.Equal(0, staging.DownloadCopyCount);

            staging.FlushDownloads(null);

            Assert.Equal(2, staging.DownloadBarrierCount);
            Assert.Equal(2, staging.DownloadCopyCount);
            Assert.Equal(new[]
            {
                "B:ComputeShader->Transfer",
                "C:512",
                "C:1024",
                "B:Transfer->Host",
            }, events);

            Assert.Equal(VkAccessFlags.ShaderWrite, barriers[0].SrcAccess);
            Assert.Equal(VkAccessFlags.TransferRead, barriers[0].DstAccess);
            Assert.Equal(VkAccessFlags.TransferWrite, barriers[1].SrcAccess);
            Assert.Equal(VkAccessFlags.HostRead, barriers[1].DstAccess);
        }

        [Fact]
        public void UnbatchedUpload_RemainsBackwardsCompatible()
        {
            using var staging = new VulkanStaging((_, _, _, _) => { }, (_, _, _, _, _) => { });
            staging.Begin(reserveUploadBytes: 4096);

            staging.Upload(null!, VulkanBufferSlice.CreateForTest(0, 64), new byte[64]);
            staging.Upload(null!, VulkanBufferSlice.CreateForTest(64, 64), new byte[64]);
            staging.Upload(null!, VulkanBufferSlice.CreateForTest(128, 64), new byte[64]);

            // Legacy unbatched mode emits 2 barriers per Upload call.
            Assert.Equal(6, staging.UploadBarrierCount);
            Assert.Equal(3, staging.UploadCopyCount);
        }

        [SkippableFact]
        public void RealDevice_BatchedUploadAndDownload_RoundTripsWithCoalescedBarriers()
        {
            VulkanRuntime? runtime = null;
            try
            {
                bool validation = Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION") == "1";
                runtime = VulkanRuntime.Create(validation: validation, allowSoftwareDevice: true);
            }
            catch (Exception ex)
            {
                Skip.If(true, $"Vulkan device unavailable: {ex.Message}");
                return;
            }

            using (runtime)
            {
                var ctx = runtime.Context;
                using var staging = new VulkanStaging(ctx);
                using var devA = ctx.CreateBuffer(256, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
                using var devB = ctx.CreateBuffer(512, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);
                using var devC = ctx.CreateBuffer(128, VkBufferUsageFlags.StorageBuffer, VkMemoryPropertyFlags.DeviceLocal);

                var srcA = new float[64];
                var srcB = new float[128];
                var srcC = new float[32];
                for (int i = 0; i < srcA.Length; i++) srcA[i] = i * 1.25f - 10f;
                for (int i = 0; i < srcB.Length; i++) srcB[i] = -i * 0.5f + 3f;
                for (int i = 0; i < srcC.Length; i++) srcC[i] = i * 3.0f;

                // Stage all 3 uploads outside the scheduler/device lock.
                staging.Begin(reserveUploadBytes: 2048, reserveDownloadBytes: 2048);
                staging.StageUpload(new VulkanBufferSlice(devA, 0, 256), MemoryMarshal.AsBytes(srcA.AsSpan()));
                staging.StageUpload(new VulkanBufferSlice(devB, 0, 512), MemoryMarshal.AsBytes(srcB.AsSpan()));
                staging.StageUpload(new VulkanBufferSlice(devC, 0, 128), MemoryMarshal.AsBytes(srcC.AsSpan()));

                using (runtime.Scheduler.Acquire(AstraTTS.Inference.BatchPriority.High))
                {
                    lock (ctx.SyncRoot)
                    {
                        var rec = new VulkanGraphRecorder(runtime.Context, runtime.Ops);
                        rec.Begin();
                        staging.FlushUploads(rec);

                        staging.BeginDownloads();
                        staging.Download(rec, new VulkanBufferSlice(devA, 0, 256), 256);
                        staging.Download(rec, new VulkanBufferSlice(devB, 0, 512), 512);
                        staging.Download(rec, new VulkanBufferSlice(devC, 0, 128), 128);
                        staging.FlushDownloads(rec);

                        rec.EndAndWait();
                    }
                }

                // Read back outside the scheduler/device lock.
                var outA = new float[64];
                var outB = new float[128];
                var outC = new float[32];
                staging.ReadDownload(MemoryMarshal.AsBytes(outA.AsSpan()), 0);
                staging.ReadDownload(MemoryMarshal.AsBytes(outB.AsSpan()), 1);
                staging.ReadDownload(MemoryMarshal.AsBytes(outC.AsSpan()), 2);

                Assert.Equal(srcA, outA);
                Assert.Equal(srcB, outB);
                Assert.Equal(srcC, outC);
                Assert.Equal(2, staging.UploadBarrierCount);
                Assert.Equal(3, staging.UploadCopyCount);
                Assert.Equal(2, staging.DownloadBarrierCount);
                Assert.Equal(3, staging.DownloadCopyCount);
            }
        }
    }
}

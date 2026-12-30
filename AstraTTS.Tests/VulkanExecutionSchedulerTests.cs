using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Core.Core;
using AstraTTS.Inference;
using AstraTTS.Vulkan;
using Xunit;

namespace AstraTTS.Tests
{
    public class VulkanExecutionSchedulerTests
    {
        private static void WaitUntil(Func<bool> predicate, int timeoutMs = 5000)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            while (!predicate())
            {
                if (sw.ElapsedMilliseconds > timeoutMs)
                    throw new TimeoutException($"Condition not met within {timeoutMs}ms.");
                Thread.Sleep(2);
            }
        }

        private static VulkanRuntime CreateTestRuntime(int deviceIndex, bool validation) =>
            VulkanRuntime.CreateForTest(new VulkanDeviceInfo
            {
                DeviceIndex = deviceIndex,
                Name = $"TestGPU-{deviceIndex}-val:{validation}",
                SubgroupSize = 32,
            });

        [Fact]
        public async Task CrossPoolPriorityOrdering_HighPreemptsQueuedNormalAcrossSharedRuntimeRegistry()
        {
            using var registry = new SharedVulkanRuntimeRegistry(CreateTestRuntime);
            using var poolALease = registry.Acquire(0, validation: false);
            using var poolBLease = registry.Acquire(0, validation: false);

            Assert.Same(poolALease.Runtime, poolBLease.Runtime);
            var scheduler = poolALease.Runtime.Scheduler;

            var executionOrder = new List<string>();
            var orderGate = new object();

            // Pool B holds the shared device with a Normal request.
            var holder = poolBLease.Runtime.Scheduler.Acquire(BatchPriority.Normal);
            Assert.True(scheduler.IsBusy);

            // Pool B enqueues another Normal request first.
            var normalTask = Task.Run(() =>
            {
                using var lease = poolBLease.Runtime.Scheduler.Acquire(BatchPriority.Normal);
                lock (orderGate) executionOrder.Add("PoolB-Normal");
            });
            WaitUntil(() => scheduler.NormalQueueDepth == 1);

            // Pool A then enqueues a High-priority streaming request.
            var highTask = Task.Run(() =>
            {
                using var lease = poolALease.Runtime.Scheduler.Acquire(BatchPriority.High);
                lock (orderGate) executionOrder.Add("PoolA-High");
            });
            WaitUntil(() => scheduler.HighQueueDepth == 1);

            // Release the initial holder: High must run before the earlier Normal waiter.
            holder.Dispose();
            await Task.WhenAll(normalTask, highTask);

            Assert.Equal(new[] { "PoolA-High", "PoolB-Normal" }, executionOrder);
            Assert.False(scheduler.IsBusy);
            Assert.Equal(0, scheduler.QueuedWaiters);
        }

        [Fact]
        public async Task StarvationPrevention_InterleavesNormalAfterMaxConsecutiveHigh()
        {
            using var scheduler = new VulkanExecutionScheduler(maxConsecutiveHigh: 2);
            var executionOrder = new List<string>();

            var holder = scheduler.Acquire(BatchPriority.Normal);

            // Queue 1 Normal waiter and 3 High waiters while device is busy.
            var n1Task = scheduler.AcquireAsync(BatchPriority.Normal);
            var h1Task = scheduler.AcquireAsync(BatchPriority.High);
            var h2Task = scheduler.AcquireAsync(BatchPriority.High);
            var h3Task = scheduler.AcquireAsync(BatchPriority.High);

            WaitUntil(() => scheduler.NormalQueueDepth == 1 && scheduler.HighQueueDepth == 3);

            // Release initial holder -> H1 should be granted (consecutiveHigh = 1).
            holder.Dispose();
            var h1 = await h1Task.WaitAsync(TimeSpan.FromSeconds(5));
            executionOrder.Add("H1");

            // Release H1 -> H2 should be granted (consecutiveHigh = 2 == MaxConsecutiveHigh).
            h1.Dispose();
            var h2 = await h2Task.WaitAsync(TimeSpan.FromSeconds(5));
            executionOrder.Add("H2");

            // Release H2 -> N1 must be granted to prevent starvation (resets consecutiveHigh = 0).
            h2.Dispose();
            var n1 = await n1Task.WaitAsync(TimeSpan.FromSeconds(5));
            executionOrder.Add("N1");

            // Release N1 -> H3 is granted.
            n1.Dispose();
            var h3 = await h3Task.WaitAsync(TimeSpan.FromSeconds(5));
            executionOrder.Add("H3");
            h3.Dispose();

            Assert.Equal(new[] { "H1", "H2", "N1", "H3" }, executionOrder);

            var telemetry = scheduler.GetTelemetrySnapshot();
            Assert.False(telemetry.IsBusy);
            Assert.Equal(2, telemetry.MaxConsecutiveHigh);
            Assert.Equal(3, telemetry.TotalHighAcquisitions);
            Assert.Equal(2, telemetry.TotalNormalAcquisitions); // holder + N1
            Assert.Equal(0, telemetry.TotalCancelledWaiters);
        }

        [Fact]
        public async Task SamePriorityWaiters_AreGrantedInFifoOrder()
        {
            using var scheduler = new VulkanExecutionScheduler();
            var holder = scheduler.Acquire(BatchPriority.Normal);

            var t1 = scheduler.AcquireAsync(BatchPriority.Normal);
            var t2 = scheduler.AcquireAsync(BatchPriority.Normal);
            var t3 = scheduler.AcquireAsync(BatchPriority.Normal);
            WaitUntil(() => scheduler.NormalQueueDepth == 3);

            var order = new List<int>();
            holder.Dispose();

            var l1 = await t1.WaitAsync(TimeSpan.FromSeconds(5));
            order.Add(1);
            l1.Dispose();

            var l2 = await t2.WaitAsync(TimeSpan.FromSeconds(5));
            order.Add(2);
            l2.Dispose();

            var l3 = await t3.WaitAsync(TimeSpan.FromSeconds(5));
            order.Add(3);
            l3.Dispose();

            Assert.Equal(new[] { 1, 2, 3 }, order);
        }

        [Fact]
        public async Task CancellationWhileWaiting_RemovesSyncAndAsyncWaitersBeforeGpuExecution()
        {
            using var scheduler = new VulkanExecutionScheduler();
            var holder = scheduler.Acquire(BatchPriority.Normal);

            // Pre-cancelled tokens fail immediately without entering queue.
            using var preCancelled = new CancellationTokenSource();
            preCancelled.Cancel();
            Assert.Throws<OperationCanceledException>(() => scheduler.Acquire(BatchPriority.High, preCancelled.Token));
            await Assert.ThrowsAsync<TaskCanceledException>(() => scheduler.AcquireAsync(BatchPriority.Normal, preCancelled.Token));
            Assert.Equal(0, scheduler.QueuedWaiters);

            // Sync waiter cancelled while queued.
            using var syncCts = new CancellationTokenSource();
            bool syncEnteredGpu = false;
            var syncWaiterTask = Task.Run(() =>
            {
                using var lease = scheduler.Acquire(BatchPriority.Normal, syncCts.Token);
                syncEnteredGpu = true;
            });
            WaitUntil(() => scheduler.NormalQueueDepth == 1);

            // Async waiter cancelled while queued.
            using var asyncCts = new CancellationTokenSource();
            var asyncWaiterTask = scheduler.AcquireAsync(BatchPriority.High, asyncCts.Token);
            WaitUntil(() => scheduler.HighQueueDepth == 1);

            // Survivor queued behind both.
            var survivorTask = scheduler.AcquireAsync(BatchPriority.Normal);
            WaitUntil(() => scheduler.NormalQueueDepth == 2);

            syncCts.Cancel();
            asyncCts.Cancel();

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => syncWaiterTask.WaitAsync(TimeSpan.FromSeconds(5)));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => asyncWaiterTask.WaitAsync(TimeSpan.FromSeconds(5)));

            Assert.False(syncEnteredGpu);
            WaitUntil(() => scheduler.HighQueueDepth == 0 && scheduler.NormalQueueDepth == 1);

            holder.Dispose();
            using var survivor = await survivorTask.WaitAsync(TimeSpan.FromSeconds(5));

            var telemetry = scheduler.GetTelemetrySnapshot();
            Assert.Equal(2, telemetry.TotalCancelledWaiters);
            Assert.Equal(2, telemetry.TotalNormalAcquisitions); // holder + survivor
            Assert.Equal(0, telemetry.TotalHighAcquisitions);
        }

        [Fact]
        public async Task SafeDisposal_WakesQueuedWaitersWhenRuntimeIsReleased()
        {
            var registry = new SharedVulkanRuntimeRegistry(CreateTestRuntime);
            var runtimeLease = registry.Acquire(0, validation: false);
            var scheduler = runtimeLease.Runtime.Scheduler;

            var holder = scheduler.Acquire(BatchPriority.Normal);

            var syncWaiter = Task.Run(() =>
            {
                using var _ = scheduler.Acquire(BatchPriority.Normal);
            });
            var asyncWaiter = scheduler.AcquireAsync(BatchPriority.High);

            WaitUntil(() => scheduler.NormalQueueDepth == 1 && scheduler.HighQueueDepth == 1);

            // Disposing the runtime lease releases the final ref and disposes VulkanRuntime + Scheduler.
            runtimeLease.Dispose();
            registry.Dispose();

            await Assert.ThrowsAsync<ObjectDisposedException>(() => syncWaiter.WaitAsync(TimeSpan.FromSeconds(5)));
            await Assert.ThrowsAsync<ObjectDisposedException>(() => asyncWaiter.WaitAsync(TimeSpan.FromSeconds(5)));

            // Releasing the original holder after disposal must be a safe no-op.
            holder.Dispose();

            Assert.Throws<ObjectDisposedException>(() => scheduler.Acquire(BatchPriority.Normal));
            await Assert.ThrowsAsync<ObjectDisposedException>(() => scheduler.AcquireAsync(BatchPriority.High));
        }

        [Fact]
        public async Task Telemetry_TracksQueueWaitTimesAndLaneCounts()
        {
            using var scheduler = new VulkanExecutionScheduler();
            var holder = scheduler.Acquire(BatchPriority.Normal);

            var highTask = scheduler.AcquireAsync(BatchPriority.High);
            var normalTask = scheduler.AcquireAsync(BatchPriority.Normal);
            WaitUntil(() => scheduler.HighQueueDepth == 1 && scheduler.NormalQueueDepth == 1);

            var busySnap = scheduler.GetTelemetrySnapshot();
            Assert.True(busySnap.IsBusy);
            Assert.Equal(1, busySnap.HighQueueDepth);
            Assert.Equal(1, busySnap.NormalQueueDepth);
            Assert.Equal(2, busySnap.QueuedWaiters);

            // Hold briefly so queued wait time is measurably > 0.
            await Task.Delay(15);
            holder.Dispose();

            using (var highLease = await highTask.WaitAsync(TimeSpan.FromSeconds(5)))
            {
                await Task.Delay(5);
            }
            using (var normalLease = await normalTask.WaitAsync(TimeSpan.FromSeconds(5)))
            {
            }

            var finalSnap = scheduler.GetTelemetrySnapshot();
            Assert.False(finalSnap.IsBusy);
            Assert.Equal(0, finalSnap.QueuedWaiters);
            Assert.Equal(1, finalSnap.TotalHighAcquisitions);
            Assert.Equal(2, finalSnap.TotalNormalAcquisitions);
            Assert.True(finalSnap.HighQueueWaitMs > 0);
            Assert.True(finalSnap.NormalQueueWaitMs > 0);
            Assert.True(finalSnap.TotalQueueWaitMs >= finalSnap.HighQueueWaitMs + finalSnap.NormalQueueWaitMs - 0.01);
            Assert.True(finalSnap.MaxQueueWaitMs >= finalSnap.HighQueueWaitMs - 0.01);
        }

        private static VulkanRuntime TryCreateRuntime()
        {
            bool validation = string.Equals(Environment.GetEnvironmentVariable("ASTRATTS_VK_VALIDATION"), "1", StringComparison.Ordinal);
            try
            {
                return VulkanRuntime.Create(0, validation);
            }
            catch (Exception ex)
            {
                Skip.If(true, "Vulkan runtime unavailable: " + ex.Message);
                throw;
            }
        }

        [SkippableFact]
        public async Task UtilityGpuPaths_RouteThroughSchedulerAtNormalPriority_AndDoNotInvertHighWaiters()
        {
            using var runtime = TryCreateRuntime();
            var scheduler = runtime.Scheduler;
            var ctx = runtime.Context;

            async Task AssertScheduledNormalUtility(string label, Action utilityOp)
            {
                var order = new List<string>();
                var gate = new object();

                long normalBefore = scheduler.GetTelemetrySnapshot().TotalNormalAcquisitions;
                var holder = scheduler.Acquire(BatchPriority.Normal);

                var utilTask = Task.Run(() =>
                {
                    utilityOp();
                    lock (gate) order.Add($"Util:{label}");
                });

                WaitUntil(() => scheduler.NormalQueueDepth == 1);

                var highTask = Task.Run(() =>
                {
                    using var highLease = scheduler.Acquire(BatchPriority.High);
                    lock (gate) order.Add($"High:{label}");
                });

                WaitUntil(() => scheduler.HighQueueDepth == 1);

                holder.Dispose();
                await Task.WhenAll(utilTask, highTask).WaitAsync(TimeSpan.FromSeconds(10));

                Assert.Equal(new[] { $"High:{label}", $"Util:{label}" }, order);
                Assert.True(scheduler.GetTelemetrySnapshot().TotalNormalAcquisitions >= normalBefore + 2,
                    $"{label} must acquire the scheduler at Normal priority.");
            }

            // Helper for creating device-local storage buffers.
            VulkanBuffer CreateStorage(ulong sizeBytes) => ctx.CreateBuffer(
                sizeBytes,
                Vortice.Vulkan.VkBufferUsageFlags.StorageBuffer | Vortice.Vulkan.VkBufferUsageFlags.TransferSrc | Vortice.Vulkan.VkBufferUsageFlags.TransferDst,
                Vortice.Vulkan.VkMemoryPropertyFlags.DeviceLocal);

            // 1. VulkanBuffer.Upload & VulkanBuffer.Download
            var srcData = new float[] { 1.25f, -2.5f, 3.75f, 4.5f };
            var dstData = new float[srcData.Length];
            var srcBytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(srcData.AsSpan()).ToArray();
            var dstBytes = new byte[srcBytes.Length];
            using var buf = CreateStorage((ulong)srcBytes.Length);

            await AssertScheduledNormalUtility("BufferUpload", () => buf.Upload(srcBytes));
            await AssertScheduledNormalUtility("BufferDownload", () => buf.Download(dstBytes));
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(dstBytes).CopyTo(dstData);
            Assert.Equal(srcData, dstData);

            // 2. VulkanArena.EnsureCapacity (preserve-on-grow copy)
            using var arena = new VulkanArena(ctx, "test-grow", preserveOnGrow: true, initialCapacity: 256);
            var slice = arena.Allocate(16);
            arena.Upload(slice, srcBytes);
            ulong growTarget = arena.Capacity + (1UL << 20);
            await AssertScheduledNormalUtility("ArenaGrowCopy", () => arena.EnsureCapacity(growTarget));

            var arenaReadbackBytes = new byte[srcBytes.Length];
            arena.Buffer!.Download(arenaReadbackBytes, slice.Offset);
            var arenaReadback = new float[srcData.Length];
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(arenaReadbackBytes).CopyTo(arenaReadback);
            Assert.Equal(srcData, arenaReadback);

            // 3. VulkanArenaUploadBatch.Flush
            using var batchArena = new VulkanArena(ctx, "test-batch", preserveOnGrow: true, initialCapacity: 256);
            using var batch = new VulkanArenaUploadBatch(batchArena, stagingCapacityBytes: 4096);
            var batchSlice = batch.Stage(srcBytes);
            await AssertScheduledNormalUtility("ArenaUploadBatchFlush", () => batch.Flush());

            var batchReadbackBytes = new byte[srcBytes.Length];
            batchArena.Buffer!.Download(batchReadbackBytes, batchSlice.Offset);
            var batchReadback = new float[srcData.Length];
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(batchReadbackBytes).CopyTo(batchReadback);
            Assert.Equal(srcData, batchReadback);

            // 4. VulkanOperatorLibrary.Dispatch (via Axpy)
            using var vecA = CreateStorage(16);
            using var vecB = CreateStorage(16);
            using var vecOut = CreateStorage(16);
            vecA.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(new float[] { 1f, 2f, 3f, 4f }.AsSpan()));
            vecB.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(new float[] { 10f, 20f, 30f, 40f }.AsSpan()));
            await AssertScheduledNormalUtility("OperatorDispatch", () =>
                runtime.Ops.Axpy(new VulkanBufferSlice(vecA, 0, 16), new VulkanBufferSlice(vecB, 0, 16), new VulkanBufferSlice(vecOut, 0, 16), count: 4, alpha: 1f));

            var addOutBytes = new byte[16];
            vecOut.Download(addOutBytes);
            var addOut = new float[4];
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(addOutBytes).CopyTo(addOut);
            Assert.Equal(new float[] { 11f, 22f, 33f, 44f }, addOut);
        }
    }
}

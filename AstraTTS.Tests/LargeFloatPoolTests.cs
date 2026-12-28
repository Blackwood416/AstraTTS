using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AstraTTS.Inference;
using Xunit;

namespace AstraTTS.Tests
{
    public class LargeFloatPoolTests
    {
        [Theory]
        [InlineData(LargeFloatPool.SharedMaxArrayLength + 1)]
        [InlineData(2 * 1024 * 1024)]
        [InlineData(4 * 1024 * 1024)]
        [InlineData(LargeFloatPool.MaxArrayLength)]
        public void LargeRentals_AboveSharedThreshold_AreReused(int requestedLength)
        {
            var first = LargeFloatPool.Rent(requestedLength);
            Assert.True(first.Length >= requestedLength);
            Assert.True(first.Length > LargeFloatPool.SharedMaxArrayLength);

            first[0] = 42.5f;
            LargeFloatPool.Return(first);

            var second = LargeFloatPool.Rent(requestedLength);
            try
            {
                Assert.Same(first, second);
                Assert.Equal(42.5f, second[0]);
            }
            finally
            {
                LargeFloatPool.Return(second);
            }
        }

        [Theory]
        [InlineData(16)]
        [InlineData(65536)]
        [InlineData(LargeFloatPool.SharedMaxArrayLength)]
        public void SmallAndBoundaryRentals_DelegateToSharedArrayPool(int requestedLength)
        {
            // Return via LargeFloatPool then immediately Rent on the same thread from ArrayPool<float>.Shared:
            // SharedArrayPool stores returned buffers in the current thread's TLS slot.
            var fromLargeHelper = LargeFloatPool.Rent(requestedLength);
            Assert.True(fromLargeHelper.Length >= requestedLength);
            Assert.True(fromLargeHelper.Length <= LargeFloatPool.SharedMaxArrayLength);

            LargeFloatPool.Return(fromLargeHelper);
            var fromShared = ArrayPool<float>.Shared.Rent(requestedLength);
            try
            {
                Assert.Same(fromLargeHelper, fromShared);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(fromShared);
            }

            // And verify the reverse direction: Rent from Shared, Return to Shared, Rent from LargeFloatPool.
            var sharedFirst = ArrayPool<float>.Shared.Rent(requestedLength);
            ArrayPool<float>.Shared.Return(sharedFirst);
            var helperSecond = LargeFloatPool.Rent(requestedLength);
            try
            {
                Assert.Same(sharedFirst, helperSecond);
            }
            finally
            {
                LargeFloatPool.Return(helperSecond);
            }
        }

        [Fact]
        public void OversizedRentals_AboveMaxArrayLength_FallbackUnpooledAndDropOnReturn()
        {
            int oversized = LargeFloatPool.MaxArrayLength + 1;
            var first = LargeFloatPool.Rent(oversized);
            Assert.True(first.Length >= oversized);

            // Returning an oversized array must not throw and must not retain it in the pool.
            LargeFloatPool.Return(first);

            var second = LargeFloatPool.Rent(oversized);
            try
            {
                Assert.True(second.Length >= oversized);
                Assert.NotSame(first, second);
            }
            finally
            {
                LargeFloatPool.Return(second);
            }
        }

        [Fact]
        public void BucketRetention_EnforcesMaxArraysPerBucketBound()
        {
            const int requestedLength = LargeFloatPool.SharedMaxArrayLength + 123; // 2M bucket
            const int expectedBucketLength = 2 * 1024 * 1024;
            int rentCount = LargeFloatPool.MaxArraysPerBucket + 4;

            // Hold aside any larger-bucket spillover arrays so we isolate the 2M bucket cleanly.
            var spillover = new List<float[]>();
            var firstBatch = new List<float[]>(rentCount);
            var secondBatch = new List<float[]>(rentCount);
            try
            {
                while (firstBatch.Count < rentCount)
                {
                    var arr = LargeFloatPool.Rent(requestedLength);
                    if (arr.Length == expectedBucketLength)
                        firstBatch.Add(arr);
                    else
                        spillover.Add(arr);
                }

                var returnedSet = new HashSet<float[]>(firstBatch, ReferenceEqualityComparer.Instance);
                Assert.Equal(rentCount, returnedSet.Count);

                foreach (var arr in firstBatch)
                    LargeFloatPool.Return(arr);
                firstBatch.Clear();

                int reused = 0;
                for (int i = 0; i < rentCount; i++)
                {
                    var arr = LargeFloatPool.Rent(requestedLength);
                    secondBatch.Add(arr);
                    Assert.Equal(expectedBucketLength, arr.Length);
                    if (returnedSet.Contains(arr))
                        reused++;
                }

                Assert.Equal(LargeFloatPool.MaxArraysPerBucket, reused);
            }
            finally
            {
                foreach (var arr in firstBatch)
                    LargeFloatPool.Return(arr);
                foreach (var arr in secondBatch)
                    LargeFloatPool.Return(arr);
                foreach (var arr in spillover)
                    LargeFloatPool.Return(arr);
            }
        }

        [Fact]
        public async Task ConcurrentRentReturn_MaintainsThreadSafetyAndBucketBound()
        {
            const int requestedLength = 2 * 1024 * 1024 + 1; // 4M bucket
            const int workerCount = 12;
            const int iterationsPerWorker = 16;

            var inFlight = new ConcurrentDictionary<float[], int>(ReferenceEqualityComparer.Instance);
            var allSeen = new ConcurrentDictionary<float[], byte>(ReferenceEqualityComparer.Instance);
            using var startGate = new ManualResetEventSlim(false);

            var tasks = Enumerable.Range(0, workerCount).Select(workerId => Task.Run(() =>
            {
                startGate.Wait();
                for (int iter = 0; iter < iterationsPerWorker; iter++)
                {
                    var buf = LargeFloatPool.Rent(requestedLength);
                    try
                    {
                        Assert.True(buf.Length >= requestedLength);
                        Assert.True(inFlight.TryAdd(buf, workerId), "Buffer was concurrently rented by two threads");
                        allSeen.TryAdd(buf, 0);
                        buf[0] = workerId;
                        buf[requestedLength - 1] = iter;
                        Thread.Yield();
                        Assert.Equal(workerId, buf[0]);
                        Assert.Equal(iter, buf[requestedLength - 1]);
                    }
                    finally
                    {
                        Assert.True(inFlight.TryRemove(buf, out _));
                        LargeFloatPool.Return(buf);
                    }
                }
            })).ToArray();

            startGate.Set();
            await Task.WhenAll(tasks);

            // Drain more than MaxArraysPerBucket from the same bucket and confirm that no single
            // bucket retained more than MaxArraysPerBucket buffers from the concurrent run.
            int probeCount = LargeFloatPool.MaxArraysPerBucket + 4;
            var probed = new float[probeCount][];
            var retainedByLength = new Dictionary<int, int>();
            int totalRetained = 0;
            try
            {
                for (int i = 0; i < probeCount; i++)
                {
                    probed[i] = LargeFloatPool.Rent(requestedLength);
                    if (allSeen.ContainsKey(probed[i]))
                    {
                        totalRetained++;
                        retainedByLength[probed[i].Length] = retainedByLength.GetValueOrDefault(probed[i].Length) + 1;
                    }
                }

                Assert.True(totalRetained >= 1, "Expected at least one buffer from the concurrent run to be retained");
                foreach (var (bucketLength, count) in retainedByLength)
                {
                    Assert.True(
                        count <= LargeFloatPool.MaxArraysPerBucket,
                        $"Bucket length {bucketLength} retained {count} buffers, exceeding bound {LargeFloatPool.MaxArraysPerBucket}");
                }
            }
            finally
            {
                for (int i = 0; i < probeCount; i++)
                    LargeFloatPool.Return(probed[i]);
            }
        }

        [Fact]
        public void EdgeCases_NullEmptyZeroAndNegative_BehaveSafely()
        {
            LargeFloatPool.Return(null);
            LargeFloatPool.Return(Array.Empty<float>());

            var zero = LargeFloatPool.Rent(0);
            Assert.Empty(zero);
            LargeFloatPool.Return(zero);

            Assert.Throws<ArgumentOutOfRangeException>(() => LargeFloatPool.Rent(-1));
        }

        [Fact]
        public void DecodeWorkspace_RecordsMinimumRentedCapacity_AndAvoidsUnnecessaryReRentals()
        {
            using var ws = new SafetensorsSovits.DecodeWorkspace();
            Assert.Equal(0, ws.Capacity);

            int initialNeeded = LargeFloatPool.SharedMaxArrayLength + 100; // rounds up to 2M bucket
            ws.Ensure(initialNeeded);

            int expectedMinLen = Math.Min(
                Math.Min(ws.BufIn.Length, ws.BufSum.Length),
                Math.Min(ws.BufX.Length, ws.BufH.Length));
            Assert.Equal(expectedMinLen, ws.Capacity);
            Assert.True(ws.Capacity > initialNeeded);

            var origIn = ws.BufIn;
            var origSum = ws.BufSum;
            var origX = ws.BufX;
            var origH = ws.BufH;

            // Growing within the rented bucket capacity must reuse existing arrays without re-renting.
            ws.Ensure(ws.Capacity);
            Assert.Same(origIn, ws.BufIn);
            Assert.Same(origSum, ws.BufSum);
            Assert.Same(origX, ws.BufX);
            Assert.Same(origH, ws.BufH);

            // Growing past Capacity must re-rent larger buffers and update Capacity.
            int largerNeeded = ws.Capacity + 1;
            ws.Ensure(largerNeeded);
            Assert.True(ws.Capacity >= largerNeeded);
            Assert.NotSame(origIn, ws.BufIn);
        }
    }
}

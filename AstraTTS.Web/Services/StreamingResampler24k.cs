using NAudio.Dsp;

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// Stateful chunked mono audio resampler targeting 24 kHz (OpenAI Audio API standard).
    /// Preserves WDL IIR filter and fractional interpolation state across chunk boundaries
    /// so streaming utterances have no clicks or discontinuities, and flushes trailing
    /// samples at end-of-stream.
    /// </summary>
    internal sealed class StreamingResampler24k
    {
        public const int TargetSampleRate = 24000;

        private readonly int _sourceRate;
        private readonly WdlResampler? _resampler;
        private long _totalInputSamples;
        private long _totalOutputSamples;
        private bool _flushed;

        public StreamingResampler24k(int sourceRate)
        {
            if (sourceRate <= 0)
                throw new ArgumentOutOfRangeException(nameof(sourceRate), "Sample rate must be positive.");

            _sourceRate = sourceRate;
            if (sourceRate != TargetSampleRate)
            {
                _resampler = new WdlResampler();
                _resampler.SetMode(interp: true, filtercnt: 2, sinc: false);
                _resampler.SetFilterParms();
                _resampler.SetFeedMode(true); // input-driven streaming mode
                _resampler.SetRates(sourceRate, TargetSampleRate);
            }
        }

        public int SourceRate => _sourceRate;

        /// <summary>
        /// Resamples a chunk of mono float32 samples to 24 kHz while preserving filter state.
        /// </summary>
        public float[] Process(ReadOnlySpan<float> input)
        {
            if (input.IsEmpty)
                return Array.Empty<float>();

            if (_resampler == null)
            {
                _totalInputSamples += input.Length;
                _totalOutputSamples += input.Length;
                return input.ToArray();
            }

            // In feed mode (SetFeedMode(true)), ResamplePrepare's first argument is the number of
            // input samples available and its return value is the same input frame count.
            int framesNeeded = _resampler.ResamplePrepare(input.Length, 1, out float[] inBuffer, out int inBufferOffset);
            int toCopy = Math.Min(framesNeeded, input.Length);
            input[..toCopy].CopyTo(inBuffer.AsSpan(inBufferOffset, toCopy));

            int maxOut = (int)Math.Ceiling(toCopy * (double)TargetSampleRate / _sourceRate) + 64;
            var outBuffer = new float[maxOut];
            int outCount = _resampler.ResampleOut(outBuffer, 0, toCopy, maxOut, 1);

            _totalInputSamples += toCopy;
            _totalOutputSamples += outCount;

            if (outCount == 0)
                return Array.Empty<float>();
            if (outCount == outBuffer.Length)
                return outBuffer;

            var trimmed = new float[outCount];
            Array.Copy(outBuffer, 0, trimmed, 0, outCount);
            return trimmed;
        }

        /// <summary>
        /// Flushes any trailing samples retained in the resampler's internal buffer at end-of-stream.
        /// </summary>
        public float[] Flush()
        {
            if (_flushed || _resampler == null || _totalInputSamples == 0)
            {
                _flushed = true;
                return Array.Empty<float>();
            }

            _flushed = true;

            long expectedTotalOut = (long)Math.Round(_totalInputSamples * (double)TargetSampleRate / _sourceRate);
            int remaining = (int)Math.Max(0, expectedTotalOut - _totalOutputSamples);
            if (remaining <= 0)
                return Array.Empty<float>();

            int padIn = (int)Math.Ceiling(remaining * (double)_sourceRate / TargetSampleRate) + 8;
            int framesNeeded = _resampler.ResamplePrepare(padIn, 1, out float[] inBuffer, out int inBufferOffset);
            Array.Clear(inBuffer, inBufferOffset, framesNeeded);

            var outBuffer = new float[remaining];
            int outCount = _resampler.ResampleOut(outBuffer, 0, framesNeeded, remaining, 1);
            _totalOutputSamples += outCount;

            if (outCount == 0)
                return Array.Empty<float>();
            if (outCount == outBuffer.Length)
                return outBuffer;

            var trimmed = new float[outCount];
            Array.Copy(outBuffer, 0, trimmed, 0, outCount);
            return trimmed;
        }
    }
}

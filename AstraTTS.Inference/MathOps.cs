using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace AstraTTS.Inference;

/// <summary>Element-wise math helpers shared by the native model implementations.</summary>
internal static class MathOps
{
    /// <summary>
    /// Error function, Abramowitz &amp; Stegun 7.1.26 (|error| &lt; 1.5e-7).
    /// .NET does not expose erf()/erfc() on Math/MathF.
    /// </summary>
    public static float Erf(float x)
    {
        float ax = MathF.Abs(x);
        float t = 1f / (1f + 0.3275911f * ax);
        float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float y = 1f - poly * MathF.Exp(-ax * ax);
        return x >= 0f ? y : -y;
    }

    /// <summary>Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).</summary>
    public static float Gelu(float x) => 0.5f * x * (1f + Erf(x * 0.7071067811865476f));

    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    public static bool HasAvx2Fma => Avx2.IsSupported && Fma.IsSupported;

    /// <summary>AVX2 exp approximation (6th-order range-reduced polynomial, rel err ~1e-7).</summary>
    public static Vector256<float> Exp256(Vector256<float> x)
    {
        var log2e = Vector256.Create(1.4426950408889634f);
        var ln2 = Vector256.Create(0.6931471805599453f);
        var n = Avx.RoundToNearestInteger(x * log2e);
        var r = x - n * ln2;
        var p = Vector256.Create(1f / 720f);
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1f / 120f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1f / 24f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1f / 6f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(0.5f));
        p = Fma.MultiplyAdd(p, r, Vector256<float>.One);
        p = Fma.MultiplyAdd(p, r, Vector256<float>.One);
        var ni = Avx.ConvertToVector256Int32(n);
        ni = Avx2.Max(ni, Vector256.Create(-126));
        ni = Avx2.Min(ni, Vector256.Create(127));
        ni = Avx2.Add(ni, Vector256.Create(127));
        var scale = Avx2.ShiftLeftLogical(ni.AsUInt32(), 23).AsSingle();
        return p * scale;
    }

    public static Vector256<float> Tanh256(Vector256<float> x)
    {
        var signBits = Avx2.And(x.AsUInt32(), Vector256.Create(0x80000000u));
        var ax = Avx2.And(x.AsUInt32(), Vector256.Create(0x7fffffffu)).AsSingle();
        var e = Exp256(Vector256.Create(-2f) * ax);
        var t = (Vector256<float>.One - e) / (Vector256<float>.One + e);
        return Avx2.Or(signBits, t.AsUInt32()).AsSingle();
    }

    public static Vector256<float> Sigmoid256(Vector256<float> x)
    {
        var e = Exp256(-x);
        return Vector256<float>.One / (Vector256<float>.One + e);
    }
}

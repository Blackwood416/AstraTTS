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

    /// <summary>
    /// AVX2 exp approximation (6th-order range-reduced polynomial, rel err ~1e-7).
    /// Clamps inputs safely so masked values (e.g. -3.4e38f in BERT) flush to 0 instead of
    /// overflowing x * log2e to -Infinity and producing NaN.
    /// </summary>
    public static Vector256<float> Exp256(Vector256<float> x)
    {
        var minArg = Vector256.Create(-87.33654475f);
        var maxArg = Vector256.Create(88.37626266f);
        var zeroMask = Avx.CompareGreaterThan(x, Vector256.Create(-88.0f));
        var xc = Avx.Min(Avx.Max(x, minArg), maxArg);

        var log2e = Vector256.Create(1.4426950408889634f);
        var ln2 = Vector256.Create(0.6931471805599453f);
        var n = Avx.RoundToNearestInteger(xc * log2e);
        var r = xc - n * ln2;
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
        return Avx.And(p * scale, zeroMask);
    }

    /// <summary>
    /// Faster AVX2 exp for non-positive inputs (x &lt;= 0, e.g. softmax after max subtraction).
    /// Skips the upper-bound clamps since exp(x) is guaranteed in [0, 1].
    /// </summary>
    public static Vector256<float> Exp256Neg(Vector256<float> x)
    {
        var zeroMask = Avx.CompareGreaterThan(x, Vector256.Create(-87.33654475f));
        var xc = Avx.Max(x, Vector256.Create(-87.33654475f));
        var n = Avx.RoundToNearestInteger(xc * Vector256.Create(1.4426950408889634f));
        var r = Fma.MultiplyAdd(n, Vector256.Create(-0.6931471805599453f), xc);
        var p = Vector256.Create(1f / 720f);
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1f / 120f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1f / 24f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1f / 6f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(0.5f));
        p = Fma.MultiplyAdd(p, r, Vector256<float>.One);
        p = Fma.MultiplyAdd(p, r, Vector256<float>.One);
        var ni = Avx2.Add(Avx.ConvertToVector256Int32(n), Vector256.Create(127));
        var scale = Avx2.ShiftLeftLogical(ni.AsUInt32(), 23).AsSingle();
        return Avx.And(p * scale, zeroMask);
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

    /// <summary>AVX2 Abramowitz &amp; Stegun 7.1.26 erf approximation (|error| &lt; 1.5e-7).</summary>
    public static Vector256<float> Erf256(Vector256<float> x)
    {
        var signBits = Avx2.And(x.AsUInt32(), Vector256.Create(0x80000000u));
        var ax = Avx2.And(x.AsUInt32(), Vector256.Create(0x7fffffffu)).AsSingle();
        var t = Vector256<float>.One / Fma.MultiplyAdd(Vector256.Create(0.3275911f), ax, Vector256<float>.One);
        var poly = Fma.MultiplyAdd(Vector256.Create(1.061405429f), t, Vector256.Create(-1.453152027f));
        poly = Fma.MultiplyAdd(poly, t, Vector256.Create(1.421413741f));
        poly = Fma.MultiplyAdd(poly, t, Vector256.Create(-0.284496736f));
        poly = Fma.MultiplyAdd(poly, t, Vector256.Create(0.254829592f));
        poly *= t;
        var y = Vector256<float>.One - poly * Exp256(-(ax * ax));
        return Avx2.Or(signBits, y.AsUInt32()).AsSingle();
    }

    /// <summary>AVX2 exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).</summary>
    public static Vector256<float> Gelu256(Vector256<float> x)
    {
        var erf = Erf256(x * Vector256.Create(0.7071067811865476f));
        return Vector256.Create(0.5f) * x * (Vector256<float>.One + erf);
    }
}

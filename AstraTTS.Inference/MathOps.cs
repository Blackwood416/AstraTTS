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
}

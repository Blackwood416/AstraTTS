namespace AstraTTS.Inference;

/// <summary>
/// Scheduling priority for coalescing inference batchers (<see cref="IV5CfmStep"/> and <see cref="IGptStep"/>).
/// </summary>
public enum BatchPriority
{
    /// <summary>Default priority for non-streaming synthesis and background batch work.</summary>
    Normal = 0,

    /// <summary>Elevated priority for interactive streaming requests to protect TTFT.</summary>
    High = 1,
}

namespace AstraTTS.Vulkan;

/// <summary>
/// Exposes device-local weight and workspace VRAM accounting and workspace trimming
/// for Vulkan model backends.
/// </summary>
public interface IVulkanMemoryTracked
{
    /// <summary>Allocated device-local bytes held by persistent model weights.</summary>
    long DeviceWeightBytes { get; }

    /// <summary>Allocated device-local bytes held by transient inference workspaces and caches.</summary>
    long DeviceWorkspaceBytes { get; }

    /// <summary>
    /// Trims transient device-local workspace arenas down to <paramref name="targetCapacityBytes"/>
    /// (0 releases workspace backing buffers completely). Persistent weight arenas are untouched.
    /// Returns true if any workspace buffer was shrunk or released.
    /// </summary>
    bool TrimWorkspace(ulong targetCapacityBytes = 0);

    /// <summary>
    /// Non-blocking variant of <see cref="TrimWorkspace"/> for background idle trimming.
    /// Immediately returns false if the model or Vulkan device context is currently busy.
    /// </summary>
    bool TryTrimWorkspace(ulong targetCapacityBytes = 0) => TrimWorkspace(targetCapacityBytes);
}

using System.Runtime.InteropServices;
using Vortice.Vulkan;
using VorticeVk = Vortice.Vulkan.Vulkan;

namespace AstraTTS.Vulkan;

/// <summary>
/// Cross-platform Vulkan loader discovery. Windows ships vulkan-1.dll; Linux uses libvulkan.so.1;
/// macOS uses MoltenVK's libvulkan.1.dylib (Homebrew or a bundled loader). Loader failures are
/// reported as an unavailable Vulkan runtime so CPU native backends keep working.
/// </summary>
internal static unsafe class VulkanLoader
{
    public const string PortabilityEnumerationExtension = "VK_KHR_portability_enumeration";

    public static string[] CandidateLoaders()
        => CandidateLoaders(OperatingSystem.IsWindows(), OperatingSystem.IsMacOS());

    internal static string[] CandidateLoaders(bool isWindows, bool isMacOS)
    {
        if (isWindows)
            return new[] { "vulkan-1.dll" };
        if (isMacOS)
            return new[]
            {
                "libvulkan.1.dylib",
                "libvulkan.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib",
                "/opt/homebrew/lib/libvulkan.dylib",
                "/usr/local/lib/libvulkan.1.dylib",
                "/usr/local/lib/libvulkan.dylib",
            };
        return new[] { "libvulkan.so.1", "libvulkan.so" };
    }

    public static bool TryInitialize(out string loader, out VkResult result)
        => TryInitialize(CandidateLoaders(), VorticeVk.vkInitialize, out loader, out result);

    internal static bool TryInitialize(
        IReadOnlyList<string> candidates,
        Func<string, VkResult> initializeFn,
        out string loader,
        out VkResult result)
    {
        result = VkResult.ErrorInitializationFailed;
        foreach (var candidate in candidates)
        {
            try
            {
                var r = initializeFn(candidate);
                if (r == VkResult.Success)
                {
                    loader = candidate;
                    result = r;
                    return true;
                }
                result = r;
            }
            catch
            {
                // Try the next candidate (e.g. Homebrew path on macOS).
            }
        }
        loader = candidates.Count > 0 ? candidates[0] : "";
        return false;
    }

    public static VkVersion QueryLoaderVersion()
    {
        uint raw = 0;
        try
        {
            if (VorticeVk.vkEnumerateInstanceVersion(&raw) == VkResult.Success && raw != 0)
                return new VkVersion(raw);
        }
        catch
        {
            // Vulkan 1.0 loader has no vkEnumerateInstanceVersion.
        }
        return new VkVersion(1, 0, 0);
    }

    public static VkVersion ClampApplicationApiVersion(VkVersion loaderVersion)
    {
        var max = new VkVersion(1, 3, 0);
        return loaderVersion >= max ? max : loaderVersion;
    }

    public static VkVersion MinVersion(VkVersion a, VkVersion b) => a <= b ? a : b;

    public static bool HasInstanceExtension(string name)
    {
        try
        {
            if (VorticeVk.vkEnumerateInstanceExtensionProperties(out uint count) != VkResult.Success || count == 0)
                return false;
            var props = new VkExtensionProperties[count];
            if (VorticeVk.vkEnumerateInstanceExtensionProperties(props.AsSpan()) != VkResult.Success)
                return false;
            foreach (var prop in props)
            {
                string extName = Marshal.PtrToStringUTF8((IntPtr)prop.extensionName) ?? "";
                if (string.Equals(extName, name, StringComparison.Ordinal))
                    return true;
            }
        }
        catch
        {
            // Extension enumeration is best-effort.
        }
        return false;
    }
}

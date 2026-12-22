using System.Reflection;

namespace AstraTTS.Vulkan;

/// <summary>
/// Loads precompiled SPIR-V shaders embedded in AstraTTS.Vulkan. During shader development
/// ASTRATTS_VK_SHADER_DIR can point at a directory of loose .spv files to override embedded ones.
/// </summary>
public static class VulkanShaderLibrary
{
    public const string ResourcePrefix = "AstraTTS.Vulkan.Shaders.";

    public static byte[] Load(string name)
    {
        if (!name.EndsWith(".spv", StringComparison.OrdinalIgnoreCase))
            name += ".spv";

        string? dir = Environment.GetEnvironmentVariable("ASTRATTS_VK_SHADER_DIR");
        if (!string.IsNullOrWhiteSpace(dir))
        {
            string candidate = Path.Combine(dir, name);
            if (File.Exists(candidate))
                return File.ReadAllBytes(candidate);
        }

        var asm = typeof(VulkanShaderLibrary).Assembly;
        string resource = ResourcePrefix + name;
        using Stream? stream = asm.GetManifestResourceStream(resource);
        if (stream == null)
            throw new VulkanException($"Embedded shader not found: {resource}");
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        return ms.ToArray();
    }

    public static string[] ListEmbedded()
    {
        var asm = typeof(VulkanShaderLibrary).Assembly;
        return asm.GetManifestResourceNames()
            .Where(n => n.StartsWith(ResourcePrefix, StringComparison.Ordinal))
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToArray();
    }
}

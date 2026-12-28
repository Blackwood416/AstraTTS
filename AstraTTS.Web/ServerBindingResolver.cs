namespace AstraTTS.Web;

/// <summary>
/// Resolves Kestrel binding URLs from <c>ASTRATTS_PORT</c> while preserving
/// explicit <c>--urls</c> CLI arguments and <c>ASPNETCORE_URLS</c> precedence.
/// </summary>
public static class ServerBindingResolver
{
    public const string PortEnvVar = "ASTRATTS_PORT";
    public const string AspNetCoreUrlsEnvVar = "ASPNETCORE_URLS";

    public static string? ResolveFallbackUrl(string[] args)
    {
        return ResolveFallbackUrl(
            args,
            Environment.GetEnvironmentVariable(AspNetCoreUrlsEnvVar),
            Environment.GetEnvironmentVariable(PortEnvVar));
    }

    public static string? ResolveFallbackUrl(string[] args, string? aspNetCoreUrls, string? astraTtsPort)
    {
        if (HasExplicitUrlsArg(args))
            return null;

        if (!string.IsNullOrWhiteSpace(aspNetCoreUrls))
            return null;

        if (string.IsNullOrWhiteSpace(astraTtsPort))
            return null;

        if (int.TryParse(astraTtsPort.Trim(), out int port) && port is >= 1 and <= 65535)
            return $"http://127.0.0.1:{port}";

        return null;
    }

    public static bool HasExplicitUrlsArg(string[]? args)
    {
        if (args == null || args.Length == 0)
            return false;

        for (int i = 0; i < args.Length; i++)
        {
            var arg = args[i];
            if (string.IsNullOrEmpty(arg))
                continue;

            if (arg.Equals("--urls", StringComparison.OrdinalIgnoreCase))
            {
                if (i + 1 < args.Length && !string.IsNullOrWhiteSpace(args[i + 1]))
                    return true;
                continue;
            }

            if (arg.StartsWith("--urls=", StringComparison.OrdinalIgnoreCase))
            {
                var value = arg["--urls=".Length..];
                if (!string.IsNullOrWhiteSpace(value))
                    return true;
            }
        }

        return false;
    }
}

namespace AstraTTS.Web.Services
{
    /// <summary>
    /// 解析模型转换器与校验脚本所在的 <c>tools/converter</c> 目录：
    /// 优先查找 <c>&lt;ResourcesDir&gt;/../tools/converter</c>（兼容本地源码目录与便携整合包布局），
    /// 若不存在则回退到应用程序根目录下的 <c>&lt;BaseDirectory&gt;/tools/converter</c>（如 Docker 镜像中的 <c>/app/tools/converter</c>）。
    /// </summary>
    public static class ConverterDirectoryResolver
    {
        /// <summary>
        /// 解析 <c>tools/converter</c> 目录的绝对路径。
        /// 当两处目录均不存在时返回确定的回退路径（优先返回兄弟目录路径，以便状态接口报告预期位置）。
        /// </summary>
        public static string Resolve(string resourcesDir, string? baseDirectory = null)
        {
            string? siblingDir = null;
            if (!string.IsNullOrWhiteSpace(resourcesDir))
            {
                siblingDir = Path.GetFullPath(Path.Combine(resourcesDir, "..", "tools", "converter"));
                if (Directory.Exists(siblingDir))
                    return siblingDir;
            }

            var appBaseDir = string.IsNullOrWhiteSpace(baseDirectory)
                ? AppDomain.CurrentDomain.BaseDirectory
                : baseDirectory;
            var appDir = Path.GetFullPath(Path.Combine(appBaseDir, "tools", "converter"));
            if (Directory.Exists(appDir))
                return appDir;

            return siblingDir ?? appDir;
        }
    }
}

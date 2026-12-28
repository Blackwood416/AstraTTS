namespace AstraTTS.Web.Tests
{
    /// <summary>
    /// Serializes test classes that mutate process-wide static state
    /// (ModelCatalogService.SharedCache, TTSConfig.LoadedPath, converter caches/locks,
    /// or process environment variables).
    /// </summary>
    [CollectionDefinition(nameof(WebSharedStateCollection), DisableParallelization = true)]
    public class WebSharedStateCollection { }
}

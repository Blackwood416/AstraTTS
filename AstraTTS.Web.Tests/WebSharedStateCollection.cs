namespace AstraTTS.Web.Tests
{
    /// <summary>
    /// Serializes test classes that mutate or assert on process-wide static state
    /// (<see cref="AstraTTS.Web.Services.ModelCatalogService.SharedCache"/>,
    /// <see cref="AstraTTS.Web.Controllers.TtsController"/> converter dependency cache and run locks,
    /// <see cref="AstraTTS.Core.Config.TTSConfig.LoadedPath"/>, and config environment variables).
    /// </summary>
    [CollectionDefinition(nameof(WebSharedStateCollection), DisableParallelization = true)]
    public class WebSharedStateCollection { }
}

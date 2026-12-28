using AstraTTS.Web.Services;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

namespace AstraTTS.Web.Configuration
{
    public static class ShutdownExtensions
    {
        public static ShutdownOptions ResolveShutdownOptions(IConfiguration configuration)
        {
            var options = new ShutdownOptions();
            configuration.GetSection(ShutdownOptions.SectionName).Bind(options);
            return options.Normalize();
        }

        public static IServiceCollection AddAstraGracefulShutdown(
            this IServiceCollection services,
            IConfiguration configuration)
        {
            var shutdownOptions = ResolveShutdownOptions(configuration);
            services.AddSingleton(shutdownOptions);
            services.Configure<HostOptions>(options =>
            {
                options.ShutdownTimeout = shutdownOptions.HostShutdownTimeout;
            });
            services.AddSingleton<ShutdownCoordinator>();
            return services;
        }
    }
}

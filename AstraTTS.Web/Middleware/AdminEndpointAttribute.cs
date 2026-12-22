using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.Filters;

namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// 标记需要管理端点保护的 MVC 动作。使用授权过滤器，在模型绑定前执行，
    /// 保证无效请求体也不会绕过 EnableAdminEndpoints / AdminApiKey 检查。
    /// </summary>
    [AttributeUsage(AttributeTargets.Class | AttributeTargets.Method, AllowMultiple = false, Inherited = true)]
    public sealed class AdminEndpointAttribute : Attribute, IAuthorizationFilter
    {
        public void OnAuthorization(AuthorizationFilterContext context)
        {
            var guard = context.HttpContext.RequestServices.GetRequiredService<AdminEndpointGuard>();
            var failure = guard.Authorize(context.HttpContext);
            if (failure is not { } denied) return;

            if (denied.StatusCode == StatusCodes.Status401Unauthorized)
            {
                context.HttpContext.Response.Headers.WWWAuthenticate = "Bearer";
            }

            context.Result = new ObjectResult(new
            {
                success = false,
                error = denied.Message,
                message = denied.Message
            })
            {
                StatusCode = denied.StatusCode
            };
        }
    }
}

using System.Text.Json;
using Microsoft.AspNetCore.Mvc;
using Microsoft.AspNetCore.Mvc.ModelBinding;
using Microsoft.AspNetCore.WebUtilities;

namespace AstraTTS.Web.Middleware
{
    /// <summary>
    /// 统一的 OpenAI Audio API 错误响应构造与路由判定辅助类。
    /// 保证 /v1/* 端点在模型绑定、限流、鉴权、控制器和异常中间件中输出一致的 OpenAI 错误结构。
    /// </summary>
    public static class OpenAIErrorResponses
    {
        public const string InvalidRequestError = "invalid_request_error";
        public const string RateLimitError = "rate_limit_error";
        public const string ServerError = "server_error";
        public const string GenericServerErrorMessage = "An internal server error occurred.";

        private static readonly PathString OpenAIRoutePrefix = new("/v1");

        public static bool IsOpenAIRoute(HttpContext context) =>
            context != null && IsOpenAIRoute(context.Request.Path);

        public static bool IsOpenAIRoute(PathString path) =>
            path.StartsWithSegments(OpenAIRoutePrefix, StringComparison.OrdinalIgnoreCase);

        public static string ResolveErrorType(int statusCode) => statusCode switch
        {
            StatusCodes.Status429TooManyRequests => RateLimitError,
            >= 400 and < 500 => InvalidRequestError,
            _ => ServerError
        };

        public static object CreatePayload(
            string message,
            string type,
            string? param = null,
            string? code = null)
        {
            return new
            {
                error = new
                {
                    message,
                    type,
                    param,
                    code
                }
            };
        }

        public static ObjectResult CreateResult(
            int statusCode,
            string message,
            string type,
            string? param = null,
            string? code = null)
        {
            return new ObjectResult(CreatePayload(message, type, param, code))
            {
                StatusCode = statusCode
            };
        }

        public static async Task WriteAsync(
            HttpContext context,
            int statusCode,
            string message,
            string type,
            string? param = null,
            string? code = null,
            CancellationToken cancellationToken = default)
        {
            context.Response.StatusCode = statusCode;
            context.Response.ContentType = "application/json";

            var json = JsonSerializer.Serialize(CreatePayload(message, type, param, code));
            await context.Response.WriteAsync(json, cancellationToken);
        }

        public static ObjectResult CreateInvalidModelStateResult(ActionContext context)
        {
            var (param, message) = ExtractValidationFailure(context.ModelState);
            return CreateResult(
                StatusCodes.Status400BadRequest,
                message,
                InvalidRequestError,
                param);
        }

        public static string ResolveStatusCodeMessage(int statusCode, HttpRequest? request = null)
        {
            return statusCode switch
            {
                StatusCodes.Status404NotFound => request != null && request.Path.HasValue
                    ? $"The requested endpoint '{request.Path.Value}' was not found."
                    : "The requested resource was not found.",
                StatusCodes.Status405MethodNotAllowed => request != null && request.Path.HasValue
                    ? $"Method '{request.Method}' is not allowed for '{request.Path.Value}'."
                    : "Method not allowed.",
                StatusCodes.Status415UnsupportedMediaType => "Unsupported media type. Expected 'application/json'.",
                _ => ReasonPhrases.GetReasonPhrase(statusCode) is { Length: > 0 } phrase
                    ? phrase
                    : "Request failed."
            };
        }

        public static ObjectResult CreateStatusCodeResult(int statusCode, HttpRequest? request = null)
        {
            return CreateResult(
                statusCode,
                ResolveStatusCodeMessage(statusCode, request),
                ResolveErrorType(statusCode));
        }

        public static Task WriteStatusCodeAsync(
            HttpContext context,
            int statusCode,
            CancellationToken cancellationToken = default)
        {
            return WriteAsync(
                context,
                statusCode,
                ResolveStatusCodeMessage(statusCode, context.Request),
                ResolveErrorType(statusCode),
                cancellationToken: cancellationToken);
        }

        private static (string? Param, string Message) ExtractValidationFailure(ModelStateDictionary modelState)
        {
            KeyValuePair<string, ModelStateEntry>? fallback = null;

            foreach (var entry in modelState)
            {
                if (entry.Value == null || entry.Value.Errors.Count == 0)
                    continue;

                fallback ??= entry;
                string? normalizedParam = NormalizeParamName(entry.Key);
                if (normalizedParam != null)
                {
                    return (normalizedParam, ExtractErrorMessage(entry.Value));
                }
            }

            if (fallback.HasValue)
            {
                return (null, ExtractErrorMessage(fallback.Value.Value));
            }

            return (null, "Invalid request body.");
        }

        private static string? NormalizeParamName(string? key)
        {
            if (string.IsNullOrWhiteSpace(key))
                return null;

            string trimmed = key.Trim();
            if (trimmed.StartsWith("$.", StringComparison.Ordinal))
                trimmed = trimmed[2..];

            if (trimmed.Length == 0
                || string.Equals(trimmed, "$", StringComparison.Ordinal)
                || string.Equals(trimmed, "request", StringComparison.OrdinalIgnoreCase))
            {
                return null;
            }

            return trimmed;
        }

        private static string ExtractErrorMessage(ModelStateEntry entry)
        {
            foreach (var error in entry.Errors)
            {
                if (!string.IsNullOrWhiteSpace(error.ErrorMessage))
                    return error.ErrorMessage;
                if (!string.IsNullOrWhiteSpace(error.Exception?.Message))
                    return error.Exception.Message;
            }

            return "Invalid request body.";
        }
    }
}

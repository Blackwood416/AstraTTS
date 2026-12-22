using System.Buffers.Binary;
using System.IO.MemoryMappedFiles;
using System.Text.Json;

namespace AstraTTS.Inference;

internal sealed record SafeTensor(string Name, int[] Shape, float[] Data, sbyte[]? Int8 = null);

internal static class SafeTensorFile
{
    public static Dictionary<string, SafeTensor> LoadV5Vocoder(string path) =>
        Load(path, "astratts-v5-vocoder-inference-v1", "vocoder_48k");

    public static Dictionary<string, SafeTensor> LoadVqEncoder(string path) =>
        Load(path, "astratts-vq-encoder-inference-v1", "vq_encoder");

    public static Dictionary<string, SafeTensor> LoadV5Frontend(string path) =>
        Load(path, "astratts-v5-frontend-inference-v1", "v5_frontend");

    public static Dictionary<string, SafeTensor> LoadV5CfmCondition(string path) =>
        Load(path, "astratts-cfm-cond-inference-v1", "cfm_cond");

    public static Dictionary<string, SafeTensor> LoadV5CfmStep(string path) =>
        Load(path, "astratts-cfm-step-inference-v1", "cfm_step");

    public static Dictionary<string, SafeTensor> LoadSslEncoder(string path) =>
        Load(path, "astratts-ssl-inference-v1", "ssl");

    public static Dictionary<string, SafeTensor> LoadBertEncoder(string path) =>
        Load(path, "astratts-bert-inference-v1", "bert");

    public static Dictionary<string, SafeTensor> LoadGptEncoder(string path) =>
        Load(path, "astratts-gpt-encoder-inference-v1", "gpt_encoder");

    public static Dictionary<string, SafeTensor> LoadGptStep(string path) =>
        Load(path, "astratts-gpt-step-inference-v1", "gpt_step");

    public static Dictionary<string, SafeTensor> LoadGptStepF32(string path) =>
        Load(path, "astratts-gpt-step-f32-inference-v1", "gpt_step");

    public static Dictionary<string, SafeTensor> LoadV5Encp(string path) =>
        Load(path, "astratts-v5-encp-inference-v1", "v5_encp");

    public static Dictionary<string, SafeTensor> LoadSovits(string path) =>
        Load(path, "astratts-sovits-v2-inference-v1", "sovits");

    public static string ReadSchema(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> lengthBytes = stackalloc byte[8];
        stream.ReadExactly(lengthBytes);
        ulong headerLength = BinaryPrimitives.ReadUInt64LittleEndian(lengthBytes);
        if (headerLength == 0 || headerLength > 64 * 1024 * 1024 || headerLength > (ulong)(stream.Length - 8))
            throw new InvalidDataException($"Invalid safetensors header length {headerLength}");
        byte[] headerBytes = new byte[checked((int)headerLength)];
        stream.ReadExactly(headerBytes);
        using var json = JsonDocument.Parse(headerBytes);
        if (!json.RootElement.TryGetProperty("__metadata__", out var metadata) ||
            !metadata.TryGetProperty("schema", out var schema))
            return "";
        return schema.GetString() ?? "";
    }

    public static Dictionary<string, SafeTensor> Load(string path, string expectedSchema, string expectedComponent)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> lengthBytes = stackalloc byte[8];
        stream.ReadExactly(lengthBytes);
        ulong headerLength = BinaryPrimitives.ReadUInt64LittleEndian(lengthBytes);
        if (headerLength == 0 || headerLength > 64 * 1024 * 1024 || headerLength > (ulong)(stream.Length - 8))
            throw new InvalidDataException($"Invalid safetensors header length {headerLength}");

        byte[] headerBytes = new byte[checked((int)headerLength)];
        stream.ReadExactly(headerBytes);
        using var json = JsonDocument.Parse(headerBytes);
        if (!json.RootElement.TryGetProperty("__metadata__", out var metadata) ||
            metadata.GetProperty("schema").GetString() != expectedSchema ||
            metadata.GetProperty("component").GetString() != expectedComponent)
            throw new InvalidDataException($"Safetensors metadata does not identify an AstraTTS {expectedComponent} bundle");
        long dataStart = checked(8L + (long)headerLength);
        var tensors = new Dictionary<string, SafeTensor>(StringComparer.Ordinal);

        using var mapping = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var view = mapping.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        foreach (var property in json.RootElement.EnumerateObject())
        {
            if (property.NameEquals("__metadata__")) continue;
            var item = property.Value;
            string dtype = item.GetProperty("dtype").GetString()!;
            if (dtype != "F32" && dtype != "I8")
                throw new NotSupportedException($"{property.Name}: expected F32 or I8, got {dtype}");
            int[] shape = item.GetProperty("shape").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            long[] offsets = item.GetProperty("data_offsets").EnumerateArray().Select(x => x.GetInt64()).ToArray();
            if (offsets.Length != 2 || offsets[0] < 0 || offsets[1] < offsets[0])
                throw new InvalidDataException($"{property.Name}: invalid data_offsets");

            long count = 1;
            foreach (int dim in shape)
            {
                if (dim < 0) throw new InvalidDataException($"{property.Name}: negative dimension");
                count = checked(count * dim);
            }
            int elementBytes = dtype == "F32" ? sizeof(float) : sizeof(sbyte);
            long byteCount = checked(count * elementBytes);
            if (offsets[1] - offsets[0] != byteCount || dataStart + offsets[1] > stream.Length || byteCount > int.MaxValue)
                throw new InvalidDataException($"{property.Name}: tensor byte count does not match shape");

            byte[] bytes = new byte[checked((int)byteCount)];
            int read = view.ReadArray(dataStart + offsets[0], bytes, 0, bytes.Length);
            if (read != bytes.Length) throw new EndOfStreamException($"Short tensor read: {property.Name}");
            if (dtype == "F32")
            {
                var values = new float[checked((int)count)];
                Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
                tensors.Add(property.Name, new SafeTensor(property.Name, shape, values));
            }
            else
            {
                var values = new sbyte[checked((int)count)];
                Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
                tensors.Add(property.Name, new SafeTensor(property.Name, shape, Array.Empty<float>(), values));
            }
        }

        if (tensors.Count == 0) throw new InvalidDataException("safetensors file has no tensors");
        return tensors;
    }
}

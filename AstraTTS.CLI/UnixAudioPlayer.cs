using System.Diagnostics;
using System.Runtime.InteropServices;
using AstraTTS.Core.Utils;

namespace AstraTTS.CLI
{
    /// <summary>
    /// Unix (Linux/macOS) 环境下的音频播放器，通过管道 (Pipe) 调用系统播放器。
    /// macOS 下若未安装 ffplay/sox，则降级使用 afplay 缓存写文件方案。
    /// </summary>
    internal sealed class UnixAudioPlayer : IDisposable
    {
        private Process? _process;
        private Stream? _stdin;
        private string _command = "aplay";
        private string _commandName = "aplay";
        private string? _arguments;
        private bool _isStarted;

        private readonly bool _isMac;
        private readonly string? _pathEnv;
        private readonly Func<string, bool> _fileExists;
        private readonly Action<string, string> _runAfplay;
        private readonly string? _tempDirectory;

        // afplay 降级模式：将 PCM 累积写入临时 WAV，结束后播放一次
        private MemoryStream? _pcmBuffer;
        private int _sampleRate;
        private readonly object _bufLock = new();
        private string? _tempWavPath;

        public string Command => _command;
        public string CommandName => _commandName;
        public string? Arguments => _arguments;
        public string? TempWavPath => _tempWavPath;
        public bool UsesAfplayFallback => _commandName == "afplay";

        public UnixAudioPlayer()
            : this(
                isMacOS: RuntimeInformation.IsOSPlatform(OSPlatform.OSX),
                pathEnv: Environment.GetEnvironmentVariable("PATH"),
                fileExists: File.Exists,
                runAfplay: null,
                tempDirectory: null)
        {
        }

        internal UnixAudioPlayer(
            bool isMacOS,
            string? pathEnv,
            Func<string, bool>? fileExists = null,
            Action<string, string>? runAfplay = null,
            string? tempDirectory = null)
        {
            _isMac = isMacOS;
            _pathEnv = pathEnv;
            _fileExists = fileExists ?? File.Exists;
            _runAfplay = runAfplay ?? RunAfplayProcess;
            _tempDirectory = tempDirectory;
        }

        public void Init(int sampleRate)
        {
            _sampleRate = sampleRate;

            // 探测播放器（优先选择支持 stdin 的）。macOS .app 从 Finder 启动时 PATH 很精简，
            // ExecutableLookup 会额外检查 Homebrew 与系统目录。
            var candidates = new List<(string Name, string? Path)>
            {
                ("ffplay", FindExecutable("ffplay")),
                ("play", FindExecutable("play")),
            };
            if (!_isMac)
            {
                candidates.Add(("pw-play", FindExecutable("pw-play")));
                candidates.Add(("paplay", FindExecutable("paplay")));
                candidates.Add(("aplay", FindExecutable("aplay")));
            }
            else
            {
                candidates.Add(("afplay", FindExecutable("afplay")));
            }

            var chosen = candidates.FirstOrDefault(c => c.Path != null);
            if (chosen.Path == null)
            {
                _commandName = _isMac ? "afplay" : "aplay";
                _command = _commandName;
            }
            else
            {
                _commandName = chosen.Name;
                _command = chosen.Path;
            }

            // afplay 不支持 stdin，使用文件回退模式
            if (_commandName == "afplay")
            {
                _pcmBuffer = new MemoryStream();
                string tempDir = _tempDirectory ?? Path.GetTempPath();
                _tempWavPath = Path.Combine(tempDir, $"astratts_stream_{Guid.NewGuid():N}.wav");
                _arguments = null;
                return;
            }

            _arguments = BuildPlayerArguments(_commandName, sampleRate);

            try
            {
                _process = new Process
                {
                    StartInfo = new ProcessStartInfo
                    {
                        FileName = _command,
                        Arguments = _arguments,
                        RedirectStandardInput = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    }
                };
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[UnixAudio] 无法初始化播放进程 ({_command}): {ex.Message}");
            }
        }

        internal static string BuildPlayerArguments(string commandName, int sampleRate) => commandName switch
        {
            "ffplay" => $"-f s16le -ar {sampleRate} -ac 1 -nodisp -autoexit -loglevel quiet -i pipe:0",
            "play" => $"-q -t raw -r {sampleRate} -e signed -b 16 -c 1 -",
            "pw-play" => $"--format=s16 --rate={sampleRate} --channels=1 -",
            "paplay" => $"--format=s16le --rate={sampleRate} --channels=1 --raw",
            "aplay" => $"-q -f S16_LE -r {sampleRate} -c 1",
            _ => ""
        };

        private string? FindExecutable(string cmd)
        {
            return ExecutableLookup.Find(
                cmd,
                _pathEnv,
                isWindows: false,
                isMacOS: _isMac,
                extraSearchDirectories: ExecutableLookup.UnixSystemDirectories,
                fileExists: _fileExists,
                appendExeOnWindows: false);
        }

        public void Play()
        {
            if (_isStarted) return;
            if (_commandName == "afplay")
            {
                // 文件回退模式：在 WaitForFinish 时统一播放
                _isStarted = true;
                return;
            }
            try
            {
                _process?.Start();
                _stdin = _process?.StandardInput.BaseStream;
                _isStarted = true;
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[UnixAudio] 启动播放失败: {ex.Message}");
            }
        }

        public void AddSamples(byte[] buffer, int offset, int count)
        {
            if (_commandName == "afplay")
            {
                lock (_bufLock) { _pcmBuffer?.Write(buffer, offset, count); }
                return;
            }
            try
            {
                _stdin?.Write(buffer, offset, count);
                _stdin?.Flush();
            }
            catch { /* 进程可能已退出 */ }
        }

        public void WaitForFinish()
        {
            if (_commandName == "afplay")
            {
                // 写入完整 WAV 文件后用 afplay 阻塞播放
                try
                {
                    if (_pcmBuffer == null || _tempWavPath == null) return;
                    byte[] pcm;
                    lock (_bufLock) { pcm = _pcmBuffer.ToArray(); }
                    WriteWavFile(_tempWavPath, pcm, _sampleRate);
                    _runAfplay(_command, _tempWavPath);
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[UnixAudio] afplay 播放失败: {ex.Message}");
                }
                return;
            }
            _stdin?.Close();
            _process?.WaitForExit(5000);
        }

        private static void RunAfplayProcess(string command, string tempWavPath)
        {
            var p = Process.Start(new ProcessStartInfo
            {
                FileName = command,
                Arguments = $"\"{tempWavPath}\"",
                UseShellExecute = false,
                CreateNoWindow = true
            });
            p?.WaitForExit();
        }

        internal static void WriteWavFile(string path, byte[] pcm, int sampleRate)
        {
            using var fs = File.Create(path);
            using var bw = new BinaryWriter(fs);
            int byteRate = sampleRate * 2; // 16-bit mono
            bw.Write(System.Text.Encoding.ASCII.GetBytes("RIFF"));
            bw.Write(36 + pcm.Length);
            bw.Write(System.Text.Encoding.ASCII.GetBytes("WAVE"));
            bw.Write(System.Text.Encoding.ASCII.GetBytes("fmt "));
            bw.Write(16);
            bw.Write((short)1);
            bw.Write((short)1);
            bw.Write(sampleRate);
            bw.Write(byteRate);
            bw.Write((short)2);
            bw.Write((short)16);
            bw.Write(System.Text.Encoding.ASCII.GetBytes("data"));
            bw.Write(pcm.Length);
            bw.Write(pcm);
        }

        public void Stop()
        {
            try
            {
                if (_process != null && !_process.HasExited) _process.Kill();
            }
            catch { }
        }

        public void Dispose()
        {
            Stop();
            _process?.Dispose();
            _pcmBuffer?.Dispose();
            if (_tempWavPath != null && File.Exists(_tempWavPath))
            {
                try { File.Delete(_tempWavPath); } catch { }
            }
        }
    }
}

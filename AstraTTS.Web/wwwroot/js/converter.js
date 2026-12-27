// ============================================================
// AstraTTS WebUI — Converter Module
// 模型转换器、文件选择器
// ============================================================

const Converter = {
    fpCallback: null,
    fpPattern: null,
    fpCurrentDir: null,
    fpSelectedFile: null,

    status: null,
    deps: null,
    isRunning: false,
    activeController: null,
    cancelledByUser: false,

    escapeHtml(str) {
        return String(str ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    },

    appendLog(text, className = 'log-line') {
        const logEl = document.getElementById('converter-log');
        if (!logEl) return;
        const div = document.createElement('div');
        div.className = className;
        div.textContent = text == null ? '' : String(text);
        logEl.appendChild(div);
        logEl.scrollTop = logEl.scrollHeight;
    },

    init() {
        this.checkEnv();
        document.getElementById('conv-ckpt-browse').addEventListener('click', () => {
            this.openFilePicker('*.ckpt', (path) => document.getElementById('conv-ckpt').value = path);
        });
        document.getElementById('conv-pth-browse').addEventListener('click', () => {
            this.openFilePicker('*.pth', (path) => document.getElementById('conv-pth').value = path);
        });
        document.getElementById('conv-vocoder-browse').addEventListener('click', () => {
            this.openFilePicker('*.pth', (path) => document.getElementById('conv-vocoder').value = path);
        });
        document.getElementById('conv-format').addEventListener('change', () => this.onFormatChange());
        document.getElementById('conv-python').addEventListener('change', () => { this.deps = null; this.probeDeps(); });
        this.onFormatChange();
        document.getElementById('conv-start-btn').addEventListener('click', () => this.start());
        const cancelBtn = document.getElementById('conv-cancel-btn');
        if (cancelBtn) cancelBtn.addEventListener('click', () => this.cancel());
        const refreshBtn = document.getElementById('conv-env-refresh-btn');
        if (refreshBtn) {
            refreshBtn.addEventListener('click', () => {
                if (this.status) this.probeDeps(true);
                else this.checkEnv(true);
            });
        }

        document.getElementById('fp-confirm').addEventListener('click', () => {
            if (this.fpSelectedFile && this.fpCallback) this.fpCallback(this.fpSelectedFile);
            document.getElementById('file-picker-modal').style.display = 'none';
        });
        document.getElementById('file-picker-close').addEventListener('click', () => {
            document.getElementById('file-picker-modal').style.display = 'none';
        });
        document.getElementById('fp-up').addEventListener('click', () => {
             if (this.fpCurrentDir) {
                 const separator = this.fpCurrentDir.includes('\\') ? '\\' : '/';
                 const parent = this.fpCurrentDir.split(/[\/\\]/).slice(0, -1).join(separator) || separator;
                 this.browseDir(parent);
             }
        });
    },

    async checkEnv(refresh = false) {
        const el = document.getElementById('converter-env-status');
        if (!el) return;
        try {
            const r = await fetch('/api/tts/converter/status');
            if (!r.ok) throw new Error(`HTTP ${r.status}`);
            this.status = await r.json();
            this.renderEnvStatus();
            await this.probeDeps(refresh);
        } catch (e) {
            el.innerHTML = `<span style="color:#f59e0b">⚠ 环境检测请求失败: ${this.escapeHtml(e.message)}</span>`;
        }
    },

    renderEnvStatus() {
        const el = document.getElementById('converter-env-status');
        const s = this.status;
        if (!el || !s) return;

        const pythonPath = (this.deps && this.deps.pythonPath) ? this.deps.pythonPath : s.pythonPath;
        const lines = [];
        lines.push(`<div>Python: <code>${this.escapeHtml(pythonPath)}</code></div>`);
        lines.push(s.v1?.available
            ? '<span style="color:#22c55e">✓ V1 转换可用</span>'
            : `<span style="color:#ef4444">⚠ V1 转换不可用（v1_converter.py 或 templates/ 缺失）</span>`);
        lines.push(s.v2?.available
            ? '<span style="color:#22c55e">✓ V2 / v5 转换脚本就绪（ONNX + native safetensors）</span>'
            : `<span style="color:#ef4444">⚠ V2 / v5 转换不可用（v2_converter.py / native_safetensors.py 或 ${this.escapeHtml(s.v2?.templates)} 缺失）</span>`);

        if (this.deps && this.deps.modules) {
            const need = ['torch', 'onnx', 'onnxruntime', 'numpy', 'safetensors', 'transformers', 'librosa', 'soundfile', 'x_transformers'];
            const missing = need.filter(m => !this.deps.modules[m]);
            if (missing.length) {
                lines.push(`<span style="color:#f59e0b">⚠ v5 导出缺 Python 依赖: ${this.escapeHtml(missing.join(', '))}` +
                           `（需装到与上方同一个 Python 环境）</span>`);
            } else {
                lines.push('<span style="color:#22c55e">✓ v5 导出依赖完整</span>');
            }
        } else if (this.deps && this.deps.error) {
            lines.push(`<span style="color:#f59e0b">⚠ 依赖探测失败: ${this.escapeHtml(this.deps.error)}</span>`);
        }

        el.innerHTML = lines.join('<br/>');
    },

    async probeDeps(refresh = false) {
        const refreshBtn = document.getElementById('conv-env-refresh-btn');
        if (refreshBtn) refreshBtn.disabled = true;
        try {
            const params = new URLSearchParams();
            const py = document.getElementById('conv-python').value.trim();
            if (py) params.set('python', py);
            if (refresh) params.set('refresh', 'true');
            const qs = params.toString();
            const r = await fetch('/api/tts/converter/probe' + (qs ? '?' + qs : ''));
            let payload = null;
            try { payload = await r.json(); } catch { /* ignore JSON parse error */ }
            if (!r.ok) {
                const msg = (payload && (payload.error || payload.message)) || `HTTP ${r.status}`;
                this.deps = {
                    pythonPath: (payload && payload.pythonPath) || py || this.status?.pythonPath,
                    modules: null,
                    error: msg
                };
            } else {
                this.deps = payload;
            }
            this.renderEnvStatus();
        } catch (e) {
            const py = document.getElementById('conv-python')?.value.trim();
            this.deps = {
                pythonPath: py || this.status?.pythonPath,
                modules: null,
                error: (e && e.message) ? e.message : '探测请求失败'
            };
            this.renderEnvStatus();
        } finally {
            if (refreshBtn) refreshBtn.disabled = false;
        }
    },

    onFormatChange() {
        const v = document.getElementById('conv-format').value;
        const isV1 = v === 'v1';
        const isV5 = v === 'v5turbo' || v === 'v5dev';

        document.getElementById('conv-v1-options').style.display = isV1 ? '' : 'none';
        document.getElementById('conv-vocoder-field').style.display = isV5 ? '' : 'none';
        document.getElementById('conv-precision-field').style.display = isV5 ? '' : 'none';
        document.getElementById('conv-python-field').style.display = (isV5 || v === 'v2') ? '' : 'none';
        document.getElementById('conv-upstream-field').style.display = isV5 ? '' : 'none';
        document.getElementById('conv-ckpt-hint').textContent = isV5
            ? '（可选，留空则复用共享的 GPT 子图）'
            : '';
    },

    openFilePicker(pattern, callback) {
        this.fpCallback = callback;
        this.fpPattern = pattern;
        this.fpSelectedFile = null;
        document.getElementById('fp-selected').textContent = '';
        document.getElementById('fp-confirm').disabled = true;
        document.getElementById('file-picker-modal').style.display = 'flex';
        document.getElementById('file-picker-title').textContent = '选择 ' + pattern + ' 文件';
        this.browseDir(null);
    },

    async browseDir(path) {
        const list = document.getElementById('fp-list');
        const driveList = document.getElementById('fp-drives');
        list.innerHTML = '<div class="loading">读取中...</div>';
        
        try {
            const queryObj = {};
            if (path) queryObj.path = path;
            if (this.fpPattern) queryObj.pattern = this.fpPattern;
            const query = new URLSearchParams(queryObj).toString();
            
            const r = await fetch(`/api/tts/fs/browse${query ? '?' + query : ''}`);
            const data = await r.json();

            this.fpCurrentDir = data.current;
            document.getElementById('fp-current-path').textContent = data.current;

            // Drives
            if (data.drives) {
                driveList.innerHTML = data.drives.map(d => `<button class="text-btn drive-btn ${data.current.startsWith(d)?'active':''}" onclick="Converter.browseDir('${d.replace(/\\/g,'\\\\')}')">${d}</button>`).join('');
            }

            // Folders and Files
            list.innerHTML = '';
            (data.entries || []).forEach(e => {
                const item = document.createElement('div');
                item.className = 'fp-item ' + (e.isDir ? 'dir' : 'file');
                
                // 后端不直接提供 fullPath，在前端拼接
                const separator = data.current.includes('\\') ? '\\' : '/';
                const fullPath = data.current.replace(/[\/\\]$/, '') + separator + e.name;

                item.innerHTML = `
                    <span class="icon">${e.isDir ? '📁' : '📄'}</span>
                    <span class="name">${e.name}</span>
                    <span class="size">${e.isDir ? '' : (e.size / 1024 / 1024).toFixed(1) + ' MB'}</span>
                `;
                item.onclick = () => {
                    if (e.isDir) this.browseDir(fullPath);
                    else {
                        document.querySelectorAll('.fp-item').forEach(i => i.classList.remove('selected'));
                        item.classList.add('selected');
                        this.fpSelectedFile = fullPath;
                        document.getElementById('fp-selected').textContent = e.name;
                        document.getElementById('fp-confirm').disabled = false;
                    }
                };
                list.appendChild(item);
            });
        } catch (err) { console.error(err); list.innerHTML = '<div class="error">读取失败</div>'; }
    },

    cancel() {
        if (!this.isRunning || !this.activeController) return;
        this.cancelledByUser = true;
        const cancelBtn = document.getElementById('conv-cancel-btn');
        if (cancelBtn) cancelBtn.disabled = true;
        this.appendLog('正在取消转换任务...', 'log-warn');
        this.activeController.abort();
    },

    async start() {
        if (this.isRunning) return;

        const sel = document.getElementById('conv-format').value;
        const isV1 = sel === 'v1';
        const isV5 = sel === 'v5turbo' || sel === 'v5dev';
        const format = isV5 ? 'v5' : sel;

        const ckpt = document.getElementById('conv-ckpt').value;
        const pth = document.getElementById('conv-pth').value;
        const vocoder = document.getElementById('conv-vocoder').value;
        const avatarId = document.getElementById('conv-avatar-id').value.trim();

        if (!pth || !avatarId) return App.showToast('请选择 SoVITS 权重并填写音色 ID', 'error');
        if (!isV5 && !ckpt) return App.showToast('请选择 GPT 权重文件 (.ckpt)', 'error');
        if (isV5 && !vocoder) return App.showToast('v5 转换需要选择 48 kHz 声码器权重 (.pth)', 'error');

        const startBtn = document.getElementById('conv-start-btn');
        const cancelBtn = document.getElementById('conv-cancel-btn');
        const postActions = document.getElementById('converter-post-actions');
        const importHint = document.getElementById('import-hint');

        this.isRunning = true;
        this.cancelledByUser = false;
        App.state.lastConverterRefsDir = null;
        if (startBtn) startBtn.disabled = true;
        if (cancelBtn) {
            cancelBtn.style.display = 'inline-flex';
            cancelBtn.disabled = false;
        }

        document.getElementById('converter-log').textContent = '';
        document.getElementById('converter-timer').style.display = 'block';
        document.getElementById('conv-time-val').textContent = '00:00';
        if (postActions) postActions.style.display = 'none';
        if (importHint) importHint.style.display = 'none';

        const startTime = Date.now();
        const timerTask = setInterval(() => {
            const s = Math.floor((Date.now() - startTime) / 1000);
            document.getElementById('conv-time-val').textContent = `${Math.floor(s/60).toString().padStart(2,'0')}:${(s%60).toString().padStart(2,'0')}`;
        }, 1000);

        try {
            const query = new URLSearchParams({
                format: format,
                ckpt: ckpt || '',
                pth: pth,
                avatarId: avatarId
            });

            if (isV1) {
                query.set('simplify', document.getElementById('conv-simplify').checked);
                query.set('quantize', document.getElementById('conv-quantize').checked);
                query.set('clean', document.getElementById('conv-clean').checked);
            } else if (isV5) {
                query.set('vocoder', vocoder);
                query.set('modelVersion', sel);
                query.set('precision', document.getElementById('conv-precision').value);
                const up = document.getElementById('conv-upstream').value.trim();
                if (up) query.set('upstream', up);
            }

            const py = document.getElementById('conv-python').value.trim();
            if (!isV1 && py) query.set('python', py);

            const controller = new AbortController();
            this.activeController = controller;
            let verifiedSuccess = false;
            let sawError = false;

            const onSseEvent = (payload) => {
                try {
                    const msg = JSON.parse(payload);
                    const { type, data, status } = msg;

                    if (type === 'done') {
                        controller.abort();
                        clearInterval(timerTask);
                        const isSuccess = status === 'success' || (status === undefined && verifiedSuccess && !sawError);
                        if (isSuccess && verifiedSuccess && !sawError) {
                            if (postActions) postActions.style.display = 'flex';
                            if (importHint) importHint.style.display = 'block';
                        } else {
                            if (postActions) postActions.style.display = 'none';
                            if (importHint) importHint.style.display = 'none';
                        }
                        return;
                    }

                    if (type === 'info') {
                        this.appendLog(data, 'log-info');
                    } else if (type === 'log') {
                        this.appendLog(data, 'log-line');
                    } else if (type === 'warn') {
                        this.appendLog(data, 'log-warn');
                    } else if (type === 'error') {
                        sawError = true;
                        this.appendLog(data, 'log-error');
                        App.showToast('转换过程出错', 'error');
                    } else if (type === 'success') {
                        verifiedSuccess = true;
                        this.appendLog(data, 'log-success');
                        App.showToast('模型转换成功');
                    } else if (type === 'refs_dir') {
                        // 后端返回的是绝对路径，前端保持记录以便打开
                        App.state.lastConverterRefsDir = data;
                    }
                } catch (err) {
                    console.error('SSE Error:', err, payload);
                }
            };

            try {
                await App.fetchSse('/api/tts/converter/run?' + query.toString(), onSseEvent, { signal: controller.signal });
            } catch (err) {
                if (err && err.name === 'AbortError') {
                    if (this.cancelledByUser) {
                        this.appendLog('转换任务已取消。', 'log-warn');
                        App.showToast('转换已取消', 'info');
                    }
                } else {
                    throw err;
                }
            }
        } catch (err) {
            App.showToast(err && err.isAdminAuthError ? err.message : ('启动转换失败: ' + (err && err.message ? err.message : err)), 'error');
        } finally {
            clearInterval(timerTask);
            this.isRunning = false;
            this.activeController = null;
            this.cancelledByUser = false;
            if (startBtn) startBtn.disabled = false;
            if (cancelBtn) {
                cancelBtn.style.display = 'none';
                cancelBtn.disabled = false;
            }
        }
    }
};

// Global exports for inline onclick
window.openConverterOutput = async () => {
    if (!App.state.lastConverterRefsDir) return App.showToast('未找到转换目录', 'error');
    const path = App.state.lastConverterRefsDir;
    try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(path);
            App.showToast('目录路径已复制: ' + path);
        } else {
            App.showToast('转换目录: ' + path);
        }
    } catch (e) {
        App.showToast('转换目录: ' + path);
    }
};

window.importReferenceAudio = async () => {
    const avatarId = document.getElementById('conv-avatar-id').value.trim();
    if (!avatarId) return App.showToast('请输入音色 ID', 'error');
    
    // Using simple prompt/alert if showFilePicker is not refactored yet, 
    // but here we keep using the converter's own logic or App's global one.
    Converter.openFilePicker('*.wav', async (filePath) => {
        try {
            App.showLoading('正在导入音频...');
            const targetDir = `resources/avatars/${avatarId}/references`;
            const resp = await fetch(`/api/tts/fs/copy-file?sourcePath=${encodeURIComponent(filePath)}&targetDir=${encodeURIComponent(targetDir)}`, { method: 'POST' });
            if (!resp.ok) throw new Error('导入失败');
            App.hideLoading();
            App.showToast('导入成功！您可以刷新页面以在音色库看到新参考音频。');
        } catch (err) { App.hideLoading(); App.showToast('导入失败: ' + err.message, 'error'); }
    });
};

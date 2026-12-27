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
        document.getElementById('conv-open-output-btn')?.addEventListener('click', () => window.openConverterOutput());
        document.getElementById('conv-import-ref-btn')?.addEventListener('click', () => window.importReferenceAudio());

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

    async checkEnv() {
        const el = document.getElementById('converter-env-status');
        if (!el) return;
        try {
            const r = await fetch('/api/tts/converter/status');
            this.status = await r.json();
            this.renderEnvStatus();
            this.probeDeps();
        } catch (e) {
            const errSpan = document.createElement('span');
            errSpan.style.color = '#f59e0b';
            errSpan.textContent = `⚠ 环境检测请求失败: ${e.message}`;
            el.replaceChildren(errSpan);
        }
    },

    renderEnvStatus() {
        const el = document.getElementById('converter-env-status');
        const s = this.status;
        if (!el || !s) return;

        const items = [];

        const pyDiv = document.createElement('div');
        pyDiv.append('Python: ');
        const pyCode = document.createElement('code');
        pyCode.textContent = s.pythonPath ?? '';
        pyDiv.appendChild(pyCode);
        items.push(pyDiv);

        const v1Span = document.createElement('span');
        v1Span.style.color = s.v1?.available ? '#22c55e' : '#ef4444';
        v1Span.textContent = s.v1?.available
            ? '✓ V1 转换可用'
            : '⚠ V1 转换不可用（v1_converter.py 或 templates/ 缺失）';
        items.push(v1Span);

        const v2Span = document.createElement('span');
        v2Span.style.color = s.v2?.available ? '#22c55e' : '#ef4444';
        v2Span.textContent = s.v2?.available
            ? '✓ V2 / v5 转换脚本就绪（ONNX + native safetensors）'
            : `⚠ V2 / v5 转换不可用（v2_converter.py / native_safetensors.py 或 ${s.v2?.templates} 缺失）`;
        items.push(v2Span);

        if (this.deps && this.deps.modules) {
            const need = ['torch', 'onnx', 'numpy', 'safetensors', 'transformers', 'librosa', 'soundfile', 'x_transformers'];
            const missing = need.filter(m => !this.deps.modules[m]);
            const depSpan = document.createElement('span');
            if (missing.length) {
                depSpan.style.color = '#f59e0b';
                depSpan.textContent = `⚠ v5 导出缺 Python 依赖: ${missing.join(', ')}（需装到与上方同一个 Python 环境）`;
            } else {
                depSpan.style.color = '#22c55e';
                depSpan.textContent = '✓ v5 导出依赖完整';
            }
            items.push(depSpan);
        } else if (this.deps && this.deps.error) {
            const depErrSpan = document.createElement('span');
            depErrSpan.style.color = '#f59e0b';
            depErrSpan.textContent = `⚠ 依赖探测失败: ${this.deps.error}`;
            items.push(depErrSpan);
        }

        const nodes = [];
        items.forEach((item, idx) => {
            if (idx > 0) nodes.push(document.createElement('br'));
            nodes.push(item);
        });
        el.replaceChildren(...nodes);
    },

    async probeDeps() {
        try {
            const py = document.getElementById('conv-python').value.trim();
            const r = await fetch('/api/tts/converter/probe' + (py ? '?python=' + encodeURIComponent(py) : ''));
            this.deps = await r.json();
            this.renderEnvStatus();
        } catch (e) { /* 探测失败不影响主流程 */ }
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
        const loadingDiv = document.createElement('div');
        loadingDiv.className = 'loading';
        loadingDiv.textContent = '读取中...';
        list.replaceChildren(loadingDiv);
        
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
                const driveButtons = data.drives.map(d => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = 'text-btn drive-btn' + (data.current && data.current.startsWith(d) ? ' active' : '');
                    btn.textContent = d;
                    btn.addEventListener('click', () => this.browseDir(d));
                    return btn;
                });
                driveList.replaceChildren(...driveButtons);
            }

            // Folders and Files
            const items = (data.entries || []).map(e => {
                const item = document.createElement('div');
                item.className = 'fp-item ' + (e.isDir ? 'dir' : 'file');
                
                // 后端不直接提供 fullPath，在前端拼接
                const separator = data.current.includes('\\') ? '\\' : '/';
                const fullPath = data.current.replace(/[\/\\]$/, '') + separator + e.name;

                const iconSpan = document.createElement('span');
                iconSpan.className = 'icon';
                iconSpan.textContent = e.isDir ? '📁' : '📄';

                const nameSpan = document.createElement('span');
                nameSpan.className = 'name';
                nameSpan.textContent = e.name ?? '';

                const sizeSpan = document.createElement('span');
                sizeSpan.className = 'size';
                sizeSpan.textContent = e.isDir ? '' : (e.size / 1024 / 1024).toFixed(1) + ' MB';

                item.append(iconSpan, nameSpan, sizeSpan);
                item.addEventListener('click', () => {
                    if (e.isDir) this.browseDir(fullPath);
                    else {
                        document.querySelectorAll('.fp-item').forEach(i => i.classList.remove('selected'));
                        item.classList.add('selected');
                        this.fpSelectedFile = fullPath;
                        document.getElementById('fp-selected').textContent = e.name;
                        document.getElementById('fp-confirm').disabled = false;
                    }
                });
                return item;
            });
            list.replaceChildren(...items);
        } catch (err) {
            console.error(err);
            const errDiv = document.createElement('div');
            errDiv.className = 'error';
            errDiv.textContent = '读取失败';
            list.replaceChildren(errDiv);
        }
    },

    async start() {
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

        document.getElementById('converter-log').textContent = '';
        document.getElementById('converter-timer').style.display = 'block';
        document.getElementById('converter-post-actions').style.display = 'none';
        const logEl = document.getElementById('converter-log');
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
            const onSseEvent = (payload) => {
                try {
                    const msg = JSON.parse(payload);
                    const { type, data } = msg;

                    if (type === 'done') {
                        controller.abort();
                        clearInterval(timerTask);
                        document.getElementById('converter-post-actions').style.display = 'flex';
                        document.getElementById('import-hint').style.display = 'block';
                        return;
                    }

                    if (type === 'log') {
                        const lineEl = document.createElement('div');
                        lineEl.textContent = data ?? '';
                        logEl.appendChild(lineEl);
                    } else if (type === 'warn') {
                        const lineEl = document.createElement('div');
                        lineEl.className = 'log-warn';
                        lineEl.textContent = data ?? '';
                        logEl.appendChild(lineEl);
                    } else if (type === 'error') {
                        const lineEl = document.createElement('div');
                        lineEl.className = 'log-err';
                        lineEl.textContent = data ?? '';
                        logEl.appendChild(lineEl);
                        App.showToast('转换过程出错', 'error');
                    } else if (type === 'success') {
                        App.showToast('模型转换成功');
                    } else if (type === 'refs_dir') {
                        // 后端返回的是绝对路径，前端保持记录以便打开
                        App.state.lastConverterRefsDir = data;
                    }

                    logEl.scrollTop = logEl.scrollHeight;
                } catch (err) {
                    console.error('SSE Error:', err, payload);
                }
            };

            try {
                await App.fetchSse('/api/tts/converter/run?' + query.toString(), onSseEvent, { signal: controller.signal });
            } catch (err) {
                if (!err || err.name !== 'AbortError') throw err;
            } finally {
                clearInterval(timerTask);
            }
        } catch (err) {
            clearInterval(timerTask);
            App.showToast(err && err.isAdminAuthError ? err.message : ('启动转换失败: ' + (err && err.message ? err.message : err)), 'error');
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

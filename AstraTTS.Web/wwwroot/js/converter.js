// ============================================================
// AstraTTS WebUI — Converter Module
// 模型转换器、文件选择器
// ============================================================

const Converter = {
    fpCallback: null,
    fpPattern: null,
    fpCurrentDir: null,
    fpParentDir: null,
    fpSelectedFile: null,

    status: null,
    deps: null,
    envChecked: false,
    isRunning: false,
    activeController: null,
    cancelledByUser: false,
    lastVerification: null,
    lastVerifiedModelId: null,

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
        document.getElementById('conv-ckpt-browse').addEventListener('click', () => {
            this.openFilePicker('*.ckpt', (path) => document.getElementById('conv-ckpt').value = path);
        });
        document.getElementById('conv-ckpt-clear')?.addEventListener('click', () => {
            document.getElementById('conv-ckpt').value = '';
        });
        document.getElementById('conv-pth-browse').addEventListener('click', () => {
            this.openFilePicker('*.pth', (path) => document.getElementById('conv-pth').value = path);
        });
        document.getElementById('conv-vocoder-browse').addEventListener('click', () => {
            this.openFilePicker('*.pth', (path) => document.getElementById('conv-vocoder').value = path);
        });
        document.getElementById('conv-ref-audio-browse')?.addEventListener('click', () => {
            this.openFilePicker('*.wav', (path) => {
                document.getElementById('conv-ref-audio').value = path;
                const svEmbInput = document.getElementById('conv-sv-emb');
                if (svEmbInput) svEmbInput.value = '';
                const allowTmpl = document.getElementById('conv-allow-template-sv');
                if (allowTmpl) allowTmpl.checked = false;
            });
        });
        document.getElementById('conv-ref-audio-clear')?.addEventListener('click', () => {
            document.getElementById('conv-ref-audio').value = '';
        });
        document.getElementById('conv-sv-emb-browse')?.addEventListener('click', () => {
            this.openFilePicker('*.npy', (path) => {
                document.getElementById('conv-sv-emb').value = path;
                const refAudioInput = document.getElementById('conv-ref-audio');
                if (refAudioInput) refAudioInput.value = '';
                const allowTmpl = document.getElementById('conv-allow-template-sv');
                if (allowTmpl) allowTmpl.checked = false;
            });
        });
        document.getElementById('conv-sv-emb-clear')?.addEventListener('click', () => {
            document.getElementById('conv-sv-emb').value = '';
        });
        document.getElementById('conv-allow-template-sv')?.addEventListener('change', (e) => {
            if (e.target.checked) {
                const refAudioInput = document.getElementById('conv-ref-audio');
                if (refAudioInput) refAudioInput.value = '';
                const svEmbInput = document.getElementById('conv-sv-emb');
                if (svEmbInput) svEmbInput.value = '';
            }
        });
        document.getElementById('conv-format').addEventListener('change', () => this.onFormatChange());
        document.getElementById('conv-python').addEventListener('change', () => { this.deps = null; this.probeDeps(); });
        this.onFormatChange();
        document.getElementById('conv-start-btn').addEventListener('click', () => this.start());
        document.getElementById('conv-open-output-btn')?.addEventListener('click', () => window.openConverterOutput());
        document.getElementById('conv-import-ref-btn')?.addEventListener('click', () => window.importReferenceAudio());
        const cancelBtn = document.getElementById('conv-cancel-btn');
        if (cancelBtn) cancelBtn.addEventListener('click', () => this.cancel());
        const refreshBtn = document.getElementById('conv-env-refresh-btn');
        if (refreshBtn) {
            refreshBtn.addEventListener('click', () => {
                if (this.status && this.status.pythonAvailable !== false) this.probeDeps(true);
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
            if (this.fpParentDir) {
                this.browseDir(this.fpParentDir);
            }
        });
    },

    renderEnvMessage(text, color = '#f59e0b') {
        const el = document.getElementById('converter-env-status');
        if (!el) return;
        const span = document.createElement('span');
        span.style.color = color;
        span.textContent = text;
        el.replaceChildren(span);
    },

    async handleEnvAuthFailure(response) {
        this.status = null;
        this.deps = null;
        const authMessage = (typeof App !== 'undefined' && App.classifyAdminAuthFailure)
            ? await App.classifyAdminAuthFailure(response)
            : null;
        this.renderEnvMessage(authMessage || `⚠ 环境检测请求失败: HTTP ${response.status}`);
    },

    async checkEnv(refresh = false, options = {}) {
        const el = document.getElementById('converter-env-status');
        if (!el) return;
        const silent = Boolean(options && options.silent);
        this.envChecked = true;
        try {
            const r = await fetch('/api/tts/converter/status', { cache: 'no-cache', silentAdminAuth: silent });
            if (!r.ok) {
                if ((r.status === 401 || r.status === 403) && silent) {
                    await this.handleEnvAuthFailure(r);
                    return;
                }
                let errMsg = `HTTP ${r.status}`;
                try {
                    const errData = await r.json();
                    if (errData && (errData.error || errData.message)) {
                        errMsg = errData.error || errData.message;
                    }
                } catch (_) { /* ignore non-JSON error body */ }
                throw new Error(errMsg);
            }
            this.status = await r.json();
            this.renderEnvStatus();
            if (this.status.pythonAvailable !== false || document.getElementById('conv-python')?.value.trim()) {
                await this.probeDeps(refresh, options);
            }
        } catch (e) {
            if (e && e.isAdminAuthError) {
                this.status = null;
                this.deps = null;
            }
            this.renderEnvMessage(`⚠ 环境检测请求失败: ${e && e.message ? e.message : String(e)}`);
        }
    },

    renderEnvStatus() {
        const el = document.getElementById('converter-env-status');
        const s = this.status;
        if (!el || !s) return;

        const pythonPath = (this.deps && this.deps.pythonPath) ? this.deps.pythonPath : s.pythonPath;
        const pythonAvailable = s.pythonAvailable !== false;
        const fragment = document.createDocumentFragment();

        const appendColoredLine = (text, color) => {
            const line = document.createElement('div');
            line.style.color = color;
            line.textContent = text;
            fragment.appendChild(line);
        };

        const pyLine = document.createElement('div');
        pyLine.appendChild(document.createTextNode('Python: '));
        const pyCode = document.createElement('code');
        pyCode.textContent = pythonPath ?? '';
        pyLine.appendChild(pyCode);
        fragment.appendChild(pyLine);

        if (!pythonAvailable) {
            appendColoredLine(
                '⚠ 未检测到可用的 Python 解释器（未安装或无执行权限）。请使用 full 镜像、安装 Python 3，或在配置中设置 ConverterPython。',
                '#ef4444'
            );
        }

        if (s.v1?.available) {
            appendColoredLine('✓ V1 转换可用', '#22c55e');
        } else if (!pythonAvailable) {
            appendColoredLine('⚠ V1 转换不可用（缺少可用的 Python 解释器）', '#ef4444');
        } else {
            appendColoredLine('⚠ V1 转换不可用（v1_converter.py 或 templates/ 缺失）', '#ef4444');
        }

        if (s.v2?.available) {
            appendColoredLine('✓ V2 / v5 转换脚本就绪（ONNX + native safetensors）', '#22c55e');
        } else if (!pythonAvailable) {
            appendColoredLine('⚠ V2 / v5 转换不可用（缺少可用的 Python 解释器）', '#ef4444');
        } else {
            appendColoredLine(
                `⚠ V2 / v5 转换不可用（v2_converter.py / native_safetensors.py 或 ${s.v2?.templates ?? ''} 缺失）`,
                '#ef4444'
            );
        }

        if (s.verifierAvailable) {
            appendColoredLine('✓ 模型校验器就绪 (verify_model_dir.py)', '#22c55e');
        } else {
            const reason = s.verifierError ? `（${s.verifierError}）` : '（verify_model_dir.py 或 Python 解释器不可用）';
            appendColoredLine(`⚠ 模型校验器不可用${reason}`, '#f59e0b');
        }

        if (this.deps && this.deps.modules) {
            const need = ['torch', 'onnx', 'onnxruntime', 'numpy', 'safetensors', 'transformers', 'librosa', 'soundfile', 'x_transformers'];
            const missing = need.filter(m => !this.deps.modules[m]);
            if (missing.length) {
                appendColoredLine(
                    `⚠ v5 导出缺 Python 依赖: ${missing.join(', ')}（需装到与上方同一个 Python 环境）`,
                    '#f59e0b'
                );
            } else {
                appendColoredLine('✓ v5 导出依赖完整', '#22c55e');
            }
        } else if (this.deps && this.deps.error) {
            appendColoredLine(`⚠ 依赖探测失败: ${this.deps.error}`, '#f59e0b');
        }

        el.replaceChildren(fragment);
    },

    async probeDeps(refresh = false, options = {}) {
        const refreshBtn = document.getElementById('conv-env-refresh-btn');
        if (refreshBtn) refreshBtn.disabled = true;
        const silent = Boolean(options && options.silent);
        try {
            const params = new URLSearchParams();
            const py = document.getElementById('conv-python').value.trim();
            if (py) params.set('python', py);
            if (refresh) params.set('refresh', 'true');
            const qs = params.toString();
            const r = await fetch('/api/tts/converter/probe' + (qs ? '?' + qs : ''), { cache: 'no-cache', silentAdminAuth: silent });
            if ((r.status === 401 || r.status === 403) && silent) {
                await this.handleEnvAuthFailure(r);
                return;
            }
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
        const isV2 = v === 'v2';
        const isV5 = v === 'v5turbo' || v === 'v5dev';

        document.getElementById('conv-v1-options').style.display = isV1 ? '' : 'none';
        const v2SvSection = document.getElementById('conv-v2-sv-section');
        if (v2SvSection) v2SvSection.style.display = isV2 ? '' : 'none';
        document.getElementById('conv-vocoder-field').style.display = isV5 ? '' : 'none';
        document.getElementById('conv-precision-field').style.display = isV5 ? '' : 'none';
        document.getElementById('conv-python-field').style.display = (isV5 || isV2) ? '' : 'none';
        document.getElementById('conv-upstream-field').style.display = isV5 ? '' : 'none';
        document.getElementById('conv-ckpt-hint').textContent = isV5
            ? '（可选，留空则复用共享的 GPT 子图）'
            : '';
    },

    openFilePicker(pattern, callback) {
        this.fpCallback = callback;
        this.fpPattern = pattern;
        this.fpCurrentDir = null;
        this.fpParentDir = null;
        this.fpSelectedFile = null;
        document.getElementById('fp-selected').textContent = '';
        document.getElementById('fp-confirm').disabled = true;
        document.getElementById('fp-up').disabled = true;
        document.getElementById('file-picker-modal').style.display = 'flex';
        document.getElementById('file-picker-title').textContent = '选择 ' + pattern + ' 文件';
        this.browseDir(null);
    },

    isDriveActive(currentPath, drive) {
        if (!currentPath || !drive) return false;
        const isWinPath = currentPath.includes('\\') || drive.includes('\\');
        const normCurrent = isWinPath ? currentPath.toLowerCase() : currentPath;
        const normDrive = isWinPath ? drive.toLowerCase() : drive;
        if (normCurrent === normDrive) return true;
        const sep = normDrive.endsWith('\\') || normDrive.endsWith('/') ? '' : (isWinPath ? '\\' : '/');
        return normCurrent.startsWith(normDrive + sep);
    },

    renderBrowseError(list, message, failedPath) {
        const banner = document.createElement('div');
        banner.className = 'fp-error-banner';

        const msgEl = document.createElement('div');
        msgEl.className = 'error fp-error-text';
        msgEl.textContent = message;
        banner.appendChild(msgEl);

        const actions = document.createElement('div');
        actions.className = 'fp-error-actions';

        if (this.fpCurrentDir && this.fpCurrentDir !== failedPath) {
            const backBtn = document.createElement('button');
            backBtn.type = 'button';
            backBtn.className = 'text-btn';
            backBtn.textContent = '返回当前目录';
            backBtn.addEventListener('click', () => this.browseDir(this.fpCurrentDir));
            actions.appendChild(backBtn);
        }

        const rootBtn = document.createElement('button');
        rootBtn.type = 'button';
        rootBtn.className = 'text-btn';
        rootBtn.textContent = failedPath == null ? '重试' : '返回默认目录';
        rootBtn.addEventListener('click', () => this.browseDir(null));
        actions.appendChild(rootBtn);

        banner.appendChild(actions);
        list.replaceChildren(banner);
    },

    appendLogLine(logEl, text, className) {
        const line = document.createElement('div');
        if (className) line.className = className;
        line.textContent = text == null ? '' : String(text);
        logEl.appendChild(line);
    },

    async browseDir(path) {
        const list = document.getElementById('fp-list');
        const driveList = document.getElementById('fp-drives');
        const upBtn = document.getElementById('fp-up');

        const loadingEl = document.createElement('div');
        loadingEl.className = 'loading fp-loading';
        loadingEl.textContent = '读取中...';
        list.replaceChildren(loadingEl);

        try {
            const queryObj = {};
            if (path) queryObj.path = path;
            if (this.fpPattern) queryObj.pattern = this.fpPattern;
            const query = new URLSearchParams(queryObj).toString();

            const r = await fetch(`/api/tts/fs/browse${query ? '?' + query : ''}`);
            if (!r.ok) {
                let errMsg = `读取失败 (HTTP ${r.status})`;
                try {
                    const errData = await r.json();
                    if (errData && (errData.error || errData.message)) {
                        errMsg = errData.error || errData.message;
                    }
                } catch (_) { /* ignore non-JSON error body */ }
                this.renderBrowseError(list, errMsg, path);
                return;
            }

            const data = await r.json();
            if (!data || typeof data.current !== 'string') {
                this.renderBrowseError(list, '服务器返回了无效的目录数据', path);
                return;
            }

            this.fpCurrentDir = data.current;
            this.fpParentDir = data.parent || null;
            document.getElementById('fp-current-path').textContent = data.current;
            if (upBtn) upBtn.disabled = !this.fpParentDir;

            // Drives / allowed roots
            const drivesFragment = document.createDocumentFragment();
            if (Array.isArray(data.drives)) {
                data.drives.forEach(d => {
                    const btn = document.createElement('button');
                    btn.type = 'button';
                    btn.className = 'text-btn drive-btn' + (this.isDriveActive(data.current, d) ? ' active' : '');
                    btn.textContent = d;
                    btn.addEventListener('click', () => this.browseDir(d));
                    drivesFragment.appendChild(btn);
                });
            }
            driveList.replaceChildren(drivesFragment);

            // Folders and Files
            const entriesFragment = document.createDocumentFragment();
            (Array.isArray(data.entries) ? data.entries : []).forEach(e => {
                const item = document.createElement('div');
                item.className = 'fp-item ' + (e.isDir ? 'dir' : 'file');

                const separator = data.current.includes('\\') ? '\\' : '/';
                const fullPath = e.fullPath || (data.current.replace(/[\/\\]$/, '') + separator + e.name);

                const iconSpan = document.createElement('span');
                iconSpan.className = 'icon';
                iconSpan.textContent = e.isDir ? '📁' : '📄';

                const nameSpan = document.createElement('span');
                nameSpan.className = 'name';
                nameSpan.textContent = e.name ?? '';

                const sizeSpan = document.createElement('span');
                sizeSpan.className = 'size';
                sizeSpan.textContent = e.isDir ? '' : ((e.size || 0) / 1024 / 1024).toFixed(1) + ' MB';

                item.appendChild(iconSpan);
                item.appendChild(nameSpan);
                item.appendChild(sizeSpan);

                item.addEventListener('click', () => {
                    if (e.isDir) {
                        this.browseDir(fullPath);
                    } else {
                        document.querySelectorAll('.fp-item').forEach(i => i.classList.remove('selected'));
                        item.classList.add('selected');
                        this.fpSelectedFile = fullPath;
                        document.getElementById('fp-selected').textContent = e.name ?? '';
                        document.getElementById('fp-confirm').disabled = false;
                    }
                });
                entriesFragment.appendChild(item);
            });
            list.replaceChildren(entriesFragment);
        } catch (err) {
            console.error(err);
            const msg = err && err.message ? `读取失败: ${err.message}` : '读取失败';
            this.renderBrowseError(list, msg, path);
        }
    },

    resetVerificationSummary() {
        this.lastVerification = null;
        this.lastVerifiedModelId = null;
        const card = document.getElementById('converter-verification-card');
        if (card) {
            card.style.display = 'none';
            card.replaceChildren();
        }
    },

    renderVerificationSummary(verification, modelId, options = {}) {
        const card = document.getElementById('converter-verification-card');
        if (!card || !verification) return;

        const isDeep = !!(options && options.deep);
        const id = App.getProp(verification, 'id') || modelId || '';
        const format = App.getProp(verification, 'format') || 'v2';
        const source = App.getProp(verification, 'source') || 'models_v2';
        const valid = !!App.getProp(verification, 'valid');
        const validationAvailable = App.getProp(verification, 'validationAvailable') !== false;
        const validationError = App.getProp(verification, 'validationError') || null;
        const errors = App.getProp(verification, 'errors') || [];
        const warnings = App.getProp(verification, 'warnings') || [];
        const errorCount = App.getProp(verification, 'errorCount') ?? errors.length;
        const warningCount = App.getProp(verification, 'warningCount') ?? warnings.length;
        const modeTag = isDeep ? '深度校验' : '模型校验';

        let state;
        let icon;
        let title;
        if (!validationAvailable) {
            state = 'unavailable';
            icon = '⚠';
            title = `未校验（校验器不可用）· ${id}`;
        } else if (!valid) {
            state = 'fail';
            icon = '✕';
            title = `${modeTag}未通过 (${source} / ${format}) · ${id}`;
        } else if (warningCount > 0) {
            state = 'warn';
            icon = '⚠';
            title = `${modeTag}通过，存在警告 (${source} / ${format}) · ${id}`;
        } else {
            state = 'valid';
            icon = '✓';
            title = `${modeTag}通过 (${source} / ${format}) · ${id}`;
        }

        card.className = `card verify-banner converter-verify-card verify-${state}`;
        card.style.display = 'block';

        const header = document.createElement('div');
        header.className = 'verify-banner-header';

        const titleWrap = document.createElement('div');
        titleWrap.className = 'verify-banner-title';
        const iconSpan = document.createElement('span');
        iconSpan.textContent = icon;
        const titleSpan = document.createElement('span');
        titleSpan.textContent = title;
        titleWrap.append(iconSpan, titleSpan);

        if (validationAvailable) {
            const metaSpan = document.createElement('span');
            metaSpan.className = 'verify-banner-meta';
            metaSpan.textContent = `· ${errorCount} 错误 / ${warningCount} 警告`;
            titleWrap.appendChild(metaSpan);
        }

        const actionsWrap = document.createElement('div');
        actionsWrap.className = 'verify-banner-actions';

        const reverifyBtn = document.createElement('button');
        reverifyBtn.type = 'button';
        reverifyBtn.id = 'conv-reverify-btn';
        reverifyBtn.className = 'verify-reverify-btn';
        reverifyBtn.textContent = '↻ 重新校验';
        reverifyBtn.disabled = !id;
        reverifyBtn.addEventListener('click', () => this.reverifyModel(id, reverifyBtn));
        actionsWrap.appendChild(reverifyBtn);

        if (source !== 'models_v1') {
            const deepBtn = document.createElement('button');
            deepBtn.type = 'button';
            deepBtn.id = 'conv-deep-verify-btn';
            deepBtn.className = 'verify-reverify-btn verify-deep-btn';
            deepBtn.textContent = '🔍 深度校验';
            deepBtn.title = '启用 --strict 与 --check-values 深度校验（检查权重 NaN/Inf 与严格元数据）';
            deepBtn.disabled = !id;
            deepBtn.addEventListener('click', () => this.reverifyModel(id, deepBtn, { strict: true, checkValues: true }));
            actionsWrap.appendChild(deepBtn);
        }

        header.append(titleWrap, actionsWrap);

        const fragment = document.createDocumentFragment();
        fragment.appendChild(header);

        const messages = document.createElement('div');
        messages.className = 'verify-banner-messages';
        let hasMessages = false;

        if (!validationAvailable && validationError) {
            const line = document.createElement('div');
            line.className = 'verify-msg-warn';
            line.textContent = validationError;
            messages.appendChild(line);
            hasMessages = true;
        } else {
            const topErrors = errors.slice(0, 5);
            topErrors.forEach(err => {
                const line = document.createElement('div');
                line.className = 'verify-msg-error';
                line.textContent = err;
                messages.appendChild(line);
                hasMessages = true;
            });
            if (errorCount > topErrors.length) {
                const more = document.createElement('div');
                more.className = 'verify-msg-more';
                more.textContent = `... 另有 ${errorCount - topErrors.length} 条错误`;
                messages.appendChild(more);
            }

            const topWarnings = warnings.slice(0, 5);
            topWarnings.forEach(warn => {
                const line = document.createElement('div');
                line.className = 'verify-msg-warn';
                line.textContent = `⚠ ${warn}`;
                messages.appendChild(line);
                hasMessages = true;
            });
            if (warningCount > topWarnings.length) {
                const more = document.createElement('div');
                more.className = 'verify-msg-more';
                more.textContent = `... 另有 ${warningCount - topWarnings.length} 条警告`;
                messages.appendChild(more);
            }
        }

        if (hasMessages) fragment.appendChild(messages);
        card.replaceChildren(fragment);
    },

    async reverifyModel(modelId, btn, options = {}) {
        if (!modelId) return;
        const strict = !!(options && options.strict);
        const checkValues = !!(options && options.checkValues);
        const isDeep = strict || checkValues;
        const origText = btn ? btn.textContent : '';
        if (btn) {
            btn.disabled = true;
            btn.textContent = isDeep ? '深度校验中...' : '校验中...';
        }
        try {
            const params = new URLSearchParams();
            if (strict) params.set('strict', 'true');
            if (checkValues) params.set('checkValues', 'true');
            const qs = params.toString();
            const resp = await fetch(`/api/tts/models/${encodeURIComponent(modelId)}/verify${qs ? '?' + qs : ''}`, {
                method: 'POST',
                cache: 'no-cache'
            });
            if (!resp.ok) {
                let errMsg = `HTTP ${resp.status}`;
                try {
                    const errBody = await resp.json();
                    errMsg = errBody.message || errBody.error || errMsg;
                } catch (_) { /* ignore */ }
                throw new Error(errMsg);
            }

            const entry = await resp.json();
            this.lastVerification = entry;
            this.lastVerifiedModelId = modelId;
            this.renderVerificationSummary(entry, modelId, { deep: isDeep });

            if (!isDeep && typeof Avatars !== 'undefined' && typeof Avatars.upsertModelCatalogEntry === 'function') {
                Avatars.upsertModelCatalogEntry(entry);
                Avatars.renderList();
            }

            const valid = !!App.getProp(entry, 'valid');
            const validationAvailable = App.getProp(entry, 'validationAvailable') !== false;
            const errorCount = App.getProp(entry, 'errorCount') ?? (App.getProp(entry, 'errors') || []).length;
            const label = isDeep ? '深度校验' : '校验';
            if (!validationAvailable) {
                App.showToast('校验器不可用，无法完成模型校验', 'info');
            } else if (valid) {
                App.showToast(`模型 [${modelId}] ${label}通过`);
            } else {
                App.showToast(`模型 [${modelId}] ${label}未通过（${errorCount} 个错误）`, 'error');
            }
        } catch (err) {
            if (!err || !err.isAdminAuthError) {
                App.showToast((isDeep ? '深度校验失败: ' : '重新校验失败: ') + (err && err.message ? err.message : String(err)), 'error');
            }
        } finally {
            if (btn && btn.isConnected) {
                btn.disabled = false;
                btn.textContent = origText || (isDeep ? '🔍 深度校验' : '↻ 重新校验');
            }
        }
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
        const isV2 = sel === 'v2';
        const isV5 = sel === 'v5turbo' || sel === 'v5dev';
        const format = isV5 ? 'v5' : sel;

        const ckpt = document.getElementById('conv-ckpt').value;
        const pth = document.getElementById('conv-pth').value;
        const vocoder = document.getElementById('conv-vocoder').value;
        const avatarId = document.getElementById('conv-avatar-id').value.trim();
        const refAudio = (document.getElementById('conv-ref-audio')?.value || '').trim();
        const svEmb = (document.getElementById('conv-sv-emb')?.value || '').trim();
        const allowTemplateSvEmb = Boolean(document.getElementById('conv-allow-template-sv')?.checked);

        if (!pth || !avatarId) return App.showToast('请选择 SoVITS 权重并填写音色 ID', 'error');
        if (!isV1 && avatarId.toLowerCase() === 'default') {
            return App.showToast('音色 ID "default" 为 V2/V5 共享基础模型模板目录保留，请使用其他名称', 'error');
        }
        if (!isV5 && !ckpt) return App.showToast('请选择 GPT 权重文件 (.ckpt)', 'error');
        if (isV5 && !vocoder) return App.showToast('v5 转换需要选择 48 kHz 声码器权重 (.pth)', 'error');
        if (isV2) {
            const svSourceCount = (refAudio ? 1 : 0) + (svEmb ? 1 : 0) + (allowTemplateSvEmb ? 1 : 0);
            if (svSourceCount === 0) {
                return App.showToast('v2ProPlus 转换需要选择说话人参考音频 (.wav)、预计算 sv_emb.npy，或勾选模板嵌入回退', 'error');
            }
            if (svSourceCount > 1) {
                return App.showToast('说话人参考音频、预计算 sv_emb.npy 与模板嵌入回退只能三选一', 'error');
            }
        }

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
        this.resetVerificationSummary();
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
            } else if (isV2) {
                if (refAudio) query.set('refAudio', refAudio);
                else if (svEmb) query.set('svEmb', svEmb);
                else if (allowTemplateSvEmb) query.set('allowTemplateSvEmb', 'true');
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
            let sawDone = false;
            let conversionStarted = false;
            let conversionSucceeded = false;

            const onSseEvent = (payload) => {
                try {
                    const msg = JSON.parse(payload);
                    const { type, data, status } = msg;

                    if (type === 'done') {
                        sawDone = true;
                        controller.abort();
                        clearInterval(timerTask);
                        const isSuccess = status === 'success' || (status === undefined && verifiedSuccess && !sawError);
                        if (isSuccess && verifiedSuccess && !sawError) {
                            conversionSucceeded = true;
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
                        this.appendLog(data, 'log-err log-error');
                        App.showToast('转换过程出错', 'error');
                    } else if (type === 'success') {
                        verifiedSuccess = true;
                        this.appendLog(data, 'log-success');
                        App.showToast('模型转换成功');
                    } else if (type === 'verification') {
                        if (data) this.appendLog(data, msg.verification && msg.verification.valid ? 'log-info' : 'log-warn');
                        if (msg.verification) {
                            this.lastVerification = msg.verification;
                            this.lastVerifiedModelId = avatarId;
                            this.renderVerificationSummary(msg.verification, avatarId);
                            if (typeof Avatars !== 'undefined' && typeof Avatars.upsertModelCatalogEntry === 'function') {
                                Avatars.upsertModelCatalogEntry(msg.verification);
                                Avatars.renderList();
                            }
                        }
                    } else if (type === 'refs_dir') {
                        // 后端返回的是绝对路径，前端保持记录以便打开
                        App.state.lastConverterRefsDir = data;
                    }
                } catch (err) {
                    console.error('SSE Error:', err, payload);
                }
            };

            const reportStreamInterrupted = () => {
                const disconnectMsg = '转换日志流意外中断（连接已关闭且未收到完成事件），请检查网络连接或后端日志。';
                if (postActions) postActions.style.display = 'none';
                if (importHint) importHint.style.display = 'none';
                this.appendLog(disconnectMsg, 'log-err log-error');
                App.showToast(disconnectMsg, 'error');
            };

            try {
                conversionStarted = true;
                await App.fetchSse('/api/tts/converter/run?' + query.toString(), onSseEvent, {
                    method: 'POST',
                    signal: controller.signal
                });
                if (!sawDone && !this.cancelledByUser) {
                    reportStreamInterrupted();
                }
            } catch (err) {
                if (err && err.name === 'AbortError') {
                    if (this.cancelledByUser) {
                        this.appendLog('转换任务已取消。', 'log-warn');
                        App.showToast('转换已取消', 'info');
                    } else if (!sawDone) {
                        reportStreamInterrupted();
                    }
                } else {
                    throw err;
                }
            } finally {
                if (conversionStarted && !conversionSucceeded
                    && typeof Avatars !== 'undefined'
                    && typeof Avatars.fetchModelCatalog === 'function') {
                    try {
                        await Avatars.fetchModelCatalog();
                        if (typeof Avatars.renderList === 'function') Avatars.renderList();
                        if (typeof Avatars.renderEditorVerification === 'function') Avatars.renderEditorVerification();
                    } catch (refreshErr) {
                        console.warn('[Converter] Failed to refresh model catalog:', refreshErr);
                    }
                }
            }
        } catch (err) {
            const errMsg = err && err.isAdminAuthError
                ? err.message
                : ('启动转换失败: ' + (err && err.message ? err.message : err));
            if (postActions) postActions.style.display = 'none';
            if (importHint) importHint.style.display = 'none';
            this.appendLog(errMsg, 'log-err log-error');
            App.showToast(errMsg, 'error');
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

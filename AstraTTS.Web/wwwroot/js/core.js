// ============================================================
// AstraTTS WebUI — Core Module
// 全局状态管理、工具函数、导航、主题、Toast
// ============================================================

const ADMIN_KEY_STORAGE_KEY = 'astratts_admin_key';
const ADMIN_KEY_HEADER = 'X-Admin-Key';

const App = {
    state: {
        config: null,
        info: null,
        status: null,
        avatars: [],
        modelCatalog: null,
        activeTab: 'dashboard',
        isDark: true,
        currentEditingAvatar: null,
        lastConverterRefsDir: null
    },

    // Case-insensitive property accessor
    getProp(obj, propName) {
        if (!obj || !propName) return undefined;
        if (obj[propName] !== undefined) return obj[propName];
        const lower = propName.toLowerCase();
        const upper = propName.charAt(0).toUpperCase() + propName.slice(1);
        if (obj[lower] !== undefined) return obj[lower];
        if (obj[upper] !== undefined) return obj[upper];
        const found = Object.keys(obj).find(k => k.toLowerCase() === lower);
        return found ? obj[found] : undefined;
    },

    showLoading(text = '正在处理，请稍候...') {
        document.getElementById('loading-overlay').style.display = 'flex';
        document.getElementById('loading-text').textContent = text;
    },

    hideLoading() {
        document.getElementById('loading-overlay').style.display = 'none';
    },

    showToast(msg, type = 'success') {
        const toast = document.getElementById('toast');
        if (!toast) {
            console.warn('[App] Toast:', msg);
            return;
        }
        toast.textContent = msg;
        toast.style.background = type === 'error' ? 'linear-gradient(135deg, #ef4444, #b91c1c)' :
                                 (type === 'info' ? 'linear-gradient(135deg, #3b82f6, #1d4ed8)' : '#1e293b');
        toast.style.display = 'block';
        setTimeout(() => toast.style.display = 'none', 3000);
    },

    // --- Admin API Key / Fetch wrapper ---

    getAdminKey() {
        try {
            return localStorage.getItem(ADMIN_KEY_STORAGE_KEY) || '';
        } catch (e) {
            console.warn('[App] Unable to read admin key from localStorage:', e);
            return '';
        }
    },

    setAdminKey(key) {
        const trimmed = (key || '').trim();
        try {
            if (trimmed) localStorage.setItem(ADMIN_KEY_STORAGE_KEY, trimmed);
            else localStorage.removeItem(ADMIN_KEY_STORAGE_KEY);
        } catch (e) {
            console.warn('[App] Unable to persist admin key in localStorage:', e);
        }
        this.updateAdminKeyUi();
    },

    updateAdminKeyUi() {
        const hasKey = !!this.getAdminKey();
        const btn = document.getElementById('admin-key-btn');
        if (btn) {
            btn.classList.toggle('has-key', hasKey);
            btn.title = hasKey ? '管理 API Key（已设置）' : '管理 API Key（未设置）';
        }
        const status = document.getElementById('admin-key-status');
        if (status) {
            status.textContent = hasKey ? '当前已保存密钥（仅存于浏览器 localStorage）' : '当前未设置密钥';
        }
    },

    openAdminKeyModal() {
        const modal = document.getElementById('admin-key-modal');
        if (!modal) return;
        const input = document.getElementById('admin-key-input');
        if (input) input.value = this.getAdminKey();
        modal.style.display = 'flex';
        this.updateAdminKeyUi();
    },

    closeAdminKeyModal() {
        const modal = document.getElementById('admin-key-modal');
        if (modal) modal.style.display = 'none';
    },

    setupAdminKey() {
        const btn = document.getElementById('admin-key-btn');
        if (btn) btn.addEventListener('click', () => this.openAdminKeyModal());
        const close = document.getElementById('admin-key-close');
        if (close) close.addEventListener('click', () => this.closeAdminKeyModal());
        const modal = document.getElementById('admin-key-modal');
        if (modal) {
            modal.addEventListener('click', (e) => {
                if (e.target === modal) this.closeAdminKeyModal();
            });
        }
        const save = document.getElementById('admin-key-save');
        if (save) {
            save.addEventListener('click', async () => {
                const input = document.getElementById('admin-key-input');
                this.setAdminKey(input ? input.value : '');
                this.showToast(this.getAdminKey() ? '管理 API Key 已保存（仅存于浏览器 localStorage）' : '管理 API Key 已清除');
                this.closeAdminKeyModal();
                await this.fetchAllWithRetry(2, 1000).catch(() => {});
            });
        }
        const clear = document.getElementById('admin-key-clear');
        if (clear) {
            clear.addEventListener('click', async () => {
                const input = document.getElementById('admin-key-input');
                if (input) input.value = '';
                this.setAdminKey('');
                this.showToast('管理 API Key 已清除');
                this.closeAdminKeyModal();
                await this.fetchAllWithRetry(2, 1000).catch(() => {});
            });
        }
        this.updateAdminKeyUi();
    },

    isSameOriginApiTts(input) {
        try {
            let url;
            if (typeof input === 'string') url = input;
            else if (input instanceof URL) url = input.href;
            else if (input && typeof input.url === 'string') url = input.url;
            else return false;
            const resolved = new URL(url, window.location.href);
            if (resolved.origin !== window.location.origin) return false;
            return resolved.pathname === '/api/tts' || resolved.pathname.startsWith('/api/tts/');
        } catch {
            return false;
        }
    },

    applyAdminKeyHeader(input, init) {
        if (!this.isSameOriginApiTts(input)) return init;
        const key = this.getAdminKey();
        if (!key) return init;
        const nextInit = { ...(init || {}) };
        const baseHeaders = init && init.headers !== undefined
            ? init.headers
            : (input && typeof Request !== 'undefined' && input instanceof Request ? input.headers : undefined);
        const headers = new Headers(baseHeaders || undefined);
        if (!headers.has(ADMIN_KEY_HEADER)) headers.set(ADMIN_KEY_HEADER, key);
        nextInit.headers = headers;
        return nextInit;
    },

    async classifyAdminAuthFailure(response) {
        if (response.status === 401) {
            return '需要有效 API Key：请在右上角「API Key」弹窗中填写并保存 config.yaml 中的 TtsApiKey、OpenAIApiKey 或 AdminApiKey。';
        }
        if (response.status !== 403) return null;
        try {
            const text = await response.clone().text();
            if (/invalid admin api key/i.test(text)) {
                return '管理 API Key 无效：请在右上角「API Key」中检查并更新密钥。';
            }
            if (/admin endpoints are disabled/i.test(text)) {
                return '管理端点已被禁用（EnableAdminEndpoints=false），无法从 WebUI 调用管理接口。';
            }
            if (/admin endpoints require adminapikey|require AdminApiKey|non-loopback or proxy-forwarded/i.test(text)) {
                return '非本机或反向代理访问需在服务端配置 API Key（AdminApiKey / TtsApiKey，或环境变量 ASTRATTS_ADMIN_API_KEY / ASTRATTS_TTS_API_KEY），并在右上角「API Key」弹窗中填写后重试。';
            }
        } catch { /* ignore body read errors */ }
        return null;
    },

    installFetchWrapper() {
        if (window.__astrattsFetchWrapped) return;
        const nativeFetch = window.fetch.bind(window);
        window.fetch = async (input, init) => {
            const silentAdminAuth = !!(init && init.silentAdminAuth);
            let cleanInit = init;
            if (init && Object.prototype.hasOwnProperty.call(init, 'silentAdminAuth')) {
                cleanInit = { ...init };
                delete cleanInit.silentAdminAuth;
            }
            const requestInit = this.applyAdminKeyHeader(input, cleanInit);
            const response = await nativeFetch(input, requestInit);
            if (!silentAdminAuth && this.isSameOriginApiTts(input) && (response.status === 401 || response.status === 403)) {
                const authMessage = await this.classifyAdminAuthFailure(response);
                if (authMessage) {
                    const err = new Error(authMessage);
                    err.isAdminAuthError = true;
                    err.status = response.status;
                    this.showToast(authMessage, 'error');
                    throw err;
                }
            }
            return response;
        };
        window.__astrattsFetchWrapped = true;
    },

    // --- SSE helper (fetch-based so X-Admin-Key can be attached; EventSource cannot send headers) ---

    async fetchSse(url, onEvent, options = {}) {
        const headers = Object.assign({ 'Accept': 'text/event-stream' }, options.headers || {});
        const fetchInit = {
            method: options.method || 'GET',
            headers,
            signal: options.signal,
            cache: 'no-cache'
        };
        if (options.body !== undefined) {
            fetchInit.body = options.body;
        }
        const resp = await fetch(url, fetchInit);
        if (!resp.ok) {
            let detail = '';
            try {
                const rawText = (await resp.text()).trim();
                if (rawText) {
                    try {
                        const parsed = JSON.parse(rawText);
                        if (parsed && typeof parsed === 'object') {
                            const extracted = parsed.error || parsed.message;
                            if (typeof extracted === 'string' && extracted.trim()) {
                                detail = extracted.trim();
                            }
                        } else if (typeof parsed === 'string' && parsed.trim()) {
                            detail = parsed.trim();
                        }
                    } catch {
                        detail = rawText;
                    }
                    if (!detail) {
                        detail = rawText;
                    }
                }
            } catch { /* ignore error body read failures */ }
            const err = new Error(detail ? `${detail} (HTTP ${resp.status})` : `SSE 请求失败: HTTP ${resp.status}`);
            err.status = resp.status;
            if (detail) err.detail = detail;
            throw err;
        }
        if (!resp.body) {
            const err = new Error('SSE 请求失败: HTTP ' + resp.status);
            err.status = resp.status;
            throw err;
        }
        const extractEventData = (rawEvent) => {
            const dataLines = rawEvent.split('\n')
                .filter(line => line && !line.startsWith(':') && line.startsWith('data:'))
                .map(line => line.slice(5).trimStart());
            return dataLines.length > 0 ? dataLines.join('\n') : null;
        };
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        try {
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
                let idx;
                while ((idx = buffer.indexOf('\n\n')) >= 0) {
                    const rawEvent = buffer.slice(0, idx);
                    buffer = buffer.slice(idx + 2);
                    const eventData = extractEventData(rawEvent);
                    if (eventData !== null && onEvent) onEvent(eventData);
                }
            }
            buffer += decoder.decode().replace(/\r\n/g, '\n');
            const tail = buffer.trim();
            if (tail && onEvent) {
                const eventData = extractEventData(tail);
                if (eventData !== null) onEvent(eventData);
            }
        } finally {
            try { reader.releaseLock(); } catch { /* ignore */ }
        }
    },

    // --- Data Fetching ---

    async fetchAll() {
        console.log('[App] Fetching all data...');
        try {
            const [infoResp, configResp, statusResp, modelsResp] = await Promise.all([
                fetch('/api/tts/info', { cache: 'no-cache' }),
                fetch('/api/tts/config', { cache: 'no-cache', silentAdminAuth: true }).catch(() => null),
                fetch('/api/tts/status', { cache: 'no-cache' }).catch(() => null),
                fetch('/api/tts/models', { cache: 'no-cache' }).catch(() => null)
            ]);

            if (!infoResp.ok) throw new Error('API request failed');

            this.state.info = await infoResp.json();
            if (configResp && configResp.ok) {
                this.state.config = await configResp.json();
            } else {
                this.state.config = null;
            }
            this.state.status = statusResp && statusResp.ok ? await statusResp.json() : null;
            this.state.modelCatalog = modelsResp && modelsResp.ok ? await modelsResp.json() : null;

            if (this.state.config) {
                this.state.avatars = this.getProp(this.state.config, 'avatars') || [];
            } else {
                let publicAvatars = null;
                try {
                    const avatarsResp = await fetch('/api/tts/avatars', { cache: 'no-cache' });
                    if (avatarsResp && avatarsResp.ok) {
                        const parsed = await avatarsResp.json();
                        if (Array.isArray(parsed)) publicAvatars = parsed;
                    }
                } catch { /* fall back to info.avatars */ }
                this.state.avatars = publicAvatars || this.getProp(this.state.info, 'avatars') || [];
            }

            console.log('[App] Data loaded:', { info: this.state.info, hasConfig: !!this.state.config, avatarsCount: this.state.avatars.length });

            // Dispatch to all modules
            if (typeof Dashboard !== 'undefined') Dashboard.update();
            if (typeof Avatars !== 'undefined') Avatars.renderList();
            if (typeof Config !== 'undefined') Config.renderForm();
            if (typeof Playground !== 'undefined') Playground.updateAvatars();
            if (typeof Converter !== 'undefined') {
                if (this.state.activeTab === 'converter' || Converter.envChecked) {
                    Converter.checkEnv(false, { silent: true });
                } else {
                    Converter.status = null;
                    Converter.deps = null;
                }
            }
        } catch (e) {
            console.error('[App] fetchAll Error:', e);
            this.state.status = null;
            if (typeof Dashboard !== 'undefined') Dashboard.updateStatus();
            this.showToast(e && e.isAdminAuthError ? e.message : '数据同步失败，请检查控制台获取详情', 'error');
            throw e;
        }
    },

    async fetchAllWithRetry(maxRetries = 5, delayMs = 2000) {
        for (let i = 0; i < maxRetries; i++) {
            try {
                await this.fetchAll();
                return;
            } catch (e) {
                if (e && e.isAdminAuthError) throw e;
                if (i < maxRetries - 1) {
                    await new Promise(r => setTimeout(r, delayMs));
                }
            }
        }
    },

    // --- Navigation ---

    setupNavigation() {
        document.querySelectorAll('.nav-item').forEach(item => {
            item.addEventListener('click', (e) => {
                e.preventDefault();
                const tabId = item.dataset.tab;
                this.switchTab(tabId);
            });
        });
    },

    switchTab(tabId) {
        document.querySelectorAll('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.tab === tabId));
        document.querySelectorAll('.tab-content').forEach(t => t.classList.toggle('active', t.id === tabId + '-tab'));
        this.state.activeTab = tabId;
        if (tabId === 'converter' && typeof Converter !== 'undefined' && !Converter.status) {
            Converter.checkEnv(false, { silent: true });
        }
    },

    // --- Theme ---

    setupTheme() {
        const isDark = localStorage.getItem('theme') !== 'light';
        this.toggleTheme(isDark);
    },

    toggleTheme(dark) {
        this.state.isDark = dark;
        document.body.classList.toggle('dark-theme', dark);
        document.body.classList.toggle('light-theme', !dark);
        document.querySelector('.sun-icon').style.display = dark ? 'block' : 'none';
        document.querySelector('.moon-icon').style.display = dark ? 'none' : 'block';
        localStorage.setItem('theme', dark ? 'dark' : 'light');
    },

    // --- Status Polling ---

    async pollStatus() {
        try {
            const resp = await fetch('/api/tts/status', { cache: 'no-cache', silentAdminAuth: true });
            if (resp.ok) {
                this.state.status = await resp.json();
            } else {
                this.state.status = null;
            }
        } catch {
            this.state.status = null;
        }
        if (typeof Dashboard !== 'undefined') Dashboard.updateStatus();
    },

    // --- Init ---

    init() {
        this.setupAdminKey();
        this.setupNavigation();
        this.setupTheme();

        document.getElementById('theme-toggle').addEventListener('click', () => this.toggleTheme(!this.state.isDark));

        document.getElementById('reload-btn').addEventListener('click', async () => {
            const btn = document.getElementById('reload-btn');
            btn.disabled = true;
            this.showLoading('正在重载配置，引擎将重新初始化...');
            try {
                const resp = await fetch('/api/tts/reload', { method: 'POST' });
                if (resp.ok) {
                    this.showToast('引擎重载成功');
                    await this.fetchAllWithRetry();
                } else {
                    this.showToast('引擎重载失败: HTTP ' + resp.status, 'error');
                }
            } catch (e) {
                this.showToast(e && e.isAdminAuthError ? e.message : '引擎重载失败: ' + (e && e.message ? e.message : e), 'error');
            } finally { btn.disabled = false; this.hideLoading(); }
        });

        this.fetchAll();
        setInterval(() => this.pollStatus(), 5000);
    }
};

App.installFetchWrapper();

document.addEventListener('DOMContentLoaded', () => {
    App.init();
    if (typeof Avatars !== 'undefined') Avatars.init();
    if (typeof Config !== 'undefined') Config.init();
    if (typeof Playground !== 'undefined') Playground.init();
    if (typeof Converter !== 'undefined') Converter.init();
});

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const args = process.argv.slice(2);
const jsDir = args[0];
const guardMessagesJson = args[1];

if (!jsDir || !guardMessagesJson) {
    console.error('Usage: node webui-bootstrap.test.mjs <jsDir> <guardMessagesJson>');
    process.exit(2);
}

const guardMessages = JSON.parse(guardMessagesJson);

const coreSource = fs.readFileSync(path.join(jsDir, 'core.js'), 'utf8');
const dashboardSource = fs.readFileSync(path.join(jsDir, 'dashboard.js'), 'utf8');
const playgroundSource = fs.readFileSync(path.join(jsDir, 'playground.js'), 'utf8');

class FakeOption {
    constructor(text, value = '', defaultSelected = false, selected = false) {
        this.text = String(text ?? '');
        this.value = String(value ?? '');
        this.defaultSelected = !!defaultSelected;
        this.selected = !!selected;
    }
}

class FakeClassList {
    constructor() {
        this.classes = new Set();
    }
    toggle(name, force) {
        if (force === undefined) {
            if (this.classes.has(name)) {
                this.classes.delete(name);
                return false;
            }
            this.classes.add(name);
            return true;
        }
        if (force) this.classes.add(name);
        else this.classes.delete(name);
        return !!force;
    }
    contains(name) {
        return this.classes.has(name);
    }
}

class FakeElement {
    constructor(id, tag = 'div', initialValue = '') {
        this.id = id;
        this.tagName = tag.toUpperCase();
        this.textContent = '';
        this.value = initialValue;
        this.style = { display: '', background: '' };
        this.classList = new FakeClassList();
        this.children = [];
        this.options = [];
        this.onchange = null;
        this.listeners = new Map();
    }

    addEventListener(type, fn) {
        if (!this.listeners.has(type)) this.listeners.set(type, []);
        this.listeners.get(type).push(fn);
    }

    replaceChildren(...nodes) {
        this.children = [...nodes];
        if (this.tagName === 'SELECT') {
            this.options = nodes;
            const selectedOpt = nodes.find(o => o && o.selected) || nodes[0];
            this.value = selectedOpt ? selectedOpt.value : '';
        }
    }
}

function makeResponse(status, body, contentType = 'application/json') {
    const rawBody = typeof body === 'string' ? body : JSON.stringify(body);
    return {
        status,
        ok: status >= 200 && status < 300,
        headers: new Headers({ 'content-type': contentType }),
        async json() {
            return JSON.parse(rawBody);
        },
        async text() {
            return rawBody;
        },
        clone() {
            return makeResponse(status, rawBody, contentType);
        }
    };
}

function createHarness(fetchHandler) {
    const elements = new Map([
        ['toast', new FakeElement('toast')],
        ['runtime-status', new FakeElement('runtime-status', 'span')],
        ['stat-sampling-rate', new FakeElement('stat-sampling-rate')],
        ['stat-engine-type', new FakeElement('stat-engine-type')],
        ['stat-avatar-count', new FakeElement('stat-avatar-count')],
        ['stat-default-id', new FakeElement('stat-default-id', 'span')],
        ['stat-resources-dir', new FakeElement('stat-resources-dir', 'span')],
        ['stat-v2-enabled', new FakeElement('stat-v2-enabled')],
        ['pg-avatar-select', new FakeElement('pg-avatar-select', 'select')],
        ['pg-ref-id', new FakeElement('pg-ref-id', 'select')],
        ['v2-params', new FakeElement('v2-params')],
        ['pg-text', new FakeElement('pg-text', 'textarea', '你好世界')],
        ['pg-speed', new FakeElement('pg-speed', 'input', '1.0')],
        ['pg-temp', new FakeElement('pg-temp', 'input', '0.9')],
        ['pg-noise', new FakeElement('pg-noise', 'input', '0.35')],
        ['pg-topk', new FakeElement('pg-topk', 'input', '15')],
        ['pg-steps', new FakeElement('pg-steps', 'input', '4')],
        ['pg-cfg', new FakeElement('pg-cfg', 'input', '0.0')]
    ]);
    const statusDot = new FakeElement('status-dot', 'span');
    const storage = new Map();
    const calls = [];
    const toasts = [];
    const moduleCalls = { avatarsRenderList: 0, configRenderForm: 0 };

    const nativeFetch = async (input, init) => {
        calls.push({ input, init });
        return await fetchHandler(input, init);
    };

    const document = {
        getElementById(id) {
            return elements.get(id) || null;
        },
        querySelector(sel) {
            if (sel === '.status-dot') return statusDot;
            return null;
        },
        querySelectorAll() {
            return [];
        },
        addEventListener() {}
    };

    const windowObj = {
        location: { href: 'http://example.test/', origin: 'http://example.test' },
        fetch: nativeFetch,
        __astrattsFetchWrapped: false
    };

    const localStorage = {
        getItem(k) { return storage.has(k) ? storage.get(k) : null; },
        setItem(k, v) { storage.set(k, String(v)); },
        removeItem(k) { storage.delete(k); }
    };

    const context = vm.createContext({
        window: windowObj,
        document,
        localStorage,
        Headers,
        URL,
        Option: FakeOption,
        console: { log() {}, warn() {}, error() {} },
        setTimeout() { return 0; },
        clearTimeout() {},
        setInterval() { return 0; },
        Avatars: {
            renderList() { moduleCalls.avatarsRenderList++; }
        },
        Config: {
            renderForm() { moduleCalls.configRenderForm++; }
        }
    });
    context.fetch = (...a) => windowObj.fetch(...a);

    vm.runInContext(coreSource, context, { filename: 'core.js' });
    vm.runInContext(dashboardSource, context, { filename: 'dashboard.js' });
    vm.runInContext(playgroundSource, context, { filename: 'playground.js' });

    const App = vm.runInContext('App', context);
    const Dashboard = vm.runInContext('Dashboard', context);
    const Playground = vm.runInContext('Playground', context);

    const origShowToast = App.showToast.bind(App);
    App.showToast = (msg, type = 'success') => {
        toasts.push({ msg, type });
        return origShowToast(msg, type);
    };

    return { App, Dashboard, Playground, window: windowObj, elements, statusDot, calls, toasts, moduleCalls, storage };
}

async function flushMicrotasks() {
    await new Promise(resolve => setImmediate(resolve));
}

// 1. Public startup succeeds when /api/tts/config returns 401 (key-protected admin)
{
    const h = createHarness(async (url, init) => {
        if (url === '/api/tts/config') {
            assert.equal(Object.prototype.hasOwnProperty.call(init || {}, 'silentAdminAuth'), false, 'silentAdminAuth must be stripped before nativeFetch');
            return makeResponse(401, { error: guardMessages.missingKey401 });
        }
        if (url === '/api/tts/info') {
            return makeResponse(200, {
                engine: 'V2 (GPT-SoVITS-based)',
                samplingRate: 48000,
                defaultAvatarId: 'v5opt',
                avatars: [{ id: 'v5opt', name: 'V5 Fallback' }]
            });
        }
        if (url === '/api/tts/status') {
            return makeResponse(200, { status: 'Online', engine: 'v2', defaultAvatarId: 'v5opt' });
        }
        if (url === '/api/tts/avatars') {
            return makeResponse(200, [
                { id: 'v5opt', name: 'V5 Turbo', description: 'desc', referenceCount: 1 },
                { id: 'alt', name: 'Alt Voice', description: '', referenceCount: 0 }
            ]);
        }
        if (url === '/api/tts/avatars/v5opt/refs') {
            return makeResponse(200, [
                { id: 'normal', name: 'Normal Ref', text: 'hi', language: 'zh', audioPath: 'normal.wav' }
            ]);
        }
        throw new Error('Unexpected URL: ' + url);
    });

    await h.App.fetchAll();
    await flushMicrotasks();

    assert.equal(h.toasts.length, 0, 'Public startup with 401 on /api/tts/config should not show error toast');
    assert.equal(h.App.state.config, null);
    assert.equal(h.App.state.avatars.length, 2);
    assert.equal(h.App.state.avatars[0].name, 'V5 Turbo');
    assert.equal(h.moduleCalls.avatarsRenderList, 1);
    assert.equal(h.moduleCalls.configRenderForm, 1);

    assert.equal(h.elements.get('stat-sampling-rate').textContent, 48000);
    assert.equal(h.elements.get('stat-engine-type').textContent, 'V2 (GPT-SoVITS-based)');
    assert.equal(h.elements.get('stat-avatar-count').textContent, 2);
    assert.equal(h.elements.get('stat-default-id').textContent, 'v5opt');
    assert.equal(h.elements.get('stat-resources-dir').textContent, '--');
    assert.equal(h.elements.get('stat-v2-enabled').textContent, '已开启');

    assert.equal(h.elements.get('pg-avatar-select').value, 'v5opt');
    assert.equal(h.elements.get('v2-params').style.display, 'block');
    assert.deepEqual(
        h.elements.get('pg-ref-id').options.map(o => ({ text: o.text, value: o.value })),
        [{ text: '使用默认', value: '' }, { text: 'Normal Ref', value: 'normal' }]
    );

    const params = h.Playground.getParams();
    assert.equal(params.avatarId, 'v5opt');
    assert.equal(params.temperature, 0.9);
    assert.equal(params.noiseScale, 0.35);
    assert.equal(params.topK, 15);
    assert.equal(params.sampleSteps, 4);
    assert.equal(params.cfgRate, 0.0);
}

// 2. Public startup succeeds when /api/tts/config returns 403 (non-loopback) and falls back to info.avatars when /api/tts/avatars fails, with V1 engine detection
{
    const h = createHarness(async (url) => {
        if (url === '/api/tts/config') {
            return makeResponse(403, { error: guardMessages.nonLoopback403 });
        }
        if (url === '/api/tts/info') {
            return makeResponse(200, {
                engine: 'V1 (Genie-TTS)',
                samplingRate: 32000,
                defaultAvatarId: 'legacy',
                avatars: [{ id: 'legacy', name: 'Legacy V1' }]
            });
        }
        if (url === '/api/tts/status') {
            return makeResponse(200, { status: 'Online', engine: 'v1', defaultAvatarId: 'legacy' });
        }
        if (url === '/api/tts/avatars') {
            return makeResponse(500, { error: 'temporary failure' });
        }
        if (url === '/api/tts/avatars/legacy/refs') {
            return makeResponse(404, { error: 'not found' });
        }
        throw new Error('Unexpected URL: ' + url);
    });

    await h.App.fetchAll();
    await flushMicrotasks();

    assert.equal(h.toasts.length, 0, 'Public startup with non-loopback 403 on /api/tts/config should not show error toast');
    assert.equal(h.App.state.config, null);
    assert.equal(h.App.state.avatars.length, 1);
    assert.equal(h.App.state.avatars[0].id, 'legacy');
    assert.equal(h.elements.get('stat-default-id').textContent, 'legacy');
    assert.equal(h.elements.get('stat-v2-enabled').textContent, '未开启 (V1)');
    assert.equal(h.elements.get('pg-avatar-select').value, 'legacy');
    assert.equal(h.elements.get('v2-params').style.display, 'none');
    assert.deepEqual(
        h.elements.get('pg-ref-id').options.map(o => ({ text: o.text, value: o.value })),
        [{ text: '使用默认', value: '' }]
    );

    const params = h.Playground.getParams();
    assert.equal(params.avatarId, 'legacy');
    assert.equal(params.temperature, undefined);
    assert.equal(params.topK, undefined);
}

// 3. Public startup succeeds when /api/tts/config returns 403 (admin endpoints disabled)
{
    const h = createHarness(async (url) => {
        if (url === '/api/tts/config') {
            return makeResponse(403, { error: guardMessages.disabled403 });
        }
        if (url === '/api/tts/info') {
            return makeResponse(200, {
                engine: 'V2 (GPT-SoVITS-based)',
                samplingRate: 48000,
                defaultAvatarId: 'default',
                avatars: [{ id: 'default', name: 'Default' }]
            });
        }
        if (url === '/api/tts/status') {
            return makeResponse(200, { status: 'Online', engine: 'v2', defaultAvatarId: 'default' });
        }
        if (url === '/api/tts/avatars') {
            return makeResponse(200, [{ id: 'default', name: 'Default', description: '', referenceCount: 0 }]);
        }
        if (url === '/api/tts/avatars/default/refs') {
            return makeResponse(200, []);
        }
        throw new Error('Unexpected URL: ' + url);
    });

    await h.App.fetchAll();
    await flushMicrotasks();

    assert.equal(h.toasts.length, 0);
    assert.equal(h.App.state.config, null);
    assert.equal(h.elements.get('stat-default-id').textContent, 'default');
}

// 4. Explicit admin actions still classify and toast on 401 and all 403 variants (including non-loopback 403)
{
    const cases = [
        { name: '401 missing key', status: 401, body: guardMessages.missingKey401, expectSubstrings: ['AdminApiKey'] },
        { name: '403 invalid key', status: 403, body: guardMessages.invalidKey403, expectSubstrings: ['无效'] },
        { name: '403 disabled', status: 403, body: guardMessages.disabled403, expectSubstrings: ['EnableAdminEndpoints=false'] },
        { name: '403 non-loopback', status: 403, body: guardMessages.nonLoopback403, expectSubstrings: ['AdminApiKey', 'ASTRATTS_ADMIN_API_KEY'] }
    ];

    for (const tc of cases) {
        const h = createHarness(async () => makeResponse(tc.status, { error: tc.body }));
        await assert.rejects(
            () => h.window.fetch('/api/tts/reload', { method: 'POST' }),
            (err) => {
                assert.equal(err.isAdminAuthError, true, `${tc.name}: expected isAdminAuthError`);
                assert.equal(err.status, tc.status, `${tc.name}: expected status ${tc.status}`);
                for (const sub of tc.expectSubstrings) {
                    assert.ok(err.message.includes(sub), `${tc.name}: expected message "${err.message}" to include "${sub}"`);
                }
                return true;
            }
        );
        assert.equal(h.toasts.length, 1, `${tc.name}: expected exactly one error toast`);
        assert.equal(h.toasts[0].type, 'error');
        for (const sub of tc.expectSubstrings) {
            assert.ok(h.toasts[0].msg.includes(sub), `${tc.name}: expected toast to include "${sub}"`);
        }
    }

    // Unrelated 403 body returns null from classifyAdminAuthFailure
    const h = createHarness(async () => makeResponse(403, { error: 'Forbidden' }));
    const unrelated = await h.App.classifyAdminAuthFailure(makeResponse(403, { error: 'Forbidden' }));
    assert.equal(unrelated, null);
}

// 5. Required /api/tts/info failure still rejects and shows sync error toast
{
    const h = createHarness(async (url) => {
        if (url === '/api/tts/info') return makeResponse(500, { error: 'boom' });
        if (url === '/api/tts/config') return makeResponse(403, { error: guardMessages.nonLoopback403 });
        if (url === '/api/tts/status') return makeResponse(200, { status: 'Online' });
        throw new Error('Unexpected URL: ' + url);
    });

    await assert.rejects(() => h.App.fetchAll());
    assert.equal(h.App.state.status, null);
    assert.equal(h.toasts.length, 1);
    assert.equal(h.toasts[0].type, 'error');
    assert.ok(h.toasts[0].msg.includes('数据同步失败'));
}

// 6. Authenticated startup uses /api/tts/config avatars without redundant public avatar/ref fetches
{
    const h = createHarness(async (url) => {
        if (url === '/api/tts/info') {
            return makeResponse(200, {
                engine: 'V2 (GPT-SoVITS-based)',
                samplingRate: 48000,
                defaultAvatarId: 'v5opt',
                avatars: [{ id: 'v5opt', name: 'V5' }]
            });
        }
        if (url === '/api/tts/config') {
            return makeResponse(200, {
                defaultAvatarId: 'v5opt',
                resourcesDir: 'resources',
                useEngineV2: true,
                avatars: [
                    {
                        id: 'v5opt',
                        name: 'V5 Admin',
                        useEngineV2: true,
                        references: [{ id: 'ref1', name: 'Ref One' }]
                    }
                ]
            });
        }
        if (url === '/api/tts/status') {
            return makeResponse(200, { status: 'Online', engine: 'v2', defaultAvatarId: 'v5opt' });
        }
        throw new Error('Unexpected redundant fetch: ' + url);
    });

    await h.App.fetchAll();
    await flushMicrotasks();

    assert.equal(h.toasts.length, 0);
    assert.ok(h.App.state.config);
    assert.equal(h.elements.get('stat-resources-dir').textContent, 'resources');
    assert.equal(h.elements.get('stat-default-id').textContent, 'v5opt');
    assert.equal(h.elements.get('stat-v2-enabled').textContent, '已开启');
    assert.deepEqual(
        h.elements.get('pg-ref-id').options.map(o => ({ text: o.text, value: o.value })),
        [{ text: '使用默认', value: '' }, { text: 'Ref One', value: 'ref1' }]
    );
}

// 7. Avatars.loadIdOptions refreshes modelCatalog even when already cached, and deep reverify keeps default catalog isolated
{
    const avatarsSource = fs.readFileSync(path.join(jsDir, 'avatars.js'), 'utf8');
    const converterSource = fs.readFileSync(path.join(jsDir, 'converter.js'), 'utf8');

    const domMap = new Map([
        ['edit-avatar-id', new FakeElement('edit-avatar-id', 'select')],
        ['avatar-verification-banner', new FakeElement('avatar-verification-banner', 'div')],
        ['avatar-form', { elements: { UseEngineV2: { value: 'false' } } }],
        ['conv-format', new FakeElement('conv-format', 'select', 'v1')],
        ['conv-ckpt', new FakeElement('conv-ckpt', 'input', '/tmp/a.ckpt')],
        ['conv-pth', new FakeElement('conv-pth', 'input', '/tmp/a.pth')],
        ['conv-vocoder', new FakeElement('conv-vocoder', 'input', '')],
        ['conv-ref-audio', new FakeElement('conv-ref-audio', 'input', '')],
        ['conv-sv-emb', new FakeElement('conv-sv-emb', 'input', '')],
        ['conv-allow-template-sv', Object.assign(new FakeElement('conv-allow-template-sv', 'input'), { checked: false })],
        ['conv-avatar-id', new FakeElement('conv-avatar-id', 'input', 'voice_v1')],
        ['conv-simplify', Object.assign(new FakeElement('conv-simplify', 'input'), { checked: false })],
        ['conv-quantize', Object.assign(new FakeElement('conv-quantize', 'input'), { checked: false })],
        ['conv-clean', Object.assign(new FakeElement('conv-clean', 'input'), { checked: false })],
        ['conv-precision', new FakeElement('conv-precision', 'select', 'fp16-weights')],
        ['conv-upstream', new FakeElement('conv-upstream', 'input', '')],
        ['conv-python', new FakeElement('conv-python', 'input', '')],
        ['conv-start-btn', Object.assign(new FakeElement('conv-start-btn', 'button'), { disabled: false })],
        ['conv-cancel-btn', Object.assign(new FakeElement('conv-cancel-btn', 'button'), { disabled: false })],
        ['converter-log', Object.assign(new FakeElement('converter-log', 'div'), { appendChild(n) { this.children.push(n); return n; }, scrollHeight: 0, scrollTop: 0 })],
        ['converter-timer', new FakeElement('converter-timer', 'span')],
        ['conv-time-val', new FakeElement('conv-time-val', 'span')],
        ['converter-post-actions', new FakeElement('converter-post-actions', 'div')],
        ['import-hint', new FakeElement('import-hint', 'div')],
        ['converter-verification-card', new FakeElement('converter-verification-card', 'div')],
        ['avatar-list-body', new FakeElement('avatar-list-body', 'tbody')]
    ]);

    const makeDomNode = (tag) => {
        const el = new FakeElement('', tag);
        el.append = (...nodes) => el.children.push(...nodes);
        el.appendChild = (node) => { el.children.push(node); return node; };
        el.isConnected = true;
        return el;
    };

    const doc = {
        getElementById(id) { return domMap.get(id) || null; },
        createElement(tag) { return makeDomNode(tag); },
        createDocumentFragment() { return makeDomNode('fragment'); },
        createTextNode(t) { return { textContent: t }; }
    };

    const fetchedUrls = [];
    const toasts = [];
    const appMock = {
        state: {
            config: { useEngineV2: false },
            avatars: [],
            modelCatalog: { models: [], verifierAvailable: true, verifierError: null }
        },
        getProp(obj, key) {
            if (!obj) return undefined;
            if (key in obj) return obj[key];
            const pascal = key[0].toUpperCase() + key.slice(1);
            return obj[pascal];
        },
        showToast(msg, type = 'success') { toasts.push({ msg, type }); },
        async fetchSse(url, onEvent) {
            fetchedUrls.push({ url, sse: true });
            onEvent(JSON.stringify({ type: 'error', data: 'Conversion failed with exit code: 1' }));
            onEvent(JSON.stringify({ type: 'done', data: 'Process finished with error.', status: 'error' }));
        }
    };

    const mockFetch = async (url, init) => {
        fetchedUrls.push({ url, method: init?.method || 'GET' });
        if (String(url).startsWith('/api/tts/fs/avatars')) {
            return makeResponse(200, [{ id: 'voice_v1', hasModel: true, hasAvatar: true }]);
        }
        if (url === '/api/tts/models') {
            return makeResponse(200, {
                models: [{ id: 'voice_v1', format: 'v1', source: 'models_v1', valid: true, validationAvailable: true, errorCount: 0, warningCount: 0, errors: [], warnings: [] }],
                verifierAvailable: true,
                verifierError: null
            });
        }
        if (url === '/api/tts/models/voice_v2/verify?strict=true&checkValues=true') {
            return makeResponse(200, {
                id: 'voice_v2', format: 'v2', source: 'models_v2', valid: false, validationAvailable: true,
                errorCount: 1, warningCount: 0, errors: ['missing provenance'], warnings: []
            });
        }
        throw new Error('Unexpected fetch in test 7: ' + url);
    };

    const ctx = vm.createContext({
        window: {},
        document: doc,
        fetch: mockFetch,
        URLSearchParams,
        AbortController,
        Option: FakeOption,
        App: appMock,
        console: { log() {}, warn() {}, error() {} },
        setInterval() { return 1; },
        clearInterval() {},
        Date
    });

    vm.runInContext(avatarsSource, ctx, { filename: 'avatars.js' });
    vm.runInContext(converterSource, ctx, { filename: 'converter.js' });
    const AvatarsObj = vm.runInContext('Avatars', ctx);
    const ConverterObj = vm.runInContext('Converter', ctx);

    // 7a. loadIdOptions fetches fresh catalog even though App.state.modelCatalog was non-null
    await AvatarsObj.loadIdOptions('voice_v1', true);
    assert.ok(fetchedUrls.some(c => c.url === '/api/tts/models'), 'loadIdOptions must refresh /api/tts/models');
    const opt = domMap.get('edit-avatar-id').options.find(o => o.value === 'voice_v1');
    assert.ok(opt && opt.text.includes('已校验 ✓'), `Expected verified V1 option label, got: ${opt?.text}`);

    // 7b. Deep reverify sends ?strict=true&checkValues=true and does not overwrite default catalog entry
    appMock.state.modelCatalog.models.push({
        id: 'voice_v2', format: 'v2', source: 'models_v2', valid: true, validationAvailable: true, errorCount: 0, warningCount: 0, errors: [], warnings: []
    });
    domMap.get('avatar-form').elements.UseEngineV2.value = 'true';
    await AvatarsObj.reverifyModel('voice_v2', null, { strict: true, checkValues: true });
    assert.ok(fetchedUrls.some(c => c.url === '/api/tts/models/voice_v2/verify?strict=true&checkValues=true' && c.method === 'POST'));
    const defaultV2 = appMock.state.modelCatalog.models.find(m => m.id === 'voice_v2');
    assert.equal(defaultV2.valid, true, 'Deep verify must not overwrite default cached catalog entry');

    // 7c. Failed conversion refreshes Avatars.fetchModelCatalog() and re-renders list
    let fetchCatalogCalls = 0;
    let renderListCalls = 0;
    const origFetchCatalog = AvatarsObj.fetchModelCatalog.bind(AvatarsObj);
    AvatarsObj.fetchModelCatalog = async () => { fetchCatalogCalls++; return origFetchCatalog(); };
    AvatarsObj.renderList = () => { renderListCalls++; };

    await ConverterObj.start();
    assert.equal(fetchCatalogCalls, 1, 'Failed conversion must refresh Avatars.fetchModelCatalog()');
    assert.equal(renderListCalls, 1, 'Failed conversion must re-render avatar list');
}

console.log('ALL WEBUI BOOTSTRAP TESTS PASSED');

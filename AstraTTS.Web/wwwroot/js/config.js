// ============================================================
// AstraTTS WebUI — Config Module
// 控制中心表单渲染与保存、补全缺失参数 (13 个)
// ============================================================

const Config = {
    init() {
        document.getElementById('save-config-btn').addEventListener('click', () => this.save());
        const resetBtn = document.getElementById('reset-config-btn');
        if (resetBtn) {
            resetBtn.addEventListener('click', () => this.reset());
        }
        
        // Language enforcement (max-2)
        const container = document.getElementById('cfg-langs');
        if (container) {
            container.addEventListener('change', (e) => {
                if (e.target.type === 'checkbox') {
                    const checked = container.querySelectorAll('input[type="checkbox"]:checked');
                    if (checked.length > 2) {
                        App.showToast('目前最多支持同时选择两种语言', 'warn');
                        e.target.checked = false;
                    }
                }
            });
        }

        // Speed display update
        const form = document.getElementById('config-form');
        const speedInput = form.elements['Speed'];
        const speedVal = document.getElementById('cfg-speed-val');
        if (speedInput && speedVal) {
            speedInput.addEventListener('input', (e) => {
                speedVal.textContent = parseFloat(e.target.value).toFixed(1);
            });
        }
    },

    renderForm() {
        if (!App.state.config) return;
        const form = document.getElementById('config-form');
        const c = App.state.config;

        // --- Core ---
        form.ResourcesDir.value = App.getProp(c, 'resourcesDir') || '';
        form.UseEngineV2.checked = !!App.getProp(c, 'useEngineV2');
        form.GraphOptimizationLevel.value = App.getProp(c, 'graphOptimizationLevel') ?? 1;
        form.IntraOpNumThreads.value = App.getProp(c, 'intraOpNumThreads') ?? 0;
        form.InterOpNumThreads.value = App.getProp(c, 'interOpNumThreads') ?? 0;

        // --- V2 加速后端（Vulkan） ---
        if (form.V2Accelerator) {
            const accel = String(App.getProp(c, 'v2Accelerator') ?? 'cpu').trim().toLowerCase();
            form.V2Accelerator.value = ['cpu', 'auto', 'vulkan'].includes(accel) ? accel : 'cpu';
        }
        if (form.VulkanPrecision) {
            const precision = String(App.getProp(c, 'vulkanPrecision') ?? 'f32').trim().toLowerCase();
            form.VulkanPrecision.value = ['f32', 'fp16', 'auto'].includes(precision) ? precision : 'f32';
        }
        if (form.VulkanFallbackToCpu) {
            form.VulkanFallbackToCpu.checked = !!(App.getProp(c, 'vulkanFallbackToCpu') ?? true);
        }
        
        // --- Pool (NEW) ---
        if (form.PoolCapacity) form.PoolCapacity.value = App.getProp(c, 'poolCapacity') ?? 1;
        if (form.ReuseMemory) form.ReuseMemory.checked = App.getProp(c, 'reuseMemory') ?? true;

        // --- Synthesis Defaults ---
        if (form.Speed) form.Speed.value = App.getProp(c, 'speed') ?? 1.0;
        if (form.NoiseScale) form.NoiseScale.value = App.getProp(c, 'noiseScale') ?? 0.35;
        if (form.TopK) form.TopK.value = App.getProp(c, 'topK') ?? 15;
        if (form.Temperature) form.Temperature.value = App.getProp(c, 'temperature') ?? 1.0;
        if (form.StreamingChunkSize) form.StreamingChunkSize.value = App.getProp(c, 'streamingChunkSize') ?? 22;
        if (form.StreamingPreBufferChunks) form.StreamingPreBufferChunks.value = App.getProp(c, 'streamingPreBufferChunks') ?? 2;
        if (document.getElementById('cfg-speed-val')) {
             document.getElementById('cfg-speed-val').textContent = (App.getProp(c, 'speed') ?? 1.0).toFixed(1);
        }

        // --- Inference Retries (NEW) ---
        const inf = App.getProp(c, 'inference') || {};
        if (form['Inference.MaxRetries']) form['Inference.MaxRetries'].value = App.getProp(inf, 'maxRetries') ?? 3;
        if (form['Inference.MinTokenMultiplierChinese']) form['Inference.MinTokenMultiplierChinese'].value = App.getProp(inf, 'minTokenMultiplierChinese') ?? 2.1;
        if (form['Inference.MinTokenMultiplierJapanese']) form['Inference.MinTokenMultiplierJapanese'].value = App.getProp(inf, 'minTokenMultiplierJapanese') ?? 2.0;
        if (form['Inference.MinTokenMultiplierEnglish']) form['Inference.MinTokenMultiplierEnglish'].value = App.getProp(inf, 'minTokenMultiplierEnglish') ?? 1.3;
        if (form['Inference.MinTokenMultiplierOther']) form['Inference.MinTokenMultiplierOther'].value = App.getProp(inf, 'minTokenMultiplierOther') ?? 0.5;

        // --- Debug (NEW) ---
        if (form.DebugMode) form.DebugMode.checked = !!App.getProp(c, 'debugMode');

        // --- G2P ---
        const g2p = App.getProp(c, 'g2P') || App.getProp(c, 'g2p') || {};
        const allowedLangs = App.getProp(g2p, 'languages') || ['zh', 'en'];
        form.querySelectorAll('input[name="G2P.Languages"]').forEach(cb => {
            cb.checked = allowedLangs.includes(cb.value);
        });
        form['G2P.CustomDictPath'].value = App.getProp(g2p, 'customDictPath') || '';
        if (form['G2P.PriorityMode']) form['G2P.PriorityMode'].value = App.getProp(g2p, 'priorityMode') ?? 0;

        // --- Default Avatar ---
        const defaultId = App.getProp(c, 'defaultAvatarId') || '';
        const select = form.DefaultAvatarId;
        if (App.state.avatars.length === 0) {
            select.replaceChildren(new Option(defaultId || '(无可用音色)', defaultId));
        } else {
            const opts = App.state.avatars.map(a => {
                const aid = App.getProp(a, 'id') ?? '';
                const aname = App.getProp(a, 'name');
                const selected = aid === defaultId;
                return new Option(`${aname || aid} (${aid})`, aid, selected, selected);
            });
            select.replaceChildren(...opts);
        }
    },

    async save() {
        const form = document.getElementById('config-form');
        const cfg = { ...App.state.config };
        // API JSON 使用 camelCase；保存时删除同名（忽略大小写）旧键，避免 PascalCase/camelCase 双写。
        const setProp = (obj, key, value) => {
            for (const k of Object.keys(obj)) {
                if (k.toLowerCase() === key.toLowerCase()) delete obj[k];
            }
            obj[key] = value;
        };

        // ResourcesDir 等安全敏感字段由服务端冻结，保存时保留 GET /api/tts/config 返回的原值。
        setProp(cfg, 'DefaultAvatarId', form.DefaultAvatarId.value);
        setProp(cfg, 'UseEngineV2', form.UseEngineV2.checked);
        setProp(cfg, 'GraphOptimizationLevel', parseInt(form.GraphOptimizationLevel.value));
        setProp(cfg, 'IntraOpNumThreads', parseInt(form.IntraOpNumThreads.value));
        setProp(cfg, 'InterOpNumThreads', parseInt(form.InterOpNumThreads.value));

        // V2 加速后端（Vulkan）：仅写回 UI 暴露字段，其余配置通过 {...App.state.config} 保留
        setProp(cfg, 'V2Accelerator', form.V2Accelerator?.value || 'cpu');
        setProp(cfg, 'VulkanPrecision', form.VulkanPrecision?.value || 'f32');
        setProp(cfg, 'VulkanFallbackToCpu', form.VulkanFallbackToCpu?.checked ?? true);

        // New core params
        setProp(cfg, 'PoolCapacity', parseInt(form.PoolCapacity?.value || 1));
        setProp(cfg, 'ReuseMemory', form.ReuseMemory?.checked ?? true);
        setProp(cfg, 'DebugMode', form.DebugMode?.checked ?? false);

        // Synthesis defaults
        setProp(cfg, 'Speed', parseFloat(form.Speed?.value || 1.0));
        setProp(cfg, 'NoiseScale', parseFloat(form.NoiseScale?.value || 0.35));
        setProp(cfg, 'TopK', parseInt(form.TopK?.value || 15));
        setProp(cfg, 'Temperature', parseFloat(form.Temperature?.value || 1.0));
        setProp(cfg, 'StreamingChunkSize', parseInt(form.StreamingChunkSize?.value || 22));
        setProp(cfg, 'StreamingPreBufferChunks', parseInt(form.StreamingPreBufferChunks?.value || 2));

        // Inference：保留未在 UI 中暴露的字段（SampleSteps/CfgRate 等）
        const oldInference = App.state.config.inference ?? App.state.config.Inference ?? {};
        const inference = { ...oldInference };
        setProp(inference, 'MaxRetries', parseInt(form['Inference.MaxRetries']?.value || 3));
        setProp(inference, 'MinTokenMultiplierChinese', parseFloat(form['Inference.MinTokenMultiplierChinese']?.value || 2.1));
        setProp(inference, 'MinTokenMultiplierJapanese', parseFloat(form['Inference.MinTokenMultiplierJapanese']?.value || 2.0));
        setProp(inference, 'MinTokenMultiplierEnglish', parseFloat(form['Inference.MinTokenMultiplierEnglish']?.value || 1.3));
        setProp(inference, 'MinTokenMultiplierOther', parseFloat(form['Inference.MinTokenMultiplierOther']?.value || 0.5));
        setProp(cfg, 'Inference', inference);

        const oldG2P = App.state.config.g2p ?? App.state.config.G2P ?? {};
        const g2p = { ...oldG2P };
        const selectedLangs = Array.from(form.querySelectorAll('input[name="G2P.Languages"]:checked')).map(cb => cb.value);
        setProp(g2p, 'Languages', selectedLangs);
        setProp(g2p, 'CustomDictPath', form['G2P.CustomDictPath'].value);
        setProp(g2p, 'PriorityMode', parseInt(form['G2P.PriorityMode']?.value || 0));
        setProp(cfg, 'G2P', g2p);

        App.showLoading('正在保存全局配置并重载引擎...');
        try {
            const resp = await fetch('/api/tts/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(cfg)
            });
            const result = await resp.json();
            if (resp.ok && result.success) {
                App.showToast('全局配置已更新');
                await App.fetchAllWithRetry();
            } else {
                App.showToast('保存失败: ' + (result.message || '未知错误'), 'error');
            }
        } catch (e) {
            App.showToast('更新失败: ' + e.message, 'error');
        } finally {
            App.hideLoading();
        }
    },

    async reset() {
        if (!confirm('此操作将还原所有已配置项并清除音色库，是否确定？')) {
            return;
        }

        App.showLoading('正在重置全局配置并重载引擎...');
        try {
            const resp = await fetch('/api/tts/config/reset', {
                method: 'POST'
            });
            const result = await resp.json();
            if (resp.ok && result.success) {
                App.showToast('配置已重置为系统默认值');
                await App.fetchAllWithRetry();
            } else {
                App.showToast('重置失败: ' + (result.message || '未知错误'), 'error');
            }
        } catch (e) {
            App.showToast('重置失败: ' + e.message, 'error');
        } finally {
            App.hideLoading();
        }
    }
};

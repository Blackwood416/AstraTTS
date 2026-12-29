// ============================================================
// AstraTTS WebUI — Avatars Module
// 音色库管理、编辑器、参考音频字段补充 (Name/Language)
// ============================================================

const Avatars = {
    init() {
        document.getElementById('add-avatar-btn').addEventListener('click', () => this.openEditor());
        document.getElementById('cancel-avatar-btn').addEventListener('click', () => {
            document.getElementById('avatar-editor').style.display = 'none';
        });

        document.getElementById('add-reference-btn').addEventListener('click', () => {
            this.syncFromDOM();
            App.state.currentEditingAvatar.references.push({
                id: 'ref_' + Date.now(),
                name: '',
                language: '',
                audioPath: '',
                text: ''
            });
            this.renderReferences();
            this.updateDefaultRefDropdown();
        });

        document.getElementById('import-audio-btn').addEventListener('click', () => this.handleImportAudio());
        document.getElementById('save-avatar-btn').addEventListener('click', () => this.save());
    },

    getEffectiveUseV2(avatarObj) {
        const useV2 = avatarObj ? App.getProp(avatarObj, 'useEngineV2') : null;
        if (useV2 === true) return true;
        if (useV2 === false) return false;
        return !!App.getProp(App.state.config, 'useEngineV2');
    },

    isCatalogModelId(modelId) {
        if (typeof modelId !== 'string') return false;
        if (modelId.length === 0 || modelId.length > 128) return false;
        if (modelId === '.' || modelId === '..' || modelId.includes('..')) return false;
        return /^[A-Za-z0-9_.-]+$/.test(modelId);
    },

    classifyExternalModelPath(modelId, useV2) {
        const expectedSource = useV2 ? 'models_v2' : 'models_v1';
        return {
            state: 'unavailable',
            label: '外部路径',
            title: '自定义模型路径（不参与目录校验）',
            format: useV2 ? 'v2' : 'v1',
            source: expectedSource,
            errorCount: 0,
            warningCount: 0,
            errors: [],
            warnings: [],
            validationError: `当前模型绑定 "${modelId}" 位于内置模型目录 (${expectedSource}) 之外，不支持在线目录校验；保存时将保留该路径。`
        };
    },

    getEditorEffectiveModelId() {
        const form = document.getElementById('avatar-form');
        const idSelect = document.getElementById('edit-avatar-id');
        const avatarId = idSelect ? idSelect.value.trim() : '';
        const modelIdInput = form && form.elements ? form.elements['ModelId'] : null;
        if (modelIdInput) {
            const explicitModelId = modelIdInput.value.trim();
            return explicitModelId || avatarId;
        }
        const currentModelId = App.getProp(App.state.currentEditingAvatar, 'modelId');
        const trimmedCurrent = typeof currentModelId === 'string' ? currentModelId.trim() : '';
        if (trimmedCurrent) return trimmedCurrent;
        const avatarObj = (App.state.avatars || []).find(a => App.getProp(a, 'id') === avatarId);
        const savedModelId = App.getProp(avatarObj, 'modelId');
        const trimmedSaved = typeof savedModelId === 'string' ? savedModelId.trim() : '';
        return trimmedSaved || avatarId;
    },

    populateModelIdOptions(useV2) {
        const datalist = document.getElementById('avatar-model-id-options');
        if (!datalist) return;
        const expectedSource = useV2 ? 'models_v2' : 'models_v1';
        const ids = new Set();
        const models = App.state.modelCatalog ? App.getProp(App.state.modelCatalog, 'models') : null;
        if (Array.isArray(models)) {
            models.forEach(m => {
                const id = App.getProp(m, 'id');
                const source = App.getProp(m, 'source');
                if (id && source === expectedSource) ids.add(id);
            });
        }
        if (Array.isArray(this.lastFsAvatarEntries)) {
            this.lastFsAvatarEntries.forEach(e => {
                if (e && e.id && e.hasModel) ids.add(e.id);
            });
        }
        const opts = Array.from(ids).sort().map(id => {
            const opt = document.createElement('option');
            opt.value = id;
            return opt;
        });
        datalist.replaceChildren(...opts);
    },

    getModelCatalogEntry(modelId, useV2) {
        if (!modelId || !App.state.modelCatalog) return null;
        const models = App.getProp(App.state.modelCatalog, 'models');
        if (!Array.isArray(models)) return null;
        const expectedSource = useV2 ? 'models_v2' : 'models_v1';
        return models.find(m => App.getProp(m, 'id') === modelId && App.getProp(m, 'source') === expectedSource) || null;
    },

    upsertModelCatalogEntry(entry) {
        if (!entry) return;
        const id = App.getProp(entry, 'id');
        const source = App.getProp(entry, 'source');
        if (!id) return;
        if (!App.state.modelCatalog) {
            App.state.modelCatalog = { models: [], verifierAvailable: true, verifierError: null };
        }
        const models = App.getProp(App.state.modelCatalog, 'models');
        const list = Array.isArray(models) ? models : [];
        const idx = list.findIndex(m => App.getProp(m, 'id') === id && (!source || App.getProp(m, 'source') === source));
        if (idx >= 0) list[idx] = entry;
        else list.push(entry);
        App.state.modelCatalog.models = list;
    },

    async fetchModelCatalog() {
        try {
            const resp = await fetch('/api/tts/models', { cache: 'no-cache' });
            if (resp.ok) {
                App.state.modelCatalog = await resp.json();
            }
        } catch (err) {
            console.warn('[Avatars] Failed to load model catalog:', err);
        }
        return App.state.modelCatalog;
    },

    classifyVerification(entry, useV2, hasModelDir = true) {
        const expectedSource = useV2 ? 'models_v2' : 'models_v1';
        const catalog = App.state.modelCatalog;
        const verifierAvailable = catalog ? App.getProp(catalog, 'verifierAvailable') : null;
        const verifierError = catalog ? App.getProp(catalog, 'verifierError') : null;

        if (!hasModelDir) {
            return {
                state: 'missing',
                label: '缺少模型',
                title: `未找到模型目录 (${expectedSource})`,
                format: useV2 ? 'v2' : 'v1',
                source: expectedSource,
                errorCount: 0,
                warningCount: 0,
                errors: [],
                warnings: [],
                validationError: null
            };
        }

        if (!entry) {
            if (!catalog) {
                return {
                    state: 'unavailable',
                    label: '未校验',
                    title: '模型未校验（尚未获取校验目录）',
                    format: useV2 ? 'v2' : 'v1',
                    source: expectedSource,
                    errorCount: 0,
                    warningCount: 0,
                    errors: [],
                    warnings: [],
                    validationError: '尚未获取模型校验结果，请点击重新校验。'
                };
            }
            if (useV2 && verifierAvailable === false) {
                return {
                    state: 'unavailable',
                    label: '未校验',
                    title: '模型未校验（校验器不可用）',
                    format: 'v2',
                    source: expectedSource,
                    errorCount: 0,
                    warningCount: 0,
                    errors: [],
                    warnings: [],
                    validationError: verifierError || 'verify_model_dir.py 或 Python 解释器不可用。'
                };
            }
            return {
                state: 'missing',
                label: '缺少模型',
                title: `未找到模型目录 (${expectedSource})`,
                format: useV2 ? 'v2' : 'v1',
                source: expectedSource,
                errorCount: 0,
                warningCount: 0,
                errors: [],
                warnings: [],
                validationError: null
            };
        }

        const format = App.getProp(entry, 'format') || (useV2 ? 'v2' : 'v1');
        const source = App.getProp(entry, 'source') || expectedSource;
        const valid = !!App.getProp(entry, 'valid');
        const validationAvailable = App.getProp(entry, 'validationAvailable') !== false;
        const validationError = App.getProp(entry, 'validationError') || verifierError || null;
        const errors = App.getProp(entry, 'errors') || [];
        const warnings = App.getProp(entry, 'warnings') || [];
        const errorCount = App.getProp(entry, 'errorCount') ?? errors.length;
        const warningCount = App.getProp(entry, 'warningCount') ?? warnings.length;

        if (!validationAvailable) {
            return {
                state: 'unavailable',
                label: '未校验',
                title: `模型未校验 (${source} / ${format})`,
                format,
                source,
                errorCount: 0,
                warningCount: 0,
                errors: [],
                warnings: [],
                validationError: validationError || '模型校验器不可用。'
            };
        }

        if (!valid) {
            return {
                state: 'fail',
                label: errorCount > 0 ? `校验失败 (${errorCount} 错)` : '校验失败',
                title: `模型校验未通过 (${source} / ${format})`,
                format,
                source,
                errorCount,
                warningCount,
                errors,
                warnings,
                validationError: null
            };
        }

        if (warningCount > 0) {
            return {
                state: 'warn',
                label: `存在警告 (${warningCount})`,
                title: `模型校验通过，存在警告 (${source} / ${format})`,
                format,
                source,
                errorCount,
                warningCount,
                errors,
                warnings,
                validationError: null
            };
        }

        return {
            state: 'valid',
            label: `已校验 · ${format}`,
            title: `模型校验通过 (${source} / ${format})`,
            format,
            source,
            errorCount: 0,
            warningCount: 0,
            errors: [],
            warnings: [],
            validationError: null
        };
    },

    createVerificationBadge(info) {
        const span = document.createElement('span');
        span.className = `verify-badge verify-${info.state}`;
        const tooltipParts = [info.title];
        if (info.validationError) tooltipParts.push(info.validationError);
        else if (info.errors && info.errors.length) tooltipParts.push(info.errors[0]);
        else if (info.warnings && info.warnings.length) tooltipParts.push(info.warnings[0]);
        span.title = tooltipParts.join(' — ');

        const dot = document.createElement('span');
        dot.className = 'verify-dot';
        span.append(dot, document.createTextNode(info.label));
        return span;
    },

    renderList() {
        const body = document.getElementById('avatar-list-body');
        if (!Array.isArray(App.state.avatars)) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 6;
            td.textContent = '音色列表格式错误';
            tr.appendChild(td);
            body.replaceChildren(tr);
            return;
        }

        const rows = [];
        App.state.avatars.forEach(a => {
            if (!a) return;
            const id = App.getProp(a, 'id') ?? '';
            const name = App.getProp(a, 'name');
            const useV2 = App.getProp(a, 'useEngineV2');
            const effectiveUseV2 = this.getEffectiveUseV2(a);
            const refs = App.getProp(a, 'references') || [];

            const engineLabel = useV2 === true ? 'V2' : (useV2 === false ? 'V1' : 'AUTO');

            const tr = document.createElement('tr');

            const idTd = document.createElement('td');
            const idCode = document.createElement('code');
            idCode.textContent = id;
            idTd.appendChild(idCode);

            const nameTd = document.createElement('td');
            const nameStrong = document.createElement('strong');
            nameStrong.textContent = name || 'Unnamed';
            nameTd.appendChild(nameStrong);

            const engineTd = document.createElement('td');
            const badge = document.createElement('span');
            badge.className = 'badge';
            badge.textContent = engineLabel;
            engineTd.appendChild(badge);

            const verifyTd = document.createElement('td');
            const modelId = App.getProp(a, 'modelId') || id;
            const modelEntry = this.getModelCatalogEntry(modelId, effectiveUseV2);
            const verifyInfo = (!modelEntry && !this.isCatalogModelId(modelId))
                ? this.classifyExternalModelPath(modelId, effectiveUseV2)
                : this.classifyVerification(modelEntry, effectiveUseV2, true);
            verifyTd.appendChild(this.createVerificationBadge(verifyInfo));

            const refsTd = document.createElement('td');
            refsTd.textContent = `${refs.length} 个`;

            const actionsTd = document.createElement('td');
            const editBtn = document.createElement('button');
            editBtn.type = 'button';
            editBtn.className = 'text-btn edit-btn';
            editBtn.dataset.id = id;
            editBtn.textContent = '编辑';
            editBtn.addEventListener('click', () => this.openEditor(editBtn.dataset.id));

            const deleteBtn = document.createElement('button');
            deleteBtn.type = 'button';
            deleteBtn.className = 'danger-btn delete-btn';
            deleteBtn.dataset.id = id;
            deleteBtn.textContent = '删除';
            deleteBtn.addEventListener('click', () => this.delete(deleteBtn.dataset.id));

            actionsTd.append(editBtn, ' ', deleteBtn);
            tr.append(idTd, nameTd, engineTd, verifyTd, refsTd, actionsTd);
            rows.push(tr);
        });

        body.replaceChildren(...rows);
    },

    async openEditor(avatarId = null) {
        const isNew = !avatarId;
        const editor = document.getElementById('avatar-editor');
        if (avatarId) {
            const avatar = App.state.avatars.find(a => App.getProp(a, 'id') === avatarId);
            if (!avatar) {
                App.showToast('找不到音色: ' + avatarId, 'error');
                return;
            }
            App.state.currentEditingAvatar = JSON.parse(JSON.stringify(avatar));
            document.getElementById('editor-title').textContent = '编辑音色: ' + (App.getProp(avatar, 'name') || avatarId);
            document.getElementById('edit-avatar-is-new').value = 'false';
        } else {
            App.state.currentEditingAvatar = { id: '', name: '', description: '', modelId: null, useEngineV2: null, defaultReferenceId: 'default', references: [] };
            document.getElementById('editor-title').textContent = '新增音色配置';
            document.getElementById('edit-avatar-is-new').value = 'true';
        }

        const form = document.getElementById('avatar-form');
        form.elements.Name.value = App.getProp(App.state.currentEditingAvatar, 'name') || '';
        form.elements.Description.value = App.getProp(App.state.currentEditingAvatar, 'description') || '';
        const engineFlag = App.getProp(App.state.currentEditingAvatar, 'useEngineV2');
        form.elements.UseEngineV2.value = engineFlag === true ? 'true' : (engineFlag === false ? 'false' : 'null');
        if (form.elements.ModelId) {
            form.elements.ModelId.value = App.getProp(App.state.currentEditingAvatar, 'modelId') || '';
        }

        this.deepVerificationResult = null;
        await this.loadIdOptions(App.getProp(App.state.currentEditingAvatar, 'id'), isNew);

        // Events for ID, ModelId, and Engine change
        const engineSelect = form.elements.UseEngineV2;
        const onEngineChange = () => {
            this.loadIdOptions(document.getElementById('edit-avatar-id').value, isNew);
        };
        engineSelect.onchange = onEngineChange;

        const idSelect = document.getElementById('edit-avatar-id');
        idSelect.onchange = () => {
            this.renderReferences();
            this.renderEditorVerification();
        };

        const modelIdInput = form.elements.ModelId;
        if (modelIdInput) {
            const onModelIdChange = () => {
                const trimmed = modelIdInput.value.trim();
                App.state.currentEditingAvatar.modelId = trimmed || null;
                this.renderEditorVerification();
            };
            modelIdInput.oninput = onModelIdChange;
            modelIdInput.onchange = onModelIdChange;
        }

        this.renderEditorVerification();
        this.renderReferences();
        this.updateDefaultRefDropdown();

        editor.style.display = 'block';
        editor.scrollIntoView({ behavior: 'smooth' });
    },

    getEditorUseV2() {
        const engineVal = document.getElementById('avatar-form').elements.UseEngineV2.value;
        return engineVal === 'null' ? !!App.getProp(App.state.config, 'useEngineV2') : engineVal === 'true';
    },

    formatIdOptionLabel(entry, useV2) {
        if (!entry.hasModel) return `${entry.id} · ⚠ 缺少模型`;
        if (!entry.hasAvatar) return `${entry.id} · ⚠ 缺少音色目录`;
        const modelEntry = this.getModelCatalogEntry(entry.id, useV2);
        const info = this.classifyVerification(modelEntry, useV2, true);
        if (info.state === 'valid') return `${entry.id} · 已校验 ✓`;
        if (info.state === 'warn') return `${entry.id} · 存在警告 (${info.warningCount})`;
        if (info.state === 'fail') return `${entry.id} · 校验失败 (${info.errorCount} 错)`;
        return `${entry.id} · 未校验`;
    },

    async loadIdOptions(currentId, isNew) {
        const idSelect = document.getElementById('edit-avatar-id');
        const useV2 = this.getEditorUseV2();

        try {
            const [resp] = await Promise.all([
                fetch(`/api/tts/fs/avatars?useV2=${useV2}`, { cache: 'no-cache' }),
                this.fetchModelCatalog()
            ]);
            const entries = await resp.json();
            const registeredIds = new Set(App.state.avatars.map(a => App.getProp(a, 'id')));
            this.lastFsAvatarEntries = Array.isArray(entries) ? entries : [];

            const options = [];
            if (isNew) {
                options.push(new Option('— 请选择 —', ''));
            }
            let hasCurrentId = false;
            this.lastFsAvatarEntries.forEach(e => {
                if (isNew && registeredIds.has(e.id) && e.id !== currentId) return;
                const label = this.formatIdOptionLabel(e, useV2);
                const selected = e.id === currentId;
                if (selected) hasCurrentId = true;
                options.push(new Option(label, e.id, selected, selected));
            });

            if (!isNew && currentId && !hasCurrentId) {
                options.unshift(new Option(currentId, currentId, true, true));
            }
            idSelect.replaceChildren(...options);
            idSelect.disabled = !isNew;
            this.populateModelIdOptions(useV2);
            this.renderEditorVerification();
        } catch (err) {
            const fallback = currentId
                ? new Option(currentId, currentId, true, true)
                : new Option('加载失败', '');
            idSelect.replaceChildren(fallback);
            this.populateModelIdOptions(useV2);
            this.renderEditorVerification();
        }
    },

    renderEditorVerification() {
        const banner = document.getElementById('avatar-verification-banner');
        if (!banner) return;

        const effectiveModelId = this.getEditorEffectiveModelId();
        if (!effectiveModelId) {
            banner.style.display = 'none';
            banner.replaceChildren();
            return;
        }

        const useV2 = this.getEditorUseV2();
        const canReverify = this.isCatalogModelId(effectiveModelId);
        const fsEntry = Array.isArray(this.lastFsAvatarEntries)
            ? this.lastFsAvatarEntries.find(e => e.id === effectiveModelId)
            : null;
        const deepMatch = this.deepVerificationResult
            && this.deepVerificationResult.modelId === effectiveModelId
            && this.deepVerificationResult.useV2 === useV2
            ? this.deepVerificationResult.entry
            : null;
        const modelEntry = deepMatch || this.getModelCatalogEntry(effectiveModelId, useV2);
        const isExternalPath = !modelEntry && !canReverify;
        const hasModelDir = modelEntry ? true : (fsEntry ? !!fsEntry.hasModel : true);
        const info = isExternalPath
            ? this.classifyExternalModelPath(effectiveModelId, useV2)
            : this.classifyVerification(modelEntry, useV2, hasModelDir);

        banner.className = `verify-banner verify-${info.state}`;
        banner.style.display = 'block';

        const header = document.createElement('div');
        header.className = 'verify-banner-header';

        const titleWrap = document.createElement('div');
        titleWrap.className = 'verify-banner-title';
        const iconText = info.state === 'valid' ? '✓' : (info.state === 'fail' || info.state === 'missing' ? '✕' : '⚠');
        const iconSpan = document.createElement('span');
        iconSpan.textContent = iconText;
        const titleSpan = document.createElement('span');
        titleSpan.textContent = deepMatch ? `[深度校验] ${info.title}` : info.title;
        titleWrap.append(iconSpan, titleSpan);

        if (info.state !== 'missing' && info.state !== 'unavailable') {
            const metaSpan = document.createElement('span');
            metaSpan.className = 'verify-banner-meta';
            metaSpan.textContent = `· ${info.errorCount} 错误 / ${info.warningCount} 警告`;
            titleWrap.appendChild(metaSpan);
        }

        const actionsWrap = document.createElement('div');
        actionsWrap.className = 'verify-banner-actions';

        const reverifyBtn = document.createElement('button');
        reverifyBtn.type = 'button';
        reverifyBtn.id = 'avatar-reverify-btn';
        reverifyBtn.className = 'verify-reverify-btn';
        reverifyBtn.textContent = '↻ 重新校验';
        if (!canReverify) {
            reverifyBtn.disabled = true;
            reverifyBtn.title = '自定义或绝对模型路径位于内置模型目录之外，无法在线重新校验';
        } else {
            reverifyBtn.addEventListener('click', () => this.reverifyModel(effectiveModelId, reverifyBtn));
        }
        actionsWrap.appendChild(reverifyBtn);

        if (useV2) {
            const deepBtn = document.createElement('button');
            deepBtn.type = 'button';
            deepBtn.id = 'avatar-deep-verify-btn';
            deepBtn.className = 'verify-reverify-btn verify-deep-btn';
            deepBtn.textContent = '🔍 深度校验';
            deepBtn.title = '启用 --strict 与 --check-values 深度校验（检查权重 NaN/Inf 与严格元数据）';
            if (!canReverify) {
                deepBtn.disabled = true;
                deepBtn.title = '自定义或绝对模型路径位于内置模型目录之外，无法在线深度校验';
            } else {
                deepBtn.addEventListener('click', () => this.reverifyModel(effectiveModelId, deepBtn, { strict: true, checkValues: true }));
            }
            actionsWrap.appendChild(deepBtn);
        }

        header.append(titleWrap, actionsWrap);

        const fragment = document.createDocumentFragment();
        fragment.appendChild(header);

        const messages = document.createElement('div');
        messages.className = 'verify-banner-messages';
        let hasMessages = false;

        if (info.state === 'unavailable' && info.validationError) {
            const line = document.createElement('div');
            line.className = 'verify-msg-warn';
            line.textContent = info.validationError;
            messages.appendChild(line);
            hasMessages = true;
        } else {
            const topErrors = (info.errors || []).slice(0, 5);
            topErrors.forEach(err => {
                const line = document.createElement('div');
                line.className = 'verify-msg-error';
                line.textContent = err;
                messages.appendChild(line);
                hasMessages = true;
            });
            if (info.errorCount > topErrors.length) {
                const more = document.createElement('div');
                more.className = 'verify-msg-more';
                more.textContent = `... 另有 ${info.errorCount - topErrors.length} 条错误`;
                messages.appendChild(more);
            }

            const topWarnings = (info.warnings || []).slice(0, 5);
            topWarnings.forEach(warn => {
                const line = document.createElement('div');
                line.className = 'verify-msg-warn';
                line.textContent = `⚠ ${warn}`;
                messages.appendChild(line);
                hasMessages = true;
            });
            if (info.warningCount > topWarnings.length) {
                const more = document.createElement('div');
                more.className = 'verify-msg-more';
                more.textContent = `... 另有 ${info.warningCount - topWarnings.length} 条警告`;
                messages.appendChild(more);
            }
        }

        if (hasMessages) fragment.appendChild(messages);
        banner.replaceChildren(fragment);
    },

    async reverifyModel(modelId, btn, options = {}) {
        if (!modelId) return;
        const strict = !!(options && options.strict);
        const checkValues = !!(options && options.checkValues);
        const isDeep = strict || checkValues;
        const requestedUseV2 = this.getEditorUseV2();
        const origText = btn ? btn.textContent : '';
        if (btn) {
            btn.disabled = true;
            btn.textContent = isDeep ? '深度校验中...' : '校验中...';
        }
        try {
            const params = new URLSearchParams();
            if (strict) params.set('strict', 'true');
            if (checkValues) params.set('checkValues', 'true');
            // Disambiguate colliding models_v1/models_v2 model IDs.
            params.set('source', requestedUseV2 ? 'models_v2' : 'models_v1');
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
            const useV2 = requestedUseV2;
            // Ignore stale responses if the editor switched model/engine while the request was in flight.
            if (modelId !== this.getEditorEffectiveModelId() || useV2 !== this.getEditorUseV2()) {
                return;
            }
            if (isDeep) {
                this.deepVerificationResult = { modelId, useV2, entry };
            } else {
                this.deepVerificationResult = null;
                this.upsertModelCatalogEntry(entry);
                this.renderList();

                const idSelect = document.getElementById('edit-avatar-id');
                if (idSelect && Array.isArray(this.lastFsAvatarEntries)) {
                    const fsEntry = this.lastFsAvatarEntries.find(e => e.id === modelId);
                    if (fsEntry) {
                        const opt = Array.from(idSelect.options).find(o => o.value === modelId);
                        if (opt) opt.textContent = this.formatIdOptionLabel(fsEntry, useV2);
                    }
                }
            }
            this.renderEditorVerification();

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

    renderReferences() {
        const container = document.getElementById('reference-list-container');
        const refs = App.getProp(App.state.currentEditingAvatar, 'references') || [];
        const avatarId = document.getElementById('edit-avatar-id').value;

        const langOptions = [
            { value: '', label: '自动/缺省' },
            { value: 'zh', label: '中文 (zh)' },
            { value: 'en', label: '英文 (en)' },
            { value: 'ja', label: '日文 (ja)' }
        ];

        const nodes = refs.map((r, idx) => {
            const rid = App.getProp(r, 'id') || '';
            const rname = App.getProp(r, 'name') || '';
            const rlang = App.getProp(r, 'language') || '';
            const rpath = App.getProp(r, 'audioPath') || '';
            const rtext = App.getProp(r, 'text') || '';
            const hintText = this.extractTextHint(rpath);

            const item = document.createElement('div');
            item.className = 'reference-item';
            item.dataset.idx = String(idx);

            const fieldRow = document.createElement('div');
            fieldRow.className = 'field-row';

            // ID field
            const idField = document.createElement('div');
            idField.className = 'field';
            const idLabel = document.createElement('label');
            idLabel.textContent = 'ID';
            const idInput = document.createElement('input');
            idInput.type = 'text';
            idInput.className = 'ref-id';
            idInput.placeholder = 'default';
            idInput.value = rid;
            idField.append(idLabel, idInput);

            // Name field
            const nameField = document.createElement('div');
            nameField.className = 'field';
            const nameLabel = document.createElement('label');
            nameLabel.textContent = '名称';
            const nameInput = document.createElement('input');
            nameInput.type = 'text';
            nameInput.className = 'ref-name';
            nameInput.placeholder = '显示名称';
            nameInput.value = rname;
            nameField.append(nameLabel, nameInput);

            // Language field
            const langField = document.createElement('div');
            langField.className = 'field';
            const langLabel = document.createElement('label');
            langLabel.textContent = '语言';
            const langSelect = document.createElement('select');
            langSelect.className = 'ref-lang styled-select';
            langOptions.forEach(opt => {
                const selected = rlang === opt.value;
                langSelect.appendChild(new Option(opt.label, opt.value, selected, selected));
            });
            langField.append(langLabel, langSelect);

            fieldRow.append(idField, nameField, langField);

            // AudioPath field
            const pathField = document.createElement('div');
            pathField.className = 'field';
            const pathLabel = document.createElement('label');
            pathLabel.textContent = '音频文件 (AudioPath)';
            const pathSelect = document.createElement('select');
            pathSelect.className = 'ref-path styled-select';
            pathSelect.appendChild(new Option(rpath || '(选择文件)', rpath, true, true));
            const hintDiv = document.createElement('div');
            hintDiv.className = 'ref-path-hint';
            hintDiv.title = '点击复制文件名';
            hintDiv.textContent = hintText;
            pathField.append(pathLabel, pathSelect, hintDiv);

            // Text field
            const textField = document.createElement('div');
            textField.className = 'field';
            const textLabel = document.createElement('label');
            textLabel.textContent = '文本 (Text)';
            const textInput = document.createElement('input');
            textInput.type = 'text';
            textInput.className = 'ref-text';
            textInput.value = rtext;
            textField.append(textLabel, textInput);

            // Remove button
            const removeBtn = document.createElement('button');
            removeBtn.type = 'button';
            removeBtn.className = 'danger-btn remove-ref-btn';
            removeBtn.textContent = '移除';

            item.append(fieldRow, pathField, textField, removeBtn);
            return item;
        });

        container.replaceChildren(...nodes);
        this.bindRefEvents(avatarId);
    },

    bindRefEvents(avatarId) {
        const container = document.getElementById('reference-list-container');
        if (avatarId) {
            fetch('/api/tts/fs/avatars/' + encodeURIComponent(avatarId) + '/references')
                .then(r => r.json())
                .then(files => {
                    container.querySelectorAll('.ref-path').forEach(sel => {
                        const val = sel.value;
                        const opts = [new Option('(选择文件)', '')];
                        files.forEach(f => {
                            const selected = f === val;
                            opts.push(new Option(f, f, selected, selected));
                        });
                        sel.replaceChildren(...opts);
                        sel.onchange = () => {
                            const item = sel.closest('.reference-item');
                            const extracted = this.extractTextHint(sel.value);
                            item.querySelector('.ref-path-hint').textContent = extracted;
                            const textInput = item.querySelector('.ref-text');
                            if (extracted && !textInput.value.trim()) textInput.value = extracted;
                        };
                    });
                })
                .catch(err => console.warn('[Avatars] Failed to load reference files:', err));
        }

        container.querySelectorAll('.ref-path-hint').forEach(hint => {
            hint.onclick = () => {
                const t = hint.textContent.trim();
                if (t) navigator.clipboard.writeText(t).then(() => App.showToast('已复制: ' + t));
            };
        });

        container.querySelectorAll('.ref-id').forEach(input => {
            input.oninput = () => {
                const idx = input.closest('.reference-item').dataset.idx;
                App.state.currentEditingAvatar.references[idx].id = input.value;
                this.updateDefaultRefDropdown();
            };
        });

        container.querySelectorAll('.remove-ref-btn').forEach(btn => {
            btn.onclick = () => {
                this.syncFromDOM();
                const idx = btn.closest('.reference-item').dataset.idx;
                App.state.currentEditingAvatar.references.splice(idx, 1);
                this.renderReferences();
                this.updateDefaultRefDropdown();
            };
        });
    },

    syncFromDOM() {
        const container = document.getElementById('reference-list-container');
        container.querySelectorAll('.reference-item').forEach(item => {
            const idx = item.dataset.idx;
            const ref = App.state.currentEditingAvatar.references[idx];
            if (!ref) return;
            ref.id = item.querySelector('.ref-id').value;
            ref.name = item.querySelector('.ref-name').value;
            ref.language = item.querySelector('.ref-lang').value;
            ref.audioPath = item.querySelector('.ref-path').value;
            ref.text = item.querySelector('.ref-text').value;

            // Compat for PascalCase (ensure consistency for saving)
            ref.Id = ref.id; ref.Name = ref.name; ref.Language = ref.language;
            ref.AudioPath = ref.audioPath; ref.Text = ref.text;
        });
    },

    updateDefaultRefDropdown() {
        const select = document.getElementById('avatar-form').elements.DefaultReferenceId;
        const refs = App.state.currentEditingAvatar.references || [];
        const current = App.getProp(App.state.currentEditingAvatar, 'defaultReferenceId') || 'default';
        if (refs.length === 0) {
            select.replaceChildren(new Option('default', 'default'));
            return;
        }
        const opts = refs.map(r => {
            const rid = App.getProp(r, 'id') || '';
            const rname = App.getProp(r, 'name') || '';
            const selected = rid === current;
            return new Option(rname || rid, rid, selected, selected);
        });
        select.replaceChildren(...opts);
    },

    extractTextHint(filename) {
        if (!filename) return '';
        return filename.replace(/\.[^.]+$/, '').replace(/^【[^】]*】/, '').trim();
    },

    async save() {
        this.syncFromDOM();
        const form = document.getElementById('avatar-form');
        const elements = form.elements;

        const rawModelId = elements['ModelId']
            ? elements['ModelId'].value.trim()
            : (typeof App.getProp(App.state.currentEditingAvatar, 'modelId') === 'string'
                ? App.getProp(App.state.currentEditingAvatar, 'modelId').trim()
                : '');
        const normalizedModelId = rawModelId || null;
        if (normalizedModelId && !this.isCatalogModelId(normalizedModelId)) {
            App.showToast('ModelId 只能使用内置模型目录 ID（字母、数字、_、-、.），不支持外部路径', 'error');
            return;
        }

        const updated = {
            id: elements['Id'].value,
            name: elements['Name'].value,
            description: elements['Description'].value,
            modelId: normalizedModelId,
            useEngineV2: elements['UseEngineV2'].value === 'null' ? null : (elements['UseEngineV2'].value === 'true'),
            defaultReferenceId: elements['DefaultReferenceId'].value || 'default',
            references: App.state.currentEditingAvatar.references
        };

        const effectiveUseV2 = this.getEditorUseV2();
        const effectiveModelId = updated.modelId || updated.id;
        if (this.isCatalogModelId(effectiveModelId)) {
            const modelEntry = this.getModelCatalogEntry(effectiveModelId, effectiveUseV2);
            const verifyInfo = this.classifyVerification(modelEntry, effectiveUseV2, true);
            if (verifyInfo.state === 'unavailable') {
                const reason = verifyInfo.validationError ? `\n原因: ${verifyInfo.validationError}` : '';
                if (!confirm(`模型校验器当前不可用，无法确认音色 [${updated.id}] 的模型目录是否完整。${reason}\n\n确定仍要保存此音色配置吗？`)) {
                    return;
                }
            } else if (verifyInfo.state === 'fail') {
                if (!confirm(`音色 [${updated.id}] 的模型校验未通过（${verifyInfo.errorCount} 个错误），合成时可能会失败。\n\n确定仍要保存此音色配置吗？`)) {
                    return;
                }
            }
        }

        App.showLoading('正在保存音色并重载配置...');
        try {
            const resp = await fetch('/api/tts/avatars', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(updated)
            });
            if (resp.ok) {
                App.showToast('音色保存成功');
                document.getElementById('avatar-editor').style.display = 'none';
                await App.fetchAll();
            } else {
                const res = await resp.json();
                throw new Error(res.message || '保存失败');
            }
        } catch (e) { App.showToast('保存错误: ' + e.message, 'error'); }
        finally { App.hideLoading(); }
    },

    async handleImportAudio() {
        const avatarId = document.getElementById('edit-avatar-id').value;
        if (!avatarId) return App.showToast('请先选择音色 ID', 'error');

        Converter.openFilePicker('*.wav', async (filePath) => {
            try {
                App.showLoading('正在物理导入音频文件...');
                const targetDir = `resources/avatars/${avatarId}/references`;
                const resp = await fetch(`/api/tts/fs/copy-file?sourcePath=${encodeURIComponent(filePath)}&targetDir=${encodeURIComponent(targetDir)}`, { method: 'POST' });
                if (!resp.ok) throw new Error('物理复制失败');
                
                App.hideLoading();
                App.showToast('文件已成功导入到 references 目录。正在刷新列表...');
                
                // 重新绑定下拉框（刷新文件列表）
                this.bindRefEvents(avatarId);
            } catch (err) { 
                App.hideLoading(); 
                App.showToast('导入失败: ' + err.message, 'error'); 
            }
        });
    },

    async delete(id) {
        if (!confirm(`确定要删除音色 [${id}] 的配置吗？此操作不会删除物理模型文件。`)) return;
        App.showLoading('正在删除音色...');
        try {
            const resp = await fetch(`/api/tts/avatars/${id}`, { method: 'DELETE' });
            if (resp.ok) {
                App.showToast('删除成功');
                await App.fetchAll();
            } else {
                const res = await resp.json();
                throw new Error(res.message || '删除失败');
            }
        } catch (e) { App.showToast('错误: ' + e.message, 'error'); }
        finally { App.hideLoading(); }
    }
};

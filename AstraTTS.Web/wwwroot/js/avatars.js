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

    renderList() {
        const body = document.getElementById('avatar-list-body');
        if (!Array.isArray(App.state.avatars)) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 5;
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
            tr.append(idTd, nameTd, engineTd, refsTd, actionsTd);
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
            App.state.currentEditingAvatar = { id: '', name: '', description: '', useEngineV2: null, defaultReferenceId: 'default', references: [] };
            document.getElementById('editor-title').textContent = '新增音色配置';
            document.getElementById('edit-avatar-is-new').value = 'true';
        }

        const form = document.getElementById('avatar-form');
        form.elements.Name.value = App.getProp(App.state.currentEditingAvatar, 'name') || '';
        form.elements.Description.value = App.getProp(App.state.currentEditingAvatar, 'description') || '';
        const engineFlag = App.getProp(App.state.currentEditingAvatar, 'useEngineV2');
        form.elements.UseEngineV2.value = engineFlag === true ? 'true' : (engineFlag === false ? 'false' : 'null');

        await this.loadIdOptions(App.getProp(App.state.currentEditingAvatar, 'id'), isNew);

        // Events for ID and Engine change
        const engineSelect = form.elements.UseEngineV2;
        const onEngineChange = () => {
            this.loadIdOptions(document.getElementById('edit-avatar-id').value, isNew);
        };
        engineSelect.onchange = onEngineChange;

        const idSelect = document.getElementById('edit-avatar-id');
        idSelect.onchange = () => this.renderReferences();

        this.renderReferences();
        this.updateDefaultRefDropdown();

        editor.style.display = 'block';
        editor.scrollIntoView({ behavior: 'smooth' });
    },

    async loadIdOptions(currentId, isNew) {
        const idSelect = document.getElementById('edit-avatar-id');
        const engineVal = document.getElementById('avatar-form').elements.UseEngineV2.value;
        let useV2 = engineVal === 'null' ? !!App.getProp(App.state.config, 'useEngineV2') : engineVal === 'true';

        try {
            const resp = await fetch(`/api/tts/fs/avatars?useV2=${useV2}`, { cache: 'no-cache' });
            const entries = await resp.json();
            const registeredIds = new Set(App.state.avatars.map(a => App.getProp(a, 'id')));

            const options = [];
            if (isNew) {
                options.push(new Option('— 请选择 —', ''));
            }
            let hasCurrentId = false;
            entries.forEach(e => {
                if (isNew && registeredIds.has(e.id) && e.id !== currentId) return;
                const label = e.id + (e.valid ? ' ✓' : (!e.hasModel ? ' ⚠ 缺少模型' : ' ⚠ 缺少音色目录'));
                const selected = e.id === currentId;
                if (selected) hasCurrentId = true;
                options.push(new Option(label, e.id, selected, selected));
            });

            if (!isNew && currentId && !hasCurrentId) {
                options.unshift(new Option(currentId, currentId, true, true));
            }
            idSelect.replaceChildren(...options);
            idSelect.disabled = !isNew;
        } catch (err) {
            const fallback = currentId
                ? new Option(currentId, currentId, true, true)
                : new Option('加载失败', '');
            idSelect.replaceChildren(fallback);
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

        const updated = {
            id: elements['Id'].value,
            name: elements['Name'].value,
            description: elements['Description'].value,
            useEngineV2: elements['UseEngineV2'].value === 'null' ? null : (elements['UseEngineV2'].value === 'true'),
            defaultReferenceId: elements['DefaultReferenceId'].value || 'default',
            references: App.state.currentEditingAvatar.references
        };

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

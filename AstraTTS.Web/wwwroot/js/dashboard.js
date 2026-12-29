// ============================================================
// AstraTTS WebUI — Dashboard Module
// 仪表盘渲染、运行状态更新
// ============================================================

const Dashboard = {
    updateStatus() {
        const dot = document.querySelector('.status-dot');
        const label = document.getElementById('runtime-status');
        const statusVal = App.state.status ? (App.getProp(App.state.status, 'status') || '') : '';
        const isOnline = statusVal.toLowerCase() === 'online';
        const engineName = App.state.info ? (App.getProp(App.state.info, 'engine') || '') : '';

        dot.classList.toggle('online', isOnline);
        if (isOnline) {
            label.textContent = engineName ? engineName + ' — 引擎在线' : '引擎在线';
        } else {
            label.textContent = '引擎离线';
        }
    },

    update() {
        this.updateStatus();
        if (!App.state.info) return;
        const defaultAvatarId = App.getProp(App.state.config, 'defaultAvatarId')
            || App.getProp(App.state.info, 'defaultAvatarId')
            || App.getProp(App.state.status, 'defaultAvatarId')
            || '--';
        const configV2 = App.getProp(App.state.config, 'useEngineV2');
        let isV2 = null;
        if (typeof configV2 === 'boolean') {
            isV2 = configV2;
        } else {
            const engineText = App.getProp(App.state.info, 'engine')
                || App.getProp(App.state.status, 'engine')
                || '';
            if (/^v2\b/i.test(String(engineText).trim())) isV2 = true;
            else if (/^v1\b/i.test(String(engineText).trim())) isV2 = false;
        }

        document.getElementById('stat-sampling-rate').textContent = App.getProp(App.state.info, 'samplingRate') || '--';
        document.getElementById('stat-engine-type').textContent = App.getProp(App.state.info, 'engine') || '--';
        document.getElementById('stat-avatar-count').textContent = App.state.avatars.length;
        document.getElementById('stat-default-id').textContent = defaultAvatarId;
        document.getElementById('stat-resources-dir').textContent = App.getProp(App.state.config, 'resourcesDir') || '--';
        document.getElementById('stat-v2-enabled').textContent = isV2 === null ? '--' : (isV2 ? '已开启' : '未开启 (V1)');
        const accelEl = document.getElementById('stat-accelerator');
        if (accelEl) {
            if (isV2 === false) {
                accelEl.textContent = '-- (V1 ONNX)';
            } else {
                const accelerator = App.getProp(App.state.info, 'accelerator') || '--';
                const precision = App.getProp(App.state.info, 'vulkanPrecision');
                const device = App.getProp(App.state.info, 'device');
                accelEl.textContent = accelerator
                    + (precision ? ` / ${precision}` : '')
                    + (device ? ` · ${device}` : '');
            }
        }
    }
};

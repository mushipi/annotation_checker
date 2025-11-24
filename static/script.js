// グローバル変数
let annotations = [];
let currentIndex = -1;
let showMask = true;
let showBbox = true;

// 初期化
document.addEventListener('DOMContentLoaded', () => {
    loadAnnotations();
    setupEventListeners();
    loadStatistics();
});

// イベントリスナーのセットアップ
function setupEventListeners() {
    // フィルタ
    document.getElementById('confidence-slider').addEventListener('input', (e) => {
        document.getElementById('confidence-value').textContent = (e.target.value / 100).toFixed(2);
        loadAnnotations();
    });

    document.getElementById('status-filter').addEventListener('change', loadAnnotations);
    document.getElementById('sort-by').addEventListener('change', loadAnnotations);
    document.getElementById('sort-order').addEventListener('change', loadAnnotations);

    // エクスポート
    document.getElementById('export-btn').addEventListener('click', exportResults);

    // モーダル
    document.querySelector('.close').addEventListener('click', closeModal);
    document.getElementById('toggle-mask').addEventListener('click', toggleMask);
    document.getElementById('toggle-bbox').addEventListener('click', toggleBbox);

    // アクションボタン
    document.getElementById('btn-ok').addEventListener('click', () => saveCheck('ok'));
    document.getElementById('btn-ng').addEventListener('click', () => saveCheck('ng'));
    document.getElementById('btn-uncertain').addEventListener('click', () => saveCheck('uncertain'));
    document.getElementById('btn-reannotate').addEventListener('click', reannotateImage);

    // ナビゲーション
    document.getElementById('btn-prev').addEventListener('click', () => navigateModal(-1));
    document.getElementById('btn-next').addEventListener('click', () => navigateModal(1));

    // キーボードショートカット
    document.addEventListener('keydown', handleKeyPress);

    // モーダル外クリックで閉じる
    window.addEventListener('click', (e) => {
        if (e.target.id === 'modal') {
            closeModal();
        }
    });
}

// アノテーション読み込み
async function loadAnnotations() {
    const confidenceMin = document.getElementById('confidence-slider').value / 100;
    const statusFilter = document.getElementById('status-filter').value;
    const sortBy = document.getElementById('sort-by').value;
    const sortOrder = document.getElementById('sort-order').value;

    const params = new URLSearchParams({
        confidence_min: confidenceMin,
        status_filter: statusFilter,
        sort_by: sortBy,
        sort_order: sortOrder
    });

    try {
        const response = await fetch(`/api/annotations?${params}`);
        annotations = await response.json();
        renderGrid();
        loadStatistics();
    } catch (error) {
        console.error('Error loading annotations:', error);
    }
}

// グリッド表示
function renderGrid() {
    const container = document.getElementById('grid-container');
    container.innerHTML = '';

    annotations.forEach((item, index) => {
        const div = document.createElement('div');
        div.className = 'grid-item';
        div.onclick = () => openModal(index);

        const img = document.createElement('img');
        img.className = 'grid-item-image';
        img.src = `/api/overlay/${item.image_id}?thumbnail=true`;
        img.alt = item.image_id;

        const info = document.createElement('div');
        info.className = 'grid-item-info';
        info.innerHTML = `
            <p><strong>ID:</strong> ${item.image_id}</p>
            <p><strong>Confidence:</strong> ${item.confidence.toFixed(2)}</p>
            <p><strong>Time:</strong> ${formatTimestamp(item.timestamp)}</p>
            <p><span class="status-badge status-${item.check_status}">${getStatusLabel(item.check_status)}</span></p>
        `;

        div.appendChild(img);
        div.appendChild(info);
        container.appendChild(div);
    });
}

// モーダルを開く
function openModal(index) {
    currentIndex = index;
    const item = annotations[index];

    document.getElementById('modal').style.display = 'block';
    document.getElementById('modal-image-id').textContent = item.image_id;
    document.getElementById('modal-confidence').textContent = item.confidence.toFixed(2);
    document.getElementById('modal-timestamp').textContent = formatTimestamp(item.timestamp);
    document.getElementById('modal-comment-input').value = item.comment || '';
    document.getElementById('modal-json-data').textContent = JSON.stringify(item, null, 2);

    // Reset re-annotation UI
    document.getElementById('modal-prompt-input').value = '';
    document.getElementById('reannotate-status').textContent = '';

    updateModalImage();
}

// モーダル画像更新
function updateModalImage() {
    const item = annotations[currentIndex];
    const timestamp = new Date().getTime(); // キャッシュ回避用
    const url = `/api/overlay/${item.image_id}?show_mask=${showMask}&show_bbox=${showBbox}&t=${timestamp}`;

    // 画像切り替えを視覚的に反映させるために一度クリア（またはローディング表示）
    const imgElement = document.getElementById('modal-image');
    // imgElement.src = ''; // チラつきが気になる場合はコメントアウトするか、プレースホルダー画像を設定
    imgElement.src = url;
}

// モーダルを閉じる
function closeModal() {
    document.getElementById('modal').style.display = 'none';
}

// マスク表示切り替え
function toggleMask() {
    showMask = !showMask;
    document.getElementById('toggle-mask').classList.toggle('active');
    updateModalImage();
}

// bbox表示切り替え
function toggleBbox() {
    showBbox = !showBbox;
    document.getElementById('toggle-bbox').classList.toggle('active');
    updateModalImage();
}

// チェック結果保存
function saveCheck(status) {
    const item = annotations[currentIndex];
    const comment = document.getElementById('modal-comment-input').value;

    // 1. ローカル状態を即時更新 (Optimistic Update)
    item.check_status = status;
    item.comment = comment;

    // 2. グリッド表示の更新 (DOM操作)
    const gridItems = document.getElementsByClassName('grid-item');
    if (gridItems[currentIndex]) {
        const badge = gridItems[currentIndex].querySelector('.status-badge');
        if (badge) {
            badge.className = `status-badge status-${status}`;
            badge.textContent = getStatusLabel(status);
        }
    }

    // 3. バックグラウンドでAPI送信 (Fire and Forget)
    fetch('/api/check', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            image_id: item.image_id,
            status: status,
            comment: comment
        })
    }).catch(error => {
        console.error('Error saving check in background:', error);
    });

    // 4. 即時移動
    if (currentIndex < annotations.length - 1) {
        navigateModal(1);
    } else {
        closeModal();
    }

    // 統計情報の更新（簡易的）
    loadStatistics();
}

// モーダルナビゲーション
function navigateModal(direction) {
    const newIndex = currentIndex + direction;
    if (newIndex >= 0 && newIndex < annotations.length) {
        openModal(newIndex);
    }
}

// キーボードショートカット
function handleKeyPress(e) {
    const modal = document.getElementById('modal');
    if (modal.style.display !== 'block') return;

    switch (e.key.toLowerCase()) {
        case 'o':
            saveCheck('ok');
            break;
        case 'n':
            saveCheck('ng');
            break;
        case 'u':
            saveCheck('uncertain');
            break;
        case 'arrowleft':
            navigateModal(-1);
            break;
        case 'arrowright':
            navigateModal(1);
            break;
        case 'escape':
            closeModal();
            break;
    }
}

// 統計情報読み込み
async function loadStatistics() {
    try {
        const response = await fetch('/api/statistics');
        const stats = await response.json();

        document.getElementById('total-count').textContent = stats.total;
        document.getElementById('ok-count').textContent = stats.ok;
        document.getElementById('ng-count').textContent = stats.ng;
        document.getElementById('uncertain-count').textContent = stats.uncertain;
        document.getElementById('unchecked-count').textContent = stats.unchecked;
        document.getElementById('progress').textContent = (stats.progress * 100).toFixed(1) + '%';
    } catch (error) {
        console.error('Error loading statistics:', error);
    }
}

// 再アノテーション実行
async function reannotateImage() {
    const item = annotations[currentIndex];
    const btn = document.getElementById('btn-reannotate');
    const promptInput = document.getElementById('modal-prompt-input');
    const statusDisplay = document.getElementById('reannotate-status');

    const prompt = promptInput.value.trim();

    if (!confirm(`画像ID: ${item.image_id} の再アノテーションを実行しますか？\n（数秒かかる場合があります）`)) {
        return;
    }

    btn.disabled = true;
    btn.textContent = "実行中...";
    statusDisplay.textContent = "処理中...";
    statusDisplay.style.color = "#666";

    try {
        const response = await fetch('/api/reannotate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image_id: item.image_id,
                prompt: prompt || null
            })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || 'Re-annotation failed');
        }

        if (!result.success) {
            // 成功したがオブジェクトが見つからなかった場合など
            statusDisplay.textContent = result.message;
            statusDisplay.style.color = "#d9534f"; // Red
            alert(result.message);
            return;
        }

        const newData = result.data;

        // ローカルデータを更新
        Object.assign(item, newData);
        item.check_status = 'unchecked'; // Reset status

        // UI更新
        document.getElementById('modal-confidence').textContent = item.confidence.toFixed(2);
        document.getElementById('modal-timestamp').textContent = formatTimestamp(item.timestamp);
        document.getElementById('modal-json-data').textContent = JSON.stringify(item, null, 2);

        // ステータス表示更新
        statusDisplay.textContent = result.message;
        statusDisplay.style.color = "#5cb85c"; // Green

        // 画像更新 (キャッシュ回避パラメータを更新)
        updateModalImage();

        // グリッド更新 (現在のアイテムだけ)
        const gridItems = document.getElementsByClassName('grid-item');
        if (gridItems[currentIndex]) {
            const badge = gridItems[currentIndex].querySelector('.status-badge');
            if (badge) {
                badge.className = `status-badge status-unchecked`;
                badge.textContent = getStatusLabel('unchecked');
            }
        }

    } catch (error) {
        console.error('Error re-annotating:', error);
        statusDisplay.textContent = `エラー: ${error.message}`;
        statusDisplay.style.color = "#d9534f"; // Red
        alert(`再アノテーションに失敗しました: ${error.message}`);
    } finally {
        btn.disabled = false;
        btn.textContent = "再アノテーション";
    }
}

// 結果エクスポート
function exportResults() {
    window.location.href = '/api/export';
}

// ユーティリティ関数
function formatTimestamp(timestamp) {
    const date = new Date(timestamp);
    return date.toLocaleString('ja-JP');
}

function getStatusLabel(status) {
    const labels = {
        'unchecked': '未確認',
        'ok': 'OK',
        'ng': 'NG',
        'uncertain': '要確認'
    };
    return labels[status] || '未確認';
}

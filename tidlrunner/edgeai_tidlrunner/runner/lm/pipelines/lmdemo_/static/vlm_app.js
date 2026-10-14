/**
 * VLM Inference Server - Frontend Logic
 * Handles drag-and-drop image upload, gallery management, and VLM chat
 * Supports multi-image selection for VLM inference
 */

const state = {
    selectedImages: [],        // Array of currently selected image objects (multi-select)
    galleryImages: [],         // Array of gallery image objects
    currentModel: null,        // Loaded VLM model path
    modelLoaded: false,        // Model loading status
    isGenerating: false,       // Generation in progress
    maxSelectedImages: 4,      // Maximum number of images that can be selected
    currentSettings: {
        max_tokens: 1024,
        temperature: 0.6,
        top_k: 50,
        top_p: 0.95,
        repetition_penalty: 1.1
    }
};

// DOM Elements
let elements = {};

function initializeElements() {
    console.log('[ELEMENTS] Initializing DOM element references...');
    elements = {
        // Chat elements
        chatContainer: document.getElementById('chat-container'),
        userInput: document.getElementById('user-input'),
        sendBtn: document.getElementById('send-btn'),
        sendText: document.getElementById('send-text'),
        sendIcon: document.getElementById('send-icon'),
        stats: document.getElementById('stats'),
        
        // Image elements
        dropZone: document.getElementById('drop-zone'),
        fileInput: document.getElementById('file-input'),
        selectedImagesPreview: document.getElementById('selected-images-preview'),
        selectedImagesContainer: document.getElementById('selected-images-container'),
        selectionInfo: document.getElementById('selection-info'),
        clearSelectionBtn: document.getElementById('clear-selection-btn'),
        galleryGrid: document.getElementById('gallery-grid'),
        galleryCount: document.getElementById('gallery-count'),
        noImagesText: document.getElementById('no-images-text'),
        
        // Model elements
        modelSelect: document.getElementById('model-select'),
        loadModelBtn: document.getElementById('load-model-btn'),
        modelStatus: document.getElementById('model-status'),
        
        // Settings elements
        maxTokens: document.getElementById('max-tokens'),
        temperature: document.getElementById('temperature'),
        topK: document.getElementById('top-k'),
        topP: document.getElementById('top-p'),
        repPenalty: document.getElementById('rep-penalty'),
        maxTokensValue: document.getElementById('max-tokens-value'),
        temperatureValue: document.getElementById('temperature-value'),
        topKValue: document.getElementById('top-k-value'),
        topPValue: document.getElementById('top-p-value'),
        repPenaltyValue: document.getElementById('rep-penalty-value'),
        
        // Status
        status: document.getElementById('status-text')
    };
    
    // Verify critical elements
    const critical = ['chatContainer', 'dropZone', 'fileInput', 'userInput', 'sendBtn', 'status'];
    const missing = critical.filter(key => !elements[key]);
    
    if (missing.length > 0) {
        console.error('[ELEMENTS] Missing critical elements:', missing);
        return false;
    }
    
    console.log('[ELEMENTS] All elements initialized successfully');
    return true;
}

// ============================================================================
// INITIALIZATION
// ============================================================================

async function init() {
    console.log('[INIT] Starting initialization...');
    
    try {
        if (!initializeElements()) {
            throw new Error('Failed to initialize DOM elements');
        }
        
        setupEventListeners();
        setupDragAndDrop();
        updateSettingsDisplay();
        
        // Non-blocking network calls
        await Promise.allSettled([
            checkHealth(),
            loadModels(),
            loadGallery()
        ]);
        
        console.log('[INIT] Initialization complete');
        updateUIState();
        
    } catch (error) {
        console.error('[INIT] Error:', error);
        if (elements.status) {
            elements.status.textContent = 'Initialization Failed';
        }
    }
}

function setupEventListeners() {
    // Model selection
    elements.modelSelect.addEventListener('change', (e) => {
        elements.loadModelBtn.disabled = !e.target.value;
    });
    elements.loadModelBtn.addEventListener('click', handleLoadModel);
    
    // Chat
    elements.sendBtn.addEventListener('click', handleSend);
    elements.userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });
    
    // Image
    elements.clearSelectionBtn.addEventListener('click', clearSelectedImages);
    elements.fileInput.addEventListener('change', handleFileSelect);
    
    // Settings
    elements.maxTokens.addEventListener('input', (e) => {
        state.currentSettings.max_tokens = parseInt(e.target.value);
        elements.maxTokensValue.textContent = e.target.value;
    });
    elements.temperature.addEventListener('input', (e) => {
        state.currentSettings.temperature = parseFloat(e.target.value);
        elements.temperatureValue.textContent = e.target.value;
    });
    elements.topK.addEventListener('input', (e) => {
        state.currentSettings.top_k = parseInt(e.target.value);
        elements.topKValue.textContent = e.target.value;
    });
    elements.topP.addEventListener('input', (e) => {
        state.currentSettings.top_p = parseFloat(e.target.value);
        elements.topPValue.textContent = e.target.value;
    });
    elements.repPenalty.addEventListener('input', (e) => {
        state.currentSettings.repetition_penalty = parseFloat(e.target.value);
        elements.repPenaltyValue.textContent = e.target.value;
    });
}

function setupDragAndDrop() {
    const dropZone = elements.dropZone;
    
    // Prevent default drag behaviors
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
        document.body.addEventListener(eventName, preventDefaults, false);
    });
    
    // Highlight drop zone
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.add('drag-over');
        }, false);
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            dropZone.classList.remove('drag-over');
        }, false);
    });
    
    // Handle drop
    dropZone.addEventListener('drop', handleDrop, false);
    
    // Handle click to browse
    dropZone.addEventListener('click', () => {
        elements.fileInput.click();
    });
}

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

// ============================================================================
// API CALLS
// ============================================================================

async function checkHealth() {
    try {
        const response = await fetch('/api/health', { 
            signal: AbortSignal.timeout(3000) 
        });
        const data = await response.json();
        
        if (data.status === 'healthy') {
            elements.status.textContent = 'Connected';
            if (data.model_loaded) {
                state.modelLoaded = true;
                state.currentModel = data.current_model;
            }
        }
    } catch (error) {
        console.warn('[HEALTH] Check failed:', error.message);
        elements.status.textContent = 'Server Unreachable';
    }
}

async function loadModels() {
    try {
        const response = await fetch('/api/models', {
            signal: AbortSignal.timeout(3000)
        });
        const data = await response.json();
        
        if (data.models && data.models.length > 0) {
            elements.modelSelect.innerHTML = '<option value="">Select a model...</option>';
            data.models.forEach(model => {
                const option = document.createElement('option');
                option.value = model.path;
                option.textContent = model.name;
                elements.modelSelect.appendChild(option);
            });
            console.log(`[MODELS] Loaded ${data.models.length} models`);
        } else {
            elements.modelSelect.innerHTML = '<option value="">No models found</option>';
        }
    } catch (error) {
        console.warn('[MODELS] Failed to load:', error.message);
        elements.modelSelect.innerHTML = '<option value="">Error loading models</option>';
    }
}

async function loadGallery() {
    try {
        const response = await fetch('/api/gallery', {
            signal: AbortSignal.timeout(3000)
        });
        const data = await response.json();
        
        state.galleryImages = data.images || [];
        renderGallery();
        console.log(`[GALLERY] Loaded ${state.galleryImages.length} images`);
    } catch (error) {
        console.warn('[GALLERY] Failed to load:', error.message);
    }
}

async function handleLoadModel() {
    const modelPath = elements.modelSelect.value;
    if (!modelPath) return;
    
    elements.modelStatus.className = 'model-status loading';
    elements.modelStatus.textContent = '⏳ Loading model...';
    elements.loadModelBtn.disabled = true;
    
    try {
        const response = await fetch('/api/load_model', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ model_path: modelPath })
        });
        
        const data = await response.json();
        
        if (response.ok && data.status === 'success') {
            state.currentModel = modelPath;
            state.modelLoaded = true;
            
            elements.modelStatus.className = 'model-status success';
            elements.modelStatus.textContent = '✓ Model loaded successfully';
            elements.loadModelBtn.disabled = false;
            
            updateUIState();
            clearChat();
            addMessage('Model loaded! Select an image and ask questions about it.', 'system');
        } else {
            throw new Error(data.error || 'Failed to load model');
        }
    } catch (error) {
        console.error('[MODEL] Load failed:', error);
        elements.modelStatus.className = 'model-status error';
        elements.modelStatus.textContent = '✗ ' + error.message;
        elements.loadModelBtn.disabled = false;
    }
}

// ============================================================================
// IMAGE HANDLING
// ============================================================================

function handleDrop(e) {
    const dt = e.dataTransfer;
    
    // Check if files are available
    if (!dt || !dt.files || dt.files.length === 0) {
        // Try to get items (for some browsers)
        if (dt && dt.items && dt.items.length > 0) {
            const item = dt.items[0];
            if (item.kind === 'file') {
                const file = item.getAsFile();
                if (file) {
                    handleImageFile(file);
                    return;
                }
            }
        }
        
        // Show helpful error message
        showError('Could not access dropped file. Please use the "click to browse" option instead.');
        return;
    }
    
    handleImageFile(dt.files[0]);
}

function handleFileSelect(e) {
    const files = e.target.files;
    if (files.length > 0) {
        handleImageFile(files[0]);
    }
    // Reset input so same file can be selected again
    e.target.value = '';
}

async function handleImageFile(file) {
    // Validate file type
    const validTypes = ['image/jpeg', 'image/png', 'image/webp'];
    if (!validTypes.includes(file.type)) {
        showError('Invalid image format. Please use JPEG, PNG, or WebP.');
        return;
    }
    
    // Validate file size (10MB)
    if (file.size > 10 * 1024 * 1024) {
        showError('Image too large. Maximum size is 10MB.');
        return;
    }
    
    // Show upload progress
    elements.dropZone.classList.add('uploading');
    
    try {
        const formData = new FormData();
        formData.append('file', file);
        
        const response = await fetch('/api/upload_image', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok && data.status === 'success') {
            // Add to gallery
            const imageInfo = {
                id: data.image_id,
                url: data.url,
                thumbnail_url: data.thumbnail_url,
                filename: data.filename,
                size: data.size
            };
            
            state.galleryImages.push(imageInfo);
            renderGallery();
            
            // Add the uploaded image to selection (if not at max)
            addToSelection(imageInfo);
            
            console.log('[UPLOAD] Image uploaded:', data.image_id);
        } else {
            throw new Error(data.error || 'Upload failed');
        }
    } catch (error) {
        console.error('[UPLOAD] Error:', error);
        showError('Failed to upload image: ' + error.message);
    } finally {
        elements.dropZone.classList.remove('uploading');
    }
}

function isImageSelected(imageId) {
    return state.selectedImages.some(img => img.id === imageId);
}

function addToSelection(imageInfo) {
    // Check if already selected
    if (isImageSelected(imageInfo.id)) {
        return;
    }
    
    // Check max limit
    if (state.selectedImages.length >= state.maxSelectedImages) {
        showError(`Maximum ${state.maxSelectedImages} images can be selected`);
        return;
    }
    
    state.selectedImages.push(imageInfo);
    updateSelectionUI();
    updateUIState();
}

function removeFromSelection(imageId) {
    state.selectedImages = state.selectedImages.filter(img => img.id !== imageId);
    updateSelectionUI();
    updateUIState();
}

function toggleImageSelection(imageInfo) {
    if (isImageSelected(imageInfo.id)) {
        removeFromSelection(imageInfo.id);
    } else {
        addToSelection(imageInfo);
    }
}

function clearSelectedImages() {
    state.selectedImages = [];
    updateSelectionUI();
    updateUIState();
}

function updateSelectionUI() {
    const container = elements.selectedImagesPreview;
    
    if (state.selectedImages.length === 0) {
        container.innerHTML = '<span class="placeholder">No images selected</span>';
        elements.selectionInfo.textContent = '';
        elements.clearSelectionBtn.disabled = true;
    } else {
        // Create thumbnail strip for selected images
        container.innerHTML = state.selectedImages.map((img, index) => `
            <div class="selected-image-thumb" data-id="${img.id}" title="${img.filename}">
                <img src="${img.thumbnail_url}" alt="${img.filename}">
                <button class="remove-btn" data-index="${index}" title="Remove">✕</button>
                <span class="image-number">${index + 1}</span>
            </div>
        `).join('');
        
        // Add click handlers for remove buttons
        container.querySelectorAll('.remove-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const id = btn.parentElement.dataset.id;
                removeFromSelection(id);
            });
        });
        
        // Update info text
        const totalSize = state.selectedImages.reduce((sum, img) => sum + img.size, 0);
        const sizeKB = Math.round(totalSize / 1024);
        elements.selectionInfo.textContent = `${state.selectedImages.length} image${state.selectedImages.length > 1 ? 's' : ''} (${sizeKB} KB)`;
        elements.clearSelectionBtn.disabled = false;
    }
    
    // Update gallery selection indicators
    document.querySelectorAll('.gallery-item').forEach(item => {
        const isSelected = isImageSelected(item.dataset.id);
        item.classList.toggle('selected', isSelected);
        
        // Update checkbox state
        const checkbox = item.querySelector('.select-checkbox');
        if (checkbox) {
            checkbox.checked = isSelected;
        }
    });
}

function renderGallery() {
    const grid = elements.galleryGrid;
    
    // Update count
    elements.galleryCount.textContent = state.galleryImages.length > 0 
        ? `(${state.galleryImages.length})` 
        : '';
    
    // Show/hide no images text
    elements.noImagesText.style.display = state.galleryImages.length === 0 ? 'block' : 'none';
    
    // Clear existing items (except no-images text)
    const existingItems = grid.querySelectorAll('.gallery-item');
    existingItems.forEach(item => item.remove());
    
    // Add gallery items
    state.galleryImages.forEach(img => {
        const item = document.createElement('div');
        item.className = 'gallery-item';
        item.dataset.id = img.id;
        
        const isSelected = isImageSelected(img.id);
        if (isSelected) {
            item.classList.add('selected');
        }
        
        item.innerHTML = `
            <div class="checkbox-container">
                <input type="checkbox" class="select-checkbox" ${isSelected ? 'checked' : ''}>
            </div>
            <img src="${img.thumbnail_url}" alt="${img.filename}" title="${img.filename}">
            <button class="delete-btn" title="Delete image">✕</button>
        `;
        
        // Click on checkbox to toggle selection
        const checkbox = item.querySelector('.select-checkbox');
        checkbox.addEventListener('click', (e) => {
            e.stopPropagation();
            toggleImageSelection(img);
        });
        
        // Click on image to toggle selection
        item.addEventListener('click', (e) => {
            if (!e.target.classList.contains('delete-btn') && !e.target.classList.contains('select-checkbox')) {
                toggleImageSelection(img);
            }
        });
        
        // Delete button
        item.querySelector('.delete-btn').addEventListener('click', (e) => {
            e.stopPropagation();
            deleteImage(img.id);
        });
        
        grid.appendChild(item);
    });
}

async function deleteImage(imageId) {
    try {
        const response = await fetch(`/api/gallery/${imageId}`, {
            method: 'DELETE'
        });
        
        if (response.ok) {
            // Remove from state
            state.galleryImages = state.galleryImages.filter(img => img.id !== imageId);
            
            // Remove from selection if selected
            if (isImageSelected(imageId)) {
                removeFromSelection(imageId);
            }
            
            renderGallery();
            console.log('[GALLERY] Deleted image:', imageId);
        } else {
            const data = await response.json();
            throw new Error(data.error || 'Delete failed');
        }
    } catch (error) {
        console.error('[GALLERY] Delete error:', error);
        showError('Failed to delete image: ' + error.message);
    }
}

// ============================================================================
// CHAT HANDLING
// ============================================================================

async function handleSend() {
    const message = elements.userInput.value.trim();
    
    if (!message) return;
    if (state.isGenerating) return;
    
    if (state.selectedImages.length === 0) {
        showError('Please select or upload at least one image');
        return;
    }
    
    if (!state.modelLoaded) {
        showError('Please load a model first');
        return;
    }
    
    elements.userInput.value = '';
    
    // Add user message with image previews (show all selected images)
    const thumbnailUrls = state.selectedImages.map(img => img.thumbnail_url);
    addMessageWithImages(message, 'user', thumbnailUrls);
    
    // Show loading indicator with spinner
    const numImages = state.selectedImages.length;
    const loadingText = numImages > 1
        ? `Processing ${numImages} images...`
        : 'Processing image...';
    const loadingId = addLoadingIndicator(loadingText);
    
    state.isGenerating = true;
    updateSendButton(true);
    
    let messageId = null;
    let contentElement = null;
    let firstTokenReceived = false;
    
    try {
        // Send all selected image IDs
        const imageIds = state.selectedImages.map(img => img.id);
        
        const response = await fetch('/api/vlm_chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: message,
                image_ids: imageIds,
                ...state.currentSettings
            })
        });
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || `HTTP error ${response.status}`);
        }
        
        // Stream response with timeout handling
        let fullText = '';
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        const INITIAL_TIMEOUT_MS = 300000; // 5 minute timeout for first token (includes image processing)
        const READ_TIMEOUT_MS = 120000; // 2 minute timeout between subsequent chunks
        let tokenCount = 0;
        
        while (true) {
            // Use longer timeout for first token (image processing takes time)
            const currentTimeout = firstTokenReceived ? READ_TIMEOUT_MS : INITIAL_TIMEOUT_MS;
            
            // Create timeout with separate ID tracking
            let currentTimeoutId = null;
            const timeoutPromise = new Promise((_, reject) => {
                currentTimeoutId = setTimeout(() => {
                    const msg = firstTokenReceived
                        ? 'Stream read timeout - no data received for 2 minutes'
                        : 'Initial processing timeout - image processing took longer than 5 minutes';
                    reject(new Error(msg));
                }, currentTimeout);
            });
            
            try {
                // Race between read and timeout
                const readPromise = reader.read();
                const result = await Promise.race([readPromise, timeoutPromise]);
                
                // Clear timeout on successful read
                if (currentTimeoutId) {
                    clearTimeout(currentTimeoutId);
                }
                
                const { done, value } = result;
                if (done) {
                    console.log(`[STREAM] Complete: ${tokenCount} chunks received`);
                    break;
                }
                
                const chunk = decoder.decode(value, { stream: true });
                tokenCount++;
                
                // On first token, remove loading indicator and create message
                if (!firstTokenReceived) {
                    firstTokenReceived = true;
                    console.log('[STREAM] First token received, image processing complete');
                    removeLoadingIndicator(loadingId);
                    
                    // Create assistant message
                    messageId = addMessage('', 'assistant');
                    const messageElement = document.getElementById(messageId);
                    contentElement = messageElement.querySelector('.message-content');
                }
                
                fullText += chunk;
                
                // Update content
                if (contentElement) {
                    contentElement.innerHTML = sanitizeForMath(fullText);
                    scrollToBottom();
                }
                
                // Log progress every 100 tokens
                if (tokenCount % 100 === 0) {
                    console.log(`[STREAM] Received ${tokenCount} chunks`);
                }
            } catch (timeoutError) {
                // Clear timeout and cancel reader on timeout
                if (currentTimeoutId) {
                    clearTimeout(currentTimeoutId);
                }
                console.error('[STREAM] Timeout error:', timeoutError);
                try {
                    await reader.cancel();
                } catch (cancelError) {
                    console.warn('[STREAM] Error canceling reader:', cancelError);
                }
                throw timeoutError;
            }
        }
        
        // If no tokens were received, remove loading and show empty message
        if (!firstTokenReceived) {
            removeLoadingIndicator(loadingId);
            messageId = addMessage('(No response generated)', 'assistant');
            const messageElement = document.getElementById(messageId);
            contentElement = messageElement.querySelector('.message-content');
        }
        
        // Final math rendering
        if (contentElement) {
            await renderMath(contentElement);
        }
        
        // Fetch and display stats
        try {
            const statsResponse = await fetch('/api/stats');
            if (statsResponse.ok) {
                const statsData = await statsResponse.json();
                if (statsData.inference && statsData.inference.token_count > 0 && contentElement) {
                    const { token_count, elapsed_time, tokens_per_sec, vision_time } = statsData.inference;
                    
                    const statsBadge = document.createElement('div');
                    statsBadge.className = 'stats-badge';
                    statsBadge.textContent = `${token_count} tokens • ${elapsed_time.toFixed(2)}s • ${tokens_per_sec.toFixed(2)} tok/s • Vision: ${vision_time.toFixed(3)}s`;
                    contentElement.appendChild(statsBadge);
                    
                    elements.stats.innerHTML = `Last: <span class="tok-value">${tokens_per_sec.toFixed(2)} tok/s</span>`;
                }
            }
        } catch (e) {
            console.warn('[STATS] Failed to fetch:', e);
        }
        
    } catch (error) {
        console.error('[CHAT] Error:', error);
        removeLoadingIndicator(loadingId);
        showError('Failed to generate response: ' + error.message);
    } finally {
        state.isGenerating = false;
        updateSendButton(false);
    }
}

function addMessage(text, type) {
    const messageId = `msg-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    const messageDiv = document.createElement('div');
    messageDiv.id = messageId;
    messageDiv.className = `message ${type}`;
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.textContent = text;
    
    messageDiv.appendChild(contentDiv);
    elements.chatContainer.appendChild(messageDiv);
    
    scrollToBottom();
    return messageId;
}

function addMessageWithImages(text, type, imageUrls) {
    const messageId = `msg-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    const messageDiv = document.createElement('div');
    messageDiv.id = messageId;
    messageDiv.className = `message ${type}`;
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content with-images';
    
    if (imageUrls && imageUrls.length > 0) {
        const imgDiv = document.createElement('div');
        imgDiv.className = 'message-images-container';
        imgDiv.innerHTML = imageUrls.map((url, i) =>
            `<img src="${url}" alt="Image ${i + 1}" class="message-image-preview" title="Image ${i + 1}">`
        ).join('');
        contentDiv.appendChild(imgDiv);
    }
    
    const textDiv = document.createElement('div');
    textDiv.className = 'message-text';
    textDiv.textContent = text;
    contentDiv.appendChild(textDiv);
    
    messageDiv.appendChild(contentDiv);
    elements.chatContainer.appendChild(messageDiv);
    
    scrollToBottom();
    return messageId;
}

// Keep backward compatibility
function addMessageWithImage(text, type, imageUrl) {
    return addMessageWithImages(text, type, imageUrl ? [imageUrl] : []);
}

function addTypingIndicator() {
    const indicatorId = `typing-${Date.now()}`;
    const messageDiv = document.createElement('div');
    messageDiv.id = indicatorId;
    messageDiv.className = 'message assistant';
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    
    const typingDiv = document.createElement('div');
    typingDiv.className = 'typing-indicator';
    typingDiv.innerHTML = '<span></span><span></span><span></span>';
    
    contentDiv.appendChild(typingDiv);
    messageDiv.appendChild(contentDiv);
    elements.chatContainer.appendChild(messageDiv);
    
    scrollToBottom();
    return indicatorId;
}

function addLoadingIndicator(text = 'Processing images...') {
    const indicatorId = `loading-${Date.now()}`;
    const messageDiv = document.createElement('div');
    messageDiv.id = indicatorId;
    messageDiv.className = 'message assistant';
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    
    const loadingDiv = document.createElement('div');
    loadingDiv.className = 'loading-indicator';
    loadingDiv.innerHTML = `
        <div class="loading-spinner"></div>
        <span class="loading-text">${text}</span>
    `;
    
    contentDiv.appendChild(loadingDiv);
    messageDiv.appendChild(contentDiv);
    elements.chatContainer.appendChild(messageDiv);
    
    scrollToBottom();
    return indicatorId;
}

function updateLoadingIndicator(indicatorId, text) {
    const indicator = document.getElementById(indicatorId);
    if (indicator) {
        const textElement = indicator.querySelector('.loading-text');
        if (textElement) {
            textElement.textContent = text;
        }
    }
}

function removeLoadingIndicator(indicatorId) {
    const indicator = document.getElementById(indicatorId);
    if (indicator) {
        indicator.remove();
    }
}

function removeTypingIndicator(indicatorId) {
    const indicator = document.getElementById(indicatorId);
    if (indicator) {
        indicator.remove();
    }
}

function clearChat() {
    elements.chatContainer.innerHTML = '';
}

// ============================================================================
// UI HELPERS
// ============================================================================

function updateUIState() {
    const canChat = state.modelLoaded && state.selectedImages.length > 0;
    
    elements.userInput.disabled = !canChat;
    elements.sendBtn.disabled = !canChat;
    
    if (canChat) {
        const imageCount = state.selectedImages.length;
        elements.userInput.placeholder = `Ask about ${imageCount} image${imageCount > 1 ? 's' : ''}... (Enter to send)`;
    } else if (!state.modelLoaded) {
        elements.userInput.placeholder = 'Please load a model first...';
    } else if (state.selectedImages.length === 0) {
        elements.userInput.placeholder = 'Please select or upload an image first...';
    }
}

function updateSendButton(isGenerating) {
    if (isGenerating) {
        elements.sendBtn.disabled = true;
        elements.sendText.textContent = 'Generating...';
        elements.sendIcon.textContent = '⏳';
    } else {
        elements.sendBtn.disabled = !state.modelLoaded || state.selectedImages.length === 0;
        elements.sendText.textContent = 'Send';
        elements.sendIcon.textContent = '📤';
    }
}

function updateSettingsDisplay() {
    elements.maxTokens.value = state.currentSettings.max_tokens;
    elements.maxTokensValue.textContent = state.currentSettings.max_tokens;
    
    elements.temperature.value = state.currentSettings.temperature;
    elements.temperatureValue.textContent = state.currentSettings.temperature;
    
    elements.topK.value = state.currentSettings.top_k;
    elements.topKValue.textContent = state.currentSettings.top_k;
    
    elements.topP.value = state.currentSettings.top_p;
    elements.topPValue.textContent = state.currentSettings.top_p;
    
    elements.repPenalty.value = state.currentSettings.repetition_penalty;
    elements.repPenaltyValue.textContent = state.currentSettings.repetition_penalty;
}

function scrollToBottom() {
    elements.chatContainer.scrollTop = elements.chatContainer.scrollHeight;
}

function showError(message) {
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-message';
    errorDiv.textContent = '❌ ' + message;
    elements.chatContainer.appendChild(errorDiv);
    scrollToBottom();
    
    setTimeout(() => errorDiv.remove(), 5000);
}

// ============================================================================
// TEXT PROCESSING
// ============================================================================

function sanitizeForMath(text) {
    // Escape dangerous HTML
    let sanitized = text
        .replace(/&/g, '&amp;')
        .replace(/<script/gi, '&lt;script')
        .replace(/<\/script/gi, '&lt;/script')
        .replace(/<iframe/gi, '&lt;iframe');
    
    // Code blocks
    sanitized = sanitized.replace(/```([^`]+?)```/g, '<pre><code>$1</code></pre>');
    
    // Bold
    sanitized = sanitized.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    sanitized = sanitized.replace(/__(.+?)__/g, '<strong>$1</strong>');
    
    // Italic
    sanitized = sanitized.replace(/\*([^*\$]+?)\*/g, '<em>$1</em>');
    sanitized = sanitized.replace(/_([^_\$]+?)_/g, '<em>$1</em>');
    
    // Inline code
    sanitized = sanitized.replace(/`([^`]+?)`/g, '<code>$1</code>');
    
    // Paragraphs
    sanitized = sanitized.replace(/\n\n+/g, '<br><br>');
    sanitized = sanitized.replace(/\n/g, '<br>');
    
    return sanitized;
}

async function renderMath(element) {
    if (window.MathJax && window.MathJax.typesetPromise) {
        try {
            await window.MathJax.typesetPromise([element]);
        } catch (error) {
            console.warn('[MATH] Rendering error:', error);
        }
    }
}

// ============================================================================
// BOOTSTRAP
// ============================================================================

console.log('[BOOTSTRAP] Script loaded');

function safeInit() {
    setTimeout(() => {
        init().catch(error => {
            console.error('[BOOTSTRAP] Init failed:', error);
        });
    }, 100);
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', safeInit);
} else {
    safeInit();
}
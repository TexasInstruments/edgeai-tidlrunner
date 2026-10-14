/**
 * LLM Inference Server - Frontend Logic
 * Sidebar layout with model loading requirement
 */

const state = {
    models: [],
    presets: [],
    currentModel: null,
    modelLoaded: false,
    isGenerating: false,
    currentSettings: {
        max_tokens: 2048,
        temperature: 0.3,
        top_k: 30,
        top_p: 0.95,
        repetition_penalty: 1.1
    },
    statsInterval: null
};

// Default preset values (same as initial state)
const DEFAULT_PRESET = {
    temperature: 0.3,
    top_k: 30,
    top_p: 0.95,
    repetition_penalty: 1.1
};

// Elements will be initialized after DOM is ready
let elements = {};

function initializeElements() {
    console.log('[ELEMENTS] Initializing DOM element references...');
    elements = {
        chatContainer: document.getElementById('chat-container'),
        modelSelect: document.getElementById('model-select'),
        loadModelBtn: document.getElementById('load-model-btn'),
        modelStatus: document.getElementById('model-status'),
        presetSelect: document.getElementById('preset-select'),
        userInput: document.getElementById('user-input'),
        sendBtn: document.getElementById('send-btn'),
        sendText: document.getElementById('send-text'),
        sendIcon: document.getElementById('send-icon'),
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
        status: document.getElementById('status-text'),
        stats: document.getElementById('stats')
    };
    
    // Verify all critical elements exist
    const missing = [];
    const critical = ['chatContainer', 'modelSelect', 'loadModelBtn', 'userInput', 'sendBtn', 'status'];
    for (const key of critical) {
        if (!elements[key]) {
            missing.push(key);
        }
    }
    
    if (missing.length > 0) {
        console.error('[ELEMENTS] ✗ Missing critical elements:', missing);
        return false;
    }
    
    console.log('[ELEMENTS] ✓ All elements initialized successfully');
    return true;
}

async function init() {
    console.log('[INIT] Starting initialization...');
    console.log('[INIT] Document ready state:', document.readyState);
    
    try {
        // Step 1: Initialize DOM elements with retry
        console.log('[INIT] Step 1: Initializing DOM elements...');
        if (!initializeElements()) {
            throw new Error('Failed to initialize DOM elements');
        }
        
        // Step 2: Setup event listeners
        console.log('[INIT] Step 2: Setting up event listeners...');
        setupEventListeners();
        console.log('[INIT] ✓ Event listeners setup complete');
        
        // Step 3: Update settings display (no network required)
        console.log('[INIT] Step 3: Updating settings display...');
        updateSettingsDisplay();
        console.log('[INIT] ✓ Settings display updated');
        
        // Step 4: Health check (with timeout, non-blocking)
        console.log('[INIT] Step 4: Starting health check...');
        try {
            await Promise.race([
                checkHealth(),
                new Promise((_, reject) => setTimeout(() => reject(new Error('Health check timeout')), 3000))
            ]);
            console.log('[INIT] ✓ Health check complete');
        } catch (error) {
            console.warn('[INIT] ⚠ Health check failed (non-critical):', error.message);
            elements.status.textContent = 'Server Unreachable';
        }
        
        // Step 5: Load models (with timeout, non-blocking)
        console.log('[INIT] Step 5: Loading models...');
        try {
            await Promise.race([
                loadModels(),
                new Promise((_, reject) => setTimeout(() => reject(new Error('Model loading timeout')), 3000))
            ]);
            console.log('[INIT] ✓ Models loaded');
        } catch (error) {
            console.warn('[INIT] ⚠ Model loading failed (non-critical):', error.message);
            // Add a default message to model select
            if (elements.modelSelect) {
                elements.modelSelect.innerHTML = '<option value="">No models available</option>';
            }
        }
        
        console.log('[INIT] ✓✓✓ Initialization complete successfully ✓✓✓');
        if (elements.status && elements.status.textContent !== 'Server Unreachable') {
            elements.status.textContent = 'Ready';
        }
        
    } catch (error) {
        console.error('[INIT] ✗✗✗ Critical initialization error:', error);
        if (elements.status) {
            elements.status.textContent = 'Initialization Failed';
        }
        // Show error to user
        alert('Failed to initialize application. Please refresh the page.\n\nError: ' + error.message);
    }
}

function setupEventListeners() {
    elements.loadModelBtn.addEventListener('click', handleLoadModel);
    elements.sendBtn.addEventListener('click', handleSend);
    
    elements.userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });
    
    elements.modelSelect.addEventListener('change', (e) => {
        elements.loadModelBtn.disabled = !e.target.value;
    });
    
    elements.presetSelect.addEventListener('change', handlePresetChange);
    
    elements.maxTokens.addEventListener('input', (e) => {
        state.currentSettings.max_tokens = parseInt(e.target.value);
        elements.maxTokensValue.textContent = e.target.value;
    });
    
    elements.temperature.addEventListener('input', (e) => {
        state.currentSettings.temperature = parseFloat(e.target.value);
        elements.temperatureValue.textContent = e.target.value;
        checkCustomPreset();
    });
    
    elements.topK.addEventListener('input', (e) => {
        state.currentSettings.top_k = parseInt(e.target.value);
        elements.topKValue.textContent = e.target.value;
        checkCustomPreset();
    });
    
    elements.topP.addEventListener('input', (e) => {
        state.currentSettings.top_p = parseFloat(e.target.value);
        elements.topPValue.textContent = e.target.value;
        checkCustomPreset();
    });
    
    elements.repPenalty.addEventListener('input', (e) => {
        state.currentSettings.repetition_penalty = parseFloat(e.target.value);
        elements.repPenaltyValue.textContent = e.target.value;
        checkCustomPreset();
    });
}

async function checkHealth() {
    console.log('[HEALTH] Starting health check...');
    const controller = new AbortController();
    const timeoutId = setTimeout(() => {
        console.log('[HEALTH] Request timeout, aborting...');
        controller.abort();
    }, 2000); // 2 second timeout
    
    try {
        console.log('[HEALTH] Fetching /api/health...');
        const response = await fetch('/api/health', {
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        
        console.log('[HEALTH] Response status:', response.status);
        const data = await response.json();
        console.log('[HEALTH] Response data:', data);
        
        if (data.status === 'healthy') {
            elements.status.textContent = 'Connected';
            console.log('[HEALTH] ✓ Server is healthy');

            // If the server already has a model loaded (pre-loaded from config),
            // auto-enable the chat UI without requiring the user to click "Load Model".
            if (data.model_loaded) {
                state.currentModel = data.current_model;
                state.modelLoaded = true;
                elements.modelStatus.className = 'model-status success';
                elements.modelStatus.textContent = '✓ Model ready';
                elements.userInput.disabled = false;
                elements.userInput.placeholder = 'Type your message here... (Press Enter to send, Shift+Enter for new line)';
                elements.sendBtn.disabled = false;
                console.log('[HEALTH] Model already loaded:', data.current_model);
            }
        } else {
            console.warn('[HEALTH] Unexpected status:', data.status);
            throw new Error('Unexpected health status');
        }
    } catch (error) {
        clearTimeout(timeoutId);
        console.error('[HEALTH] ✗ Health check failed:', error.name, error.message);
        throw error; // Re-throw to be caught by init
    }
}

async function loadModels() {
    console.log('[MODELS] Starting model loading...');
    const controller = new AbortController();
    const timeoutId = setTimeout(() => {
        console.log('[MODELS] Request timeout, aborting...');
        controller.abort();
    }, 2000); // 2 second timeout
    
    try {
        console.log('[MODELS] Fetching /api/models...');
        const response = await fetch('/api/models', {
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        
        console.log('[MODELS] Response status:', response.status);
        const data = await response.json();
        console.log('[MODELS] Received models:', data.models?.length || 0);
        
        if (!data.models || data.models.length === 0) {
            console.warn('[MODELS] No models found');
            throw new Error('No models available');
        }
        
        state.models = data.models;
        
        elements.modelSelect.innerHTML = '<option value="">Select a model...</option>';
        data.models.forEach(model => {
            const option = document.createElement('option');
            option.value = model.path;
            option.textContent = model.name;
            elements.modelSelect.appendChild(option);
        });
        
        console.log(`[MODELS] ✓ Loaded ${data.models.length} models successfully`);
    } catch (error) {
        clearTimeout(timeoutId);
        console.error('[MODELS] ✗ Failed to load models:', error.name, error.message);
        throw error; // Re-throw to be caught by init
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
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ model_path: modelPath })
        });
        
        const data = await response.json();
        
        if (response.ok && data.status === 'success') {
            state.currentModel = modelPath;
            state.modelLoaded = true;
            
            elements.modelStatus.className = 'model-status success';
            elements.modelStatus.textContent = '✓ Model loaded successfully';
            
            // Re-enable button to allow loading different models
            elements.loadModelBtn.disabled = false;
            
            elements.userInput.disabled = false;
            elements.userInput.placeholder = 'Type your message here... (Press Enter to send, Shift+Enter for new line)';
            elements.sendBtn.disabled = false;
            
            clearChat();
            addMessage('Model loaded! You can now start chatting.', 'system');
        } else {
            throw new Error(data.error || 'Failed to load model');
        }
        
    } catch (error) {
        console.error('Failed to load model:', error);
        elements.modelStatus.className = 'model-status error';
        elements.modelStatus.textContent = '✗ Failed to load model: ' + error.message;
        elements.loadModelBtn.disabled = false;
    }
}

function clearChat() {
    elements.chatContainer.innerHTML = '';
}

async function handleSend() {
    const message = elements.userInput.value.trim();
    
    if (!message) return;
    if (state.isGenerating) return;
    if (!state.modelLoaded) {
        showError('Please load a model first');
        return;
    }
    
    elements.userInput.value = '';
    addMessage(message, 'user');
    const typingId = addTypingIndicator();
    
    state.isGenerating = true;
    updateSendButton(true, 'generating');
    
    let isBusyError = false; // Flag to track if it's a busy error
    
    try {
        const startTime = Date.now();
        let response;
        
        try {
            response = await sendMessage(message);
        } catch (error) {
            // Handle errors from sendMessage (including 503 busy errors)
            removeTypingIndicator(typingId);
            
            // If server is busy, show waiting state and DON'T clear the generating state
            if (error.message.includes('busy') || error.message.includes('processing another request')) {
                // Change button to show "Waiting..." instead of "Generating..."
                updateSendButton(true, 'waiting');
                showError('⏳ Server is busy. Waiting for it to become available... (Click Send again to retry)');
                
                // Set flag and throw to skip streaming but keep waiting state
                isBusyError = true;
                throw new Error('BUSY_STATE');
            } else {
                showError(error.message);
                throw error; // Re-throw to be caught by outer catch
            }
        }
        
        removeTypingIndicator(typingId);
        
        const messageId = addMessage('', 'assistant');
        const messageElement = document.getElementById(messageId);
        const contentElement = messageElement.querySelector('.message-content');
        
        let fullText = '';
        let tokenCount = 0;
        let inThinkingMode = false;
        let thinkingText = '';
        let outputText = '';
        
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            
            // Decode and append directly
            const chunk = decoder.decode(value, { stream: true });
            fullText += chunk;
            tokenCount++;
            
            // Parse thinking mode tags
            const parsed = parseThinkingMode(fullText);
            
            if (parsed.hasThinking) {
                // Display thinking and output separately
                contentElement.innerHTML = '';
                
                if (parsed.thinking) {
                    const thinkingDiv = document.createElement('div');
                    thinkingDiv.className = 'thinking-block';
                    thinkingDiv.innerHTML = `<div class="thinking-header">💭 Thinking...</div><div class="thinking-content">${escapeHtml(parsed.thinking)}</div>`;
                    contentElement.appendChild(thinkingDiv);
                }
                
                if (parsed.output) {
                    const outputDiv = document.createElement('div');
                    outputDiv.className = 'output-text';
                    // Use innerHTML to allow MathJax processing, but escape HTML tags
                    outputDiv.innerHTML = sanitizeForMath(parsed.output);
                    contentElement.appendChild(outputDiv);
                }
            } else {
                // Normal mode - use innerHTML to allow MathJax processing
                contentElement.innerHTML = sanitizeForMath(fullText);
            }
            
            // Don't render math during streaming to avoid flickering
            // Just scroll to show new content
            scrollToBottom();
        }
        
        // Final math rendering after stream completes (only once)
        await renderMath(contentElement);
        
        // Fetch backend stats to display accurate device metrics
        try {
            const statsResponse = await fetch('/api/stats');
            if (statsResponse.ok) {
                const statsData = await statsResponse.json();
                if (statsData.inference && statsData.inference.token_count > 0) {
                    const deviceTokenCount = statsData.inference.token_count;
                    const deviceTime = statsData.inference.elapsed_time;
                    const deviceSpeed = statsData.inference.tokens_per_sec;
                    
                    const statsBadge = document.createElement('div');
                    statsBadge.className = 'stats-badge';
                    statsBadge.textContent = `${deviceTokenCount} tokens • ${deviceTime.toFixed(2)}s • ${deviceSpeed.toFixed(2)} tok/s`;
                    contentElement.appendChild(statsBadge);
                    
                    elements.stats.innerHTML = `Last: <span class="tok-value">${deviceSpeed.toFixed(2)} tok/s</span>`;
                    return;
                }
            }
        } catch (error) {
            console.warn('[STATS] Failed to fetch backend stats');
        }
        
        // Fallback: show basic message
        const statsBadge = document.createElement('div');
        statsBadge.className = 'stats-badge';
        statsBadge.textContent = 'Generation complete';
        contentElement.appendChild(statsBadge);
        
    } catch (error) {
        console.error('Error during generation:', error);
        removeTypingIndicator(typingId);
        
        // Don't show error again if it's the busy state (already shown)
        if (error.message !== 'BUSY_STATE') {
            showError('Failed to generate response: ' + error.message);
        }
    } finally {
        // Only clear state if it's not a busy error
        // For busy errors, keep the waiting state so user knows to retry
        if (!isBusyError) {
            state.isGenerating = false;
            updateSendButton(false);
        }
    }
}

async function sendMessage(message) {
    const requestData = {
        message: message,
        model: state.currentModel,
        ...state.currentSettings
    };
    
    const response = await fetch('/api/chat', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(requestData)
    });
    
    if (!response.ok) {
        // Handle server busy error (503) with user-friendly message
        if (response.status === 503) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || 'Server is currently processing another request. Please wait and try again.');
        }
        throw new Error(`HTTP error! status: ${response.status}`);
    }
    
    return response;
}

function addMessage(text, type) {
    const messageId = `msg-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    const messageDiv = document.createElement('div');
    messageDiv.id = messageId;
    messageDiv.className = `message ${type}-message`;
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.textContent = text;
    
    messageDiv.appendChild(contentDiv);
    elements.chatContainer.appendChild(messageDiv);
    
    scrollToBottom();
    return messageId;
}

function addTypingIndicator() {
    const indicatorId = `typing-${Date.now()}`;
    const messageDiv = document.createElement('div');
    messageDiv.id = indicatorId;
    messageDiv.className = 'message assistant-message';
    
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

function removeTypingIndicator(indicatorId) {
    const indicator = document.getElementById(indicatorId);
    if (indicator) {
        indicator.remove();
    }
}

function showError(message) {
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-message';
    errorDiv.textContent = '❌ ' + message;
    elements.chatContainer.appendChild(errorDiv);
    scrollToBottom();
    
    setTimeout(() => errorDiv.remove(), 5000);
}

function updateSendButton(isGenerating, mode = 'generating') {
    if (isGenerating) {
        elements.sendBtn.disabled = true;
        if (mode === 'waiting') {
            elements.sendText.textContent = 'Waiting...';
            elements.sendIcon.textContent = '⏰';
        } else {
            elements.sendText.textContent = 'Generating...';
            elements.sendIcon.textContent = '⏳';
        }
    } else {
        elements.sendBtn.disabled = !state.modelLoaded;
        elements.sendText.textContent = 'Send';
        elements.sendIcon.textContent = '📤';
    }
}

function scrollToBottom() {
    elements.chatContainer.scrollTop = elements.chatContainer.scrollHeight;
}

function handlePresetChange(e) {
    const presetName = e.target.value;
    
    if (presetName === 'custom') return;
    
    const presets = {
        'Default': DEFAULT_PRESET,
        'Math/Code': { temperature: 0.1, top_k: 1, top_p: 0.95, repetition_penalty: 1.0 },
        'Factual Q&A': { temperature: 0.3, top_k: 10, top_p: 0.9, repetition_penalty: 1.0 },
        'General Chat': { temperature: 0.6, top_k: 40, top_p: 0.95, repetition_penalty: 1.1 },
        'Explanations': { temperature: 0.5, top_k: 30, top_p: 0.9, repetition_penalty: 1.15 },
        'Creative Writing': { temperature: 0.9, top_k: 80, top_p: 0.95, repetition_penalty: 1.3 }
    };
    
    const params = presets[presetName];
    if (params) {
        state.currentSettings = {
            max_tokens: state.currentSettings.max_tokens,
            ...params
        };
        updateSettingsDisplay();
    }
}

function updateSettingsDisplay() {
    elements.temperature.value = state.currentSettings.temperature;
    elements.temperatureValue.textContent = state.currentSettings.temperature;
    
    elements.topK.value = state.currentSettings.top_k;
    elements.topKValue.textContent = state.currentSettings.top_k;
    
    elements.topP.value = state.currentSettings.top_p;
    elements.topPValue.textContent = state.currentSettings.top_p;
    
    elements.repPenalty.value = state.currentSettings.repetition_penalty;
    elements.repPenaltyValue.textContent = state.currentSettings.repetition_penalty;
}

function checkCustomPreset() {
    const presets = {
        'Default': DEFAULT_PRESET,
        'Math/Code': { temperature: 0.1, top_k: 1, top_p: 0.95, repetition_penalty: 1.0 },
        'Factual Q&A': { temperature: 0.3, top_k: 10, top_p: 0.9, repetition_penalty: 1.0 },
        'General Chat': { temperature: 0.6, top_k: 40, top_p: 0.95, repetition_penalty: 1.1 },
        'Explanations': { temperature: 0.5, top_k: 30, top_p: 0.9, repetition_penalty: 1.15 },
        'Creative Writing': { temperature: 0.9, top_k: 80, top_p: 0.95, repetition_penalty: 1.3 }
    };
    
    let matchFound = false;
    for (const [name, params] of Object.entries(presets)) {
        if (params.temperature === state.currentSettings.temperature &&
            params.top_k === state.currentSettings.top_k &&
            params.top_p === state.currentSettings.top_p &&
            params.repetition_penalty === state.currentSettings.repetition_penalty) {
            elements.presetSelect.value = name;
            matchFound = true;
            break;
        }
    }
    
    if (!matchFound) {
        elements.presetSelect.value = 'custom';
    }
}

function parseThinkingMode(text) {
    // Support multiple thinking tag formats
    const thinkingPatterns = [
        { start: '<think>', end: '</think>' },
        { start: '<|thinking|>', end: '<|/thinking|>' },
        { start: '<thinking>', end: '</thinking>' },
        { start: '【思考】', end: '【/思考】' }
    ];
    
    for (const pattern of thinkingPatterns) {
        const startIdx = text.indexOf(pattern.start);
        const endIdx = text.indexOf(pattern.end);
        
        if (startIdx !== -1) {
            // Found thinking tags
            const hasThinking = true;
            let thinking = '';
            let output = '';
            let prefix = '';
            
            // Get any text before thinking tag
            if (startIdx > 0) {
                prefix = text.substring(0, startIdx).trim();
            }
            
            if (endIdx !== -1) {
                // Complete thinking block
                thinking = text.substring(startIdx + pattern.start.length, endIdx).trim();
                output = text.substring(endIdx + pattern.end.length).trim();
                
                // Combine prefix with output if exists
                if (prefix) {
                    output = prefix + (output ? ' ' + output : '');
                }
            } else {
                // Incomplete thinking block (still streaming)
                thinking = text.substring(startIdx + pattern.start.length).trim();
                output = prefix; // Show prefix as output while thinking streams
            }
            
            return { hasThinking, thinking, output };
        }
    }
    
    // No thinking tags found
    return { hasThinking: false, thinking: '', output: text };
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

/**
 * Sanitize text for math rendering - escapes dangerous HTML but preserves LaTeX and formatting
 * @param {string} text - Text that may contain LaTeX expressions and markdown
 * @returns {string} - Sanitized HTML with LaTeX and formatting preserved
 */
function sanitizeForMath(text) {
    // First, escape dangerous HTML that could cause XSS
    let sanitized = text
        .replace(/&/g, '&amp;')
        .replace(/<script/gi, '&lt;script')
        .replace(/<\/script/gi, '&lt;/script')
        .replace(/<iframe/gi, '&lt;iframe')
        .replace(/<object/gi, '&lt;object')
        .replace(/<embed/gi, '&lt;embed');
    
    // Convert markdown-style formatting to HTML (order matters!)
    
    // Code blocks first: ```code```
    sanitized = sanitized.replace(/```([^`]+?)```/g, '<pre><code>$1</code></pre>');
    
    // Process lists before other inline formatting
    // Split by newlines to process line by line
    const lines = sanitized.split('\n');
    const processedLines = [];
    let inOrderedList = false;
    let inUnorderedList = false;
    
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        
        // Check for ordered list: 1. Item
        const olMatch = line.match(/^(\d+)\.\s+(.+)$/);
        if (olMatch) {
            if (!inOrderedList) {
                processedLines.push('<ol>');
                inOrderedList = true;
            }
            processedLines.push(`<li>${olMatch[2]}</li>`);
            continue;
        } else if (inOrderedList) {
            processedLines.push('</ol>');
            inOrderedList = false;
        }
        
        // Check for unordered list: - Item or * Item (but not bold **)
        const ulMatch = line.match(/^[-]\s+(.+)$/);
        if (ulMatch) {
            if (!inUnorderedList) {
                processedLines.push('<ul>');
                inUnorderedList = true;
            }
            processedLines.push(`<li>${ulMatch[1]}</li>`);
            continue;
        } else if (inUnorderedList) {
            processedLines.push('</ul>');
            inUnorderedList = false;
        }
        
        // Regular line
        processedLines.push(line);
    }
    
    // Close any open lists
    if (inOrderedList) processedLines.push('</ol>');
    if (inUnorderedList) processedLines.push('</ul>');
    
    sanitized = processedLines.join('\n');
    
    // Bold: **text** or __text__
    sanitized = sanitized.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    sanitized = sanitized.replace(/__(.+?)__/g, '<strong>$1</strong>');
    
    // Italic: *text* or _text_ (avoid matching ** or $$)
    // Match single * or _ that's not part of ** or surrounded by $
    sanitized = sanitized.replace(/\*([^*\$]+?)\*/g, function(match, p1) {
        // Don't replace if it's part of ** or inside $$
        return '<em>' + p1 + '</em>';
    });
    sanitized = sanitized.replace(/_([^_\$]+?)_/g, function(match, p1) {
        return '<em>' + p1 + '</em>';
    });
    
    // Inline code: `code`
    sanitized = sanitized.replace(/`([^`]+?)`/g, '<code>$1</code>');
    
    // Convert double newlines to single <br> for proper spacing
    // First, convert \n\n to a placeholder
    sanitized = sanitized.replace(/\n\n+/g, '<<<PARAGRAPH>>>');
    
    // Remove single newlines (they're just line breaks in the source)
    sanitized = sanitized.replace(/\n(?!<\/?[ou]l>|<\/?li>)/g, ' ');
    
    // Convert paragraph markers to <br>
    sanitized = sanitized.replace(/<<<PARAGRAPH>>>/g, '<br>');
    
    return sanitized;
}

/**
 * Render mathematical expressions in an element using MathJax
 * @param {HTMLElement} element - Element containing math expressions
 * @returns {Promise<void>}
 */
async function renderMath(element) {
    if (window.MathJax && window.MathJax.typesetPromise) {
        try {
            await window.MathJax.typesetPromise([element]);
            console.log('[MATH] Rendered math in element');
        } catch (error) {
            console.warn('[MATH] Rendering error:', error);
        }
    }
}

/**
 * Debounced math rendering to avoid excessive calls during streaming
 * @param {HTMLElement} element - Element to render math in
 * @param {number} delay - Delay in milliseconds (default: 100)
 */
let mathRenderTimeout = null;
function debouncedMathRender(element, delay = 100) {
    if (mathRenderTimeout) {
        clearTimeout(mathRenderTimeout);
    }
    
    mathRenderTimeout = setTimeout(() => {
        renderMath(element);
        mathRenderTimeout = null;
    }, delay);
}

// Bootstrap: Ensure DOM is fully loaded before initialization
console.log('[BOOTSTRAP] Script loaded, document.readyState:', document.readyState);

function safeInit() {
    console.log('[BOOTSTRAP] safeInit called, readyState:', document.readyState);
    
    // Add a small delay to ensure all resources are loaded
    setTimeout(() => {
        console.log('[BOOTSTRAP] Starting init after delay...');
        init().catch(error => {
            console.error('[BOOTSTRAP] ✗ Init failed:', error);
        });
    }, 100); // 100ms delay to ensure everything is ready
}

// Multiple strategies to ensure initialization happens
if (document.readyState === 'loading') {
    console.log('[BOOTSTRAP] Waiting for DOMContentLoaded...');
    document.addEventListener('DOMContentLoaded', safeInit);
} else if (document.readyState === 'interactive') {
    console.log('[BOOTSTRAP] DOM interactive, waiting for complete...');
    if (document.readyState === 'complete') {
        safeInit();
    } else {
        window.addEventListener('load', safeInit);
    }
} else {
    console.log('[BOOTSTRAP] DOM already complete, initializing...');
    safeInit();
}

// Fallback: If nothing else works, try after 500ms
setTimeout(() => {
    if (!elements.chatContainer) {
        console.warn('[BOOTSTRAP] Fallback initialization triggered');
        safeInit();
    }
}, 500);

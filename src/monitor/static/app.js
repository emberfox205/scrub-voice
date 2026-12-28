/**
 * Scrub-Voice Intraoperative Monitor Client
 * Uses Carbon Web Components (g100) and OHIF DICOM viewport standards.
 * Pure JavaScript, 100% offline, zero external CDN dependencies.
 */

(function () {
  'use strict';

  // Global UI State Cache
  let monitorState = {
    active_scan: null,
    current_slice: 1,
    zoom_factor: 1.0,
    held_tool: null,
    recent_milestones: [],
    emergency_active: false,
    last_command: null,
    telemetry: {
      status: 'OFFLINE',
      x_mm: 0.0,
      y_mm: 0.0,
      z_mm: 0.0,
      rx_deg: 0.0,
      ry_deg: 0.0,
      rz_deg: 0.0,
      gripper_status: 'OFFLINE',
      gripper_force_n: 0.0,
      gripper_width_mm: 0.0
    }
  };

  // In-memory Voice Audit Log Records
  const auditRecords = [];
  const MAX_AUDIT_RECORDS = 50;

  // Optical cavity feed cache (ready for live stream frames)
  let latestCavityImage = null;

  // DOM Elements - Voice Command Strip
  const transcriptText = document.getElementById('transcriptText');
  const voiceIntent = document.getElementById('voiceIntent');
  const voiceConfidence = document.getElementById('voiceConfidence');
  const voiceLatency = document.getElementById('voiceLatency');

  // DOM Elements - DICOM Viewport
  const canvas = document.getElementById('dicomCanvas');
  const ctx = canvas ? canvas.getContext('2d') : null;
  const hudScanType = document.getElementById('hudScanType');
  const hudSliceRow = document.getElementById('hudSliceRow');
  const statSlice = document.getElementById('statSlice');
  const statZoom = document.getElementById('statZoom');

  // DOM Elements - Surgical Cavity Feed
  const cavityCanvas = document.getElementById('cavityCanvas');
  const cavityCtx = cavityCanvas ? cavityCanvas.getContext('2d') : null;

  // DOM Elements - Audit Log
  const auditLogTableBody = document.getElementById('auditLogTableBody');
  const auditCountLabel = document.getElementById('auditCountLabel');

  // DOM Elements - Subsystem Telemetry
  const telemRobotStatus = document.getElementById('telemRobotStatus');
  const telemPose = document.getElementById('telemPose');
  const telemOrientation = document.getElementById('telemOrientation');
  const telemHeldTool = document.getElementById('telemHeldTool');
  const telemGripperStatus = document.getElementById('telemGripperStatus');
  const telemGripperForce = document.getElementById('telemGripperForce');
  const telemGripperWidth = document.getElementById('telemGripperWidth');
  const telemForceMeter = document.getElementById('telemForceMeter');
  const telemWidthMeter = document.getElementById('telemWidthMeter');

  // Resolve Carbon CSS custom properties at runtime (avoids hardcoded color/font literals)
  function getThemeTokens() {
    const styles = getComputedStyle(document.documentElement);
    return {
      canvasBg: styles.getPropertyValue('--cds-background').trim() || 'Canvas',
      textPrimary: styles.getPropertyValue('--cds-text-primary').trim() || 'CanvasText',
      textSecondary: styles.getPropertyValue('--cds-text-secondary').trim() || 'CanvasText',
      textHelper: styles.getPropertyValue('--cds-text-helper').trim() || 'GrayText',
      textDisabled: styles.getPropertyValue('--cds-text-disabled').trim() || 'GrayText',
      borderSubtle: styles.getPropertyValue('--cds-border-subtle-01').trim() || 'GrayText',
      fontSans: styles.getPropertyValue('font-family').trim() || 'sans-serif'
    };
  }

  function resizeCanvasElement(targetCanvas) {
    if (!targetCanvas) return;
    const rect = targetCanvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    targetCanvas.width = Math.max(1, Math.floor(rect.width * dpr));
    targetCanvas.height = Math.max(1, Math.floor(rect.height * dpr));
  }

  function resizeCanvases() {
    resizeCanvasElement(canvas);
    resizeCanvasElement(cavityCanvas);
    renderViewport();
    renderCavityFeed();
  }
  window.addEventListener('resize', resizeCanvases);

  // Map UR10e RobotState & RG-2 hardware states to Carbon IconIndicator kinds
  function mapRobotStateToIndicator(rawStatus) {
    const normalized = String(rawStatus || 'OFFLINE').trim().toUpperCase();
    switch (normalized) {
      case 'IDLE':
        return { kind: 'normal', label: 'Idle' };
      case 'BUSY':
        return { kind: 'in-progress', label: 'Busy' };
      case 'FAULT':
        return { kind: 'failed', label: 'Fault' };
      case 'EMERGENCY':
        return { kind: 'failed', label: 'Emergency' };
      case 'OFFLINE':
      default:
        return { kind: 'not-started', label: 'Offline' };
    }
  }

  function mapGripperStateToIndicator(rawStatus) {
    const normalized = String(rawStatus || 'OFFLINE').trim().toUpperCase();
    switch (normalized) {
      case 'IDLE':
        return { kind: 'normal', label: 'Idle' };
      case 'HOLDING':
        return { kind: 'succeeded', label: 'Holding' };
      case 'BUSY':
        return { kind: 'in-progress', label: 'Busy' };
      case 'SAFETY_HALT':
      case 'EMERGENCY':
        return { kind: 'failed', label: 'Safety halt' };
      case 'OFFLINE':
      default:
        return { kind: 'not-started', label: 'Offline' };
    }
  }

  function setIconIndicator(el, mapping) {
    if (!el || !mapping) return;
    el.setAttribute('kind', mapping.kind);
    el.setAttribute('label', mapping.label);
  }

  // WebSocket Connection with Resilient Auto-Reconnect
  let ws = null;
  let reconnectInterval = 1000;

  function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;

    ws = new WebSocket(wsUrl);

    ws.onopen = function () {
      reconnectInterval = 1000;
    };

    ws.onmessage = function (event) {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === 'snapshot') {
          monitorState = msg.state;
          if (monitorState.recent_milestones && monitorState.recent_milestones.length > 0) {
            syncMilestonesToAuditLog(monitorState.recent_milestones);
          }
          updateUI(true);
        } else if (msg.type === 'command' || msg.type === 'state_update') {
          if (msg.state) {
            monitorState = msg.state;
          }
          if (msg.command) {
            updateSpeechTicker(msg.command);
            appendAuditRecord(msg.command);
          }
          updateUI(false);
        }
      } catch (err) {
        console.error('Failed to parse WebSocket message:', err);
      }
    };

    ws.onclose = function () {
      setTimeout(connectWebSocket, Math.min(reconnectInterval, 5000));
      reconnectInterval *= 1.5;
    };

    ws.onerror = function () {
      ws.close();
    };
  }

  // Update Dedicated Voice Command Strip
  function updateSpeechTicker(cmd) {
    if (!cmd) return;

    if (transcriptText) {
      transcriptText.textContent = cmd.raw_transcript ? `"${cmd.raw_transcript}"` : '---';
    }

    if (voiceIntent) {
      voiceIntent.textContent = cmd.intent || '--';
    }

    const conf = typeof cmd.confidence === 'number' ? cmd.confidence : 1.0;
    const confPct = Math.round(conf * 100);
    if (voiceConfidence) {
      voiceConfidence.textContent = `${confPct}%`;
    }

    const latency = cmd.latency_ms || 0.0;
    if (voiceLatency) {
      voiceLatency.textContent = `${latency.toFixed(1)} ms`;
    }
  }

  // Append incoming voice command to audit record buffer
  function appendAuditRecord(cmd) {
    if (!cmd) return;
    const ts = cmd.timestamp ? cmd.timestamp : (Date.now() / 1000);
    const trigger = cmd.raw_transcript ? `"${cmd.raw_transcript}"` : '---';
    const intent = cmd.intent || 'unknown';
    const status = String(cmd.status || 'EXECUTE').toUpperCase();

    auditRecords.unshift({
      timestamp: ts,
      voice_trigger: trigger,
      intent: intent,
      status: status
    });

    if (auditRecords.length > MAX_AUDIT_RECORDS) {
      auditRecords.pop();
    }
  }

  // Synchronize milestones from state snapshot
  function syncMilestonesToAuditLog(milestones) {
    if (!milestones || milestones.length === 0) return;
    for (let i = 0; i < milestones.length; i++) {
      const m = milestones[i];
      const commentStr = m.comment ? ` — ${m.comment}` : '';
      const trigger = `"${m.event_name}${commentStr}"`;
      auditRecords.unshift({
        timestamp: m.timestamp || (Date.now() / 1000),
        voice_trigger: trigger,
        intent: 'log_event',
        status: 'LOGGED'
      });
    }
    if (auditRecords.length > MAX_AUDIT_RECORDS) {
      auditRecords.length = MAX_AUDIT_RECORDS;
    }
  }

  function createAuditCell(text, className) {
    const cell = document.createElement('cds-table-cell');
    if (className) {
      cell.className = className;
    }
    cell.textContent = text;
    return cell;
  }

  // Render EMR Voice Audit Log (Carbon DataTable sm, plain text status)
  function updateAuditLog() {
    if (!auditLogTableBody) return;

    if (auditRecords.length === 0) {
      const milestones = monitorState.recent_milestones || [];
      if (milestones.length === 0) {
        if (auditCountLabel) auditCountLabel.textContent = '0 events';
        const emptyRow = document.createElement('cds-table-row');
        emptyRow.appendChild(createAuditCell('--', 'audit-cell-mono'));
        emptyRow.appendChild(createAuditCell('No intraoperative voice events recorded yet.', 'audit-table-empty'));
        emptyRow.appendChild(createAuditCell('--'));
        emptyRow.appendChild(createAuditCell('--'));
        auditLogTableBody.replaceChildren(emptyRow);
        return;
      }
      syncMilestonesToAuditLog(milestones);
    }

    if (auditCountLabel) {
      const n = auditRecords.length;
      auditCountLabel.textContent = `${n} ${n === 1 ? 'event' : 'events'}`;
    }

    const fragment = document.createDocumentFragment();
    for (let i = 0; i < auditRecords.length; i++) {
      const item = auditRecords[i];
      const d = new Date(item.timestamp * 1000);
      const timeStr = d.toTimeString().split(' ')[0] + '.' + String(Math.floor((item.timestamp % 1) * 1000)).padStart(3, '0').slice(0, 2);

      const row = document.createElement('cds-table-row');
      row.appendChild(createAuditCell(timeStr, 'audit-cell-mono'));
      row.appendChild(createAuditCell(item.voice_trigger));
      row.appendChild(createAuditCell(item.intent, 'audit-cell-mono'));
      row.appendChild(createAuditCell(item.status, 'audit-cell-mono'));
      fragment.appendChild(row);
    }

    auditLogTableBody.replaceChildren(fragment);
  }

  // Update Subsystems Telemetry Panel
  function updateTelemetry() {
    const telem = monitorState.telemetry || {};

    setIconIndicator(telemRobotStatus, mapRobotStateToIndicator(telem.status));
    setIconIndicator(telemGripperStatus, mapGripperStateToIndicator(telem.gripper_status));

    if (telemPose) {
      const x = (telem.x_mm || 0.0).toFixed(1);
      const y = (telem.y_mm || 0.0).toFixed(1);
      const z = (telem.z_mm || 0.0).toFixed(1);
      telemPose.textContent = `${x}, ${y}, ${z} mm`;
    }

    if (telemOrientation) {
      const rx = (telem.rx_deg || 0.0).toFixed(1);
      const ry = (telem.ry_deg || 0.0).toFixed(1);
      const rz = (telem.rz_deg || 0.0).toFixed(1);
      telemOrientation.textContent = `${rx}, ${ry}, ${rz}°`;
    }

    if (telemHeldTool) {
      telemHeldTool.textContent = monitorState.held_tool
        ? monitorState.held_tool.charAt(0).toUpperCase() + monitorState.held_tool.slice(1).toLowerCase()
        : 'None';
    }

    const forceN = Math.min(40, Math.max(0, Number(telem.gripper_force_n || 0.0)));
    if (telemGripperForce) {
      telemGripperForce.textContent = `${forceN.toFixed(1)} N`;
    }
    if (telemForceMeter) {
      telemForceMeter.value = forceN;
    }

    const widthMm = Math.min(110, Math.max(0, Number(telem.gripper_width_mm || 0.0)));
    if (telemGripperWidth) {
      telemGripperWidth.textContent = `${widthMm.toFixed(1)} mm`;
    }
    if (telemWidthMeter) {
      telemWidthMeter.value = widthMm;
    }
  }

  // Render Surgical Cavity Optical Feed (aspect-ratio-preserving fit)
  function renderCavityFeed() {
    if (!cavityCanvas || !cavityCtx) return;
    const w = cavityCanvas.width;
    const h = cavityCanvas.height;
    const tokens = getThemeTokens();

    cavityCtx.clearRect(0, 0, w, h);

    if (!latestCavityImage || !latestCavityImage.complete || latestCavityImage.naturalWidth === 0) {
      cavityCtx.textAlign = 'center';
      cavityCtx.textBaseline = 'middle';
      cavityCtx.fillStyle = tokens.textHelper;
      cavityCtx.font = `600 12px ${tokens.fontSans}`;
      cavityCtx.fillText('NO ACTIVE OPTICAL FEED', w / 2, h / 2);
      return;
    }

    const imgW = latestCavityImage.naturalWidth;
    const imgH = latestCavityImage.naturalHeight;
    const scale = Math.min(w / imgW, h / imgH);
    const drawW = imgW * scale;
    const drawH = imgH * scale;
    const drawX = (w - drawW) / 2;
    const drawY = (h - drawH) / 2;
    cavityCtx.drawImage(latestCavityImage, drawX, drawY, drawW, drawH);
  }

  // Render Diagnostic DICOM / Medical Viewport (OHIF Standard)
  function renderViewport() {
    if (!canvas || !ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    const tokens = getThemeTokens();

    ctx.clearRect(0, 0, w, h);

    const activeScan = monitorState.active_scan;
    const slice = monitorState.current_slice || 1;
    const totalSlices = monitorState.total_slices || (activeScan === 'xray' ? 1 : 16);
    const zoom = monitorState.zoom_factor || 1.0;

    if (hudScanType) hudScanType.textContent = activeScan ? activeScan.toUpperCase() : 'STANDBY';
    if (hudSliceRow) {
      if (!activeScan) {
        hudSliceRow.innerHTML = 'SLICE: <span id="statSlice">--</span> / <span id="statTotalSlices">--</span>';
      } else if (activeScan === 'xray' || totalSlices <= 1) {
        hudSliceRow.innerHTML = 'MODALITY: <span id="statSlice">PLANAR</span> (1 / 1)';
      } else {
        hudSliceRow.innerHTML = `SLICE: <span id="statSlice">${slice}</span> / <span id="statTotalSlices">${totalSlices}</span>`;
      }
    } else if (statSlice) {
      statSlice.textContent = `${slice}`;
    }
    if (statZoom) statZoom.textContent = `${zoom.toFixed(2)}x`;

    if (!activeScan) {
      drawStandbyScreen(w, h, tokens);
      return;
    }

    ctx.save();
    ctx.translate(w / 2, h / 2);
    ctx.scale(zoom, zoom);
    ctx.translate(-w / 2, -h / 2);

    renderScanImage(w, h, activeScan, slice, tokens);
    ctx.restore();

    drawHUDOverlays(w, h, tokens);
  }

  // Multi-Slice Cache for Clinical Modalities (100% Offline Static Assets)
  const sliceCache = {
    ct: {},
    mri: {},
    xray: {}
  };

  function getSliceImage(scanType, sliceNum) {
    if (scanType === 'xray') {
      if (!sliceCache.xray[1]) {
        const img = new Image();
        img.src = '/static/scans/xray.jpg';
        img.onload = function () { renderViewport(); };
        sliceCache.xray[1] = img;
      }
      return sliceCache.xray[1];
    }

    if (!sliceCache[scanType]) {
      sliceCache[scanType] = {};
    }

    const safeSlice = Math.max(1, Math.min(16, sliceNum || 1));
    if (!sliceCache[scanType][safeSlice]) {
      const img = new Image();
      const padSlice = String(safeSlice).padStart(2, '0');
      img.src = `/static/scans/${scanType}/slice_${padSlice}.jpg`;
      img.onload = function () { renderViewport(); };
      sliceCache[scanType][safeSlice] = img;
    }
    return sliceCache[scanType][safeSlice];
  }

  function preloadSlices() {
    getSliceImage('xray', 1);
    for (let i = 1; i <= 16; i++) {
      getSliceImage('ct', i);
      getSliceImage('mri', i);
    }
  }
  preloadSlices();

  function renderScanImage(w, h, scanType, slice, tokens) {
    const img = getSliceImage(scanType, slice);
    if (!img || !img.complete || img.naturalWidth === 0) {
      ctx.fillStyle = tokens.canvasBg;
      ctx.fillRect(w * 0.1, h * 0.1, w * 0.8, h * 0.8);
      ctx.fillStyle = tokens.textHelper;
      ctx.font = `600 12px ${tokens.fontSans}`;
      ctx.textAlign = 'center';
      ctx.fillText(`LOADING CLINICAL DICOM MODALITY: ${scanType.toUpperCase()} (SLICE ${slice})`, w / 2, h / 2);
      return;
    }

    const imgW = img.naturalWidth;
    const imgH = img.naturalHeight;
    const maxW = w * 0.88;
    const maxH = h * 0.88;
    const scale = Math.min(maxW / imgW, maxH / imgH);

    const drawW = imgW * scale;
    const drawH = imgH * scale;
    const drawX = (w - drawW) / 2;
    const drawY = (h - drawH) / 2;

    ctx.drawImage(img, drawX, drawY, drawW, drawH);
  }

  function drawStandbyScreen(w, h, tokens) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    ctx.fillStyle = tokens.textHelper;
    ctx.font = `600 14px ${tokens.fontSans}`;
    ctx.fillText('NO ACTIVE SCAN MODALITY', w / 2, h / 2 - 12);

    ctx.fillStyle = tokens.textDisabled;
    ctx.font = `12px ${tokens.fontSans}`;
    ctx.fillText('Awaiting DICOM modality ("Open CT scan", "Open MRI", "Open X-ray")', w / 2, h / 2 + 12);
  }

  function drawHUDOverlays(w, h, tokens) {
    ctx.save();
    ctx.strokeStyle = tokens.borderSubtle;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2 - 12, h / 2);
    ctx.lineTo(w / 2 + 12, h / 2);
    ctx.moveTo(w / 2, h / 2 - 12);
    ctx.lineTo(w / 2, h / 2 + 12);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = tokens.textSecondary;
    ctx.font = `600 12px ${tokens.fontSans}`;
    ctx.textAlign = 'center';
    ctx.fillText('A', w / 2, 22);
    ctx.fillText('P', w / 2, h - 14);
    ctx.textAlign = 'left';
    ctx.fillText('R', 14, h / 2);
    ctx.textAlign = 'right';
    ctx.fillText('L', w - 14, h / 2);

    const barLen = 50;
    const barX = w - barLen - 16;
    const barY = h - 24;
    ctx.strokeStyle = tokens.textDisabled;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(barX, barY);
    ctx.lineTo(barX + barLen, barY);
    ctx.moveTo(barX, barY - 3);
    ctx.lineTo(barX, barY + 3);
    ctx.moveTo(barX + barLen, barY - 3);
    ctx.lineTo(barX + barLen, barY + 3);
    ctx.stroke();

    ctx.fillStyle = tokens.textHelper;
    ctx.font = `12px ${tokens.fontSans}`;
    ctx.textAlign = 'center';
    ctx.fillText('5 cm', barX + barLen / 2, barY - 6);
  }

  function updateUI(isInitial) {
    if (isInitial && monitorState.last_command) {
      updateSpeechTicker(monitorState.last_command);
    }
    updateAuditLog();
    updateTelemetry();
    renderViewport();
    renderCavityFeed();
  }

  window.addEventListener('DOMContentLoaded', function () {
    resizeCanvases();
    updateUI(true);
    connectWebSocket();
  });
})();

/* Runtime regression check for the webcam-layer Settings & calibration drawer.
 * Usage: node webcam_drawer_runtime_test.js <rendered-page.html>
 */
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const htmlPath = process.argv[2];
assert(htmlPath, 'rendered HTML path required');
const html = fs.readFileSync(htmlPath, 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match => match[1]);
assert(scripts.length > 0, 'page must contain the client script');
const source = scripts[scripts.length - 1];
const camerasMatch = html.match(/const initialCameras = (\[[\s\S]*?\]);\nconst serverDefaultMode/);
assert(camerasMatch, 'initialCameras payload missing');
const INITIAL_CAMERAS = JSON.parse(camerasMatch[1]);
const cameraList = INITIAL_CAMERAS.map(cam => ({
  ...cam,
  display_name: cam.display_name || '',
  effective_name: cam.effective_name || cam.display_name || cam.label || `cam${cam.slot}`,
  alias_key: cam.alias_key || cam.by_path || cam.label,
  stereo_role: cam.stereo_role || 'unassigned',
}));

class FakeClassList {
  constructor() { this.values = new Set(); }
  add(...names) { names.forEach(name => this.values.add(name)); }
  remove(...names) { names.forEach(name => this.values.delete(name)); }
  toggle(name, force) {
    const next = force === undefined ? !this.values.has(name) : Boolean(force);
    if (next) this.values.add(name); else this.values.delete(name);
    return next;
  }
  contains(name) { return this.values.has(name); }
}

class FakeElement {
  constructor(tag = 'div', id = '') {
    this.tagName = String(tag).toUpperCase();
    this.id = id;
    this.children = [];
    this.options = [];
    this.dataset = {};
    this.style = {};
    this.attributes = {};
    this.listeners = {};
    this.classList = new FakeClassList();
    this.hidden = false;
    this.disabled = false;
    this.textContent = '';
    this.value = '';
    this.checked = false;
    this.src = '';
    this.parentNode = null;
    this._innerHTML = '';
    this._queryCache = new Map();
  }
  get className() { return [...this.classList.values].join(' '); }
  set className(value) { this.classList.values = new Set(String(value).split(/\s+/).filter(Boolean)); }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(value) {
    this._innerHTML = String(value);
    const rows = [];
    const tagRe = /<(input|select|textarea|button|div|span|p|article|a|option)\b([^>]*)>/gi;
    let match;
    while ((match = tagRe.exec(this._innerHTML))) {
      const tag = match[1].toLowerCase();
      const attrs = match[2];
      const idMatch = /\bid="([^"]+)"/.exec(attrs);
      const controlMatch = /\bdata-control="([^"]+)"/.exec(attrs);
      const classMatch = /\bclass="([^"]*)"/.exec(attrs);
      const typeMatch = /\btype="([^"]+)"/.exec(attrs);
      const valueMatch = /\bvalue="([^"]*)"/.exec(attrs);
      const el = new FakeElement(tag, idMatch ? idMatch[1] : '');
      el.parentNode = this;
      if (classMatch) el.className = classMatch[1];
      if (typeMatch) el.type = typeMatch[1];
      if (valueMatch) el.value = valueMatch[1];
      if (/\bchecked\b/.test(attrs)) el.checked = true;
      if (controlMatch) { el.dataset.control = controlMatch[1]; rows.push(el); }
      if (idMatch) {
        elements.set(el.id, el);
        if (tag === 'select') {
          const selectRe = new RegExp(`<select[^>]*id="${el.id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}"[^>]*>([\\s\\S]*?)<\\/select>`, 'i');
          const inner = selectRe.exec(this._innerHTML);
          if (inner) {
            const options = [...inner[1].matchAll(/<option\b([^>]*)>([^<]*)<\/option>/gi)];
            el.options = options.map(option => ({
              value: (/\bvalue="([^"]*)"/.exec(option[1]) || [null, option[2].trim()])[1],
              selected: /\bselected\b/.test(option[1]),
              textContent: option[2],
            }));
            const selected = el.options.find(option => option.selected) || el.options[0];
            if (selected) el.value = selected.value;
          }
        }
      }
      this.children.push(el);
    }
    this._rows = rows;
  }
  get isConnected() { return true; }
  append(...nodes) { nodes.forEach(node => this.appendChild(node)); }
  appendChild(node) {
    if (!node || typeof node === 'string') return node;
    if (node.parentNode && node.parentNode !== this) node.parentNode.removeChild(node);
    node.parentNode = this;
    this.children.push(node);
    if (this.tagName === 'SELECT' && node.tagName === 'OPTION') this.options.push(node);
    return node;
  }
  add(node) { this.appendChild(node); }
  insertBefore(node, reference) {
    if (node.parentNode && node.parentNode !== this) node.parentNode.removeChild(node);
    node.parentNode = this;
    if (reference) {
      const index = this.children.indexOf(reference);
      if (index >= 0) this.children.splice(index, 0, node); else this.children.push(node);
    } else this.children.push(node);
    return node;
  }
  removeChild(node) { this.children = this.children.filter(child => child !== node); node.parentNode = null; return node; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  replaceChildren(...nodes) { this.children = []; this.options = []; this.append(...nodes); }
  querySelector(selector) {
    if (!this._queryCache.has(selector)) {
      const child = new FakeElement('div');
      child.parentNode = this;
      this._queryCache.set(selector, child);
    }
    return this._queryCache.get(selector);
  }
  querySelectorAll(selector) {
    if (selector === '.control-row') return this._rows || [];
    return [];
  }
  addEventListener(type, handler) { (this.listeners[type] ||= []).push(handler); }
  removeEventListener() {}
  dispatch(type) { (this.listeners[type] || []).forEach(handler => handler({ target: this, preventDefault() {}, stopPropagation() {} })); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { if (name === 'src') return this.src || null; return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null; }
  removeAttribute(name) { delete this.attributes[name]; if (name === 'src') this.src = ''; }
  closest(selector) {
    if (selector === '#settingsDrawer') return elements.has('settingsDrawer') ? elements.get('settingsDrawer') : null;
    if (selector === '.control-row') {
      let node = this;
      while (node) { if (node.dataset && node.dataset.control) return node; node = node.parentNode; }
    }
    return null;
  }
  focus() {
    document.activeElement = this;
    document._emit('focusin', { target: this });
  }
}

const elements = new Map();
const elementTags = {
  cameraNameInput: 'input',
  swapNameTarget: 'select',
  applyControls: 'button',
  swapNameButton: 'button',
  reloadControls: 'button',
  revertControls: 'button',
  resetControls: 'button',
  closeDrawer: 'button',
  drawerPreviewCrosshair: 'button',
  drawerPreviewCompare: 'button',
};
function getElement(id) {
  if (!elements.has(id)) {
    const element = new FakeElement(elementTags[id] || 'div', id);
    if (id === 'overlayMode') element.value = 'off';
    if (id === 'settingsDrawer') element.classList.add('drawer');
    elements.set(id, element);
  }
  return elements.get(id);
}

const document = {
  body: new FakeElement('body'),
  documentElement: new FakeElement('html'),
  activeElement: null,
  listeners: {},
  getElementById(id) { return getElement(id); },
  createElement(tag) { return new FakeElement(tag); },
  createTextNode(text) { return String(text); },
  querySelector(selector) { return new FakeElement('div'); },
  querySelectorAll(selector) {
    if (selector === '.mode-tab' || selector === '[data-copy]' || selector === '[data-copy-aria]' || selector === '[data-language]' || selector === '[data-settings]' || selector === '[data-fullscreen]') return [];
    if (selector === '.cam-card[data-slot="0"] img.cam-stream') return [];
    return [];
  },
  addEventListener(type, handler) { (this.listeners[type] ||= []).push(handler); },
  _emit(type, event) { (this.listeners[type] || []).forEach(handler => handler(event)); },
};
document.activeElement = document.body;

let storedState = {};
const serverState = {
  controls: {
    key: '/dev/v4l/by-path/test-a', slot: 0, label: 'cam0', model: 'Test Camera',
    by_path: '/dev/v4l/by-path/test-a', device: '/dev/video0', accessible: false,
    access_error: null, hardware_control_count: 0,
    layers: [
      {
        id: 1, key: 'exposure', name: 'Exposure & Sensor',
        controls: [
          {
            id: 'exposure_auto', label: 'Exposure mode', type: 'menu',
            menu: [{ value: 1, label: 'Manual' }, { value: 3, label: 'Auto' }],
            value: 1, writable: true, supported: true,
          },
          {
            id: 'brightness', label: 'Brightness', type: 'int', min: 0, max: 100, step: 1,
            default: 50, value: 50, unit: '', writable: true, supported: true,
          },
        ],
      },
      { id: 2, key: 'color', name: 'Color & Image', controls: [] },
      {
        id: 3, key: 'optics', name: 'Optics & Geometry',
        controls: [
          {
            id: 'focus_auto', label: 'Focus mode', type: 'bool',
            value: true, writable: true, supported: true, reported: true,
            v4l2_name: 'focus_automatic_continuous', inactive: false, reason: null,
          },
          {
            id: 'focus_absolute', label: 'Focus (absolute)', type: 'int', min: 0, max: 1023, step: 1,
            default: 773, value: 773, writable: true, supported: true, reported: true,
            v4l2_name: 'focus_absolute', inactive: true, reason: null,
          },
          {
            id: 'resolution', label: 'Resolution', type: 'menu', software: true,
            value: '640x480', writable: true, supported: true, reported: true,
            menu: [
              { value: '640x480', label: '640x480 (30 fps max)' },
              { value: '1280x720', label: '1280x720 (15 fps max)' },
              { value: '1920x1080', label: '1920x1080 (5 fps max)' },
            ],
            hint: 'USB 2.0 shared bandwidth: with 3–4 cameras streaming, prefer 1280x720 for all four.',
          },
        ],
      },
    ],
  },
};

function controlValue(controlId) {
  for (const layer of serverState.controls.layers) {
    for (const control of layer.controls) {
      if (control.id === controlId) return control.value;
    }
  }
  return null;
}

function stateResolution() {
  const match = /^(\d+)x(\d+)$/.exec(String(controlValue('resolution') || '640x480'));
  return { width: Number(match[1]), height: Number(match[2]) };
}

const postLog = [];
const aliasLog = [];

function cleanAliasName(value) {
  const text = String(value || '').replace(/[\x00-\x1f\x7f]+/g, ' ').replace(/\s+/g, ' ').trim();
  return text.slice(0, 40).trim();
}

function cameraByRef(ref) {
  const text = String(ref);
  return cameraList.find(cam => String(cam.slot) === text || cam.label === text || cam.id === text || cam.by_path === text || cam.alias_key === text) || null;
}

function aliasEntry(cam) {
  return {
    key: cam.alias_key || cam.by_path || cam.label,
    slot: cam.slot,
    label: cam.label || `cam${cam.slot}`,
    by_path: cam.by_path || 'none',
    display_name: cam.display_name || '',
    effective_name: cam.effective_name || cam.display_name || cam.label || `cam${cam.slot}`,
    stereo_role: cam.stereo_role || 'unassigned',
  };
}

function jsonResponse(payload, ok = true) {
  return {
    ok,
    status: ok ? 200 : 500,
    async json() { return payload; },
    async text() { return JSON.stringify(payload); },
  };
}

async function fakeFetch(url, options = {}) {
  const pathname = String(url).split('?')[0];
  if (pathname === '/cameras.json') {
    return jsonResponse({ updated_at: '2026-01-01T00:00:00Z', count: cameraList.length, fps_tier: 'multi', fps: 10, cameras: JSON.parse(JSON.stringify(cameraList)) });
  }
  if (pathname === '/api/cameras/aliases' && options.method === 'POST') {
    const body = JSON.parse(options.body || '{}');
    aliasLog.push(body);
    if (body.action === 'rename') {
      const cam = cameraByRef(body.camera);
      if (!cam) return jsonResponse({ error: 'Unknown camera' }, false);
      const clean = cleanAliasName(body.name);
      cam.display_name = clean;
      cam.effective_name = clean || cam.label || `cam${cam.slot}`;
      return jsonResponse({ ok: true, key: cam.alias_key, display_name: clean, effective_name: cam.effective_name, camera: aliasEntry(cam) });
    }
    if (body.action === 'swap') {
      const source = cameraByRef(body.from);
      const target = cameraByRef(body.to);
      if (!source || !target || source === target) return jsonResponse({ error: 'Unknown or same camera' }, false);
      const sourceName = source.display_name || '';
      const targetName = target.display_name || '';
      source.display_name = targetName;
      target.display_name = sourceName;
      source.effective_name = targetName || source.label || `cam${source.slot}`;
      target.effective_name = sourceName || target.label || `cam${target.slot}`;
      if (body.swap_roles !== false) {
        const sourceRole = source.stereo_role || 'unassigned';
        source.stereo_role = target.stereo_role || 'unassigned';
        target.stereo_role = sourceRole;
      }
      const updated = [aliasEntry(source), aliasEntry(target)];
      return jsonResponse({ ok: true, updated, from: updated[0], to: updated[1] });
    }
    return jsonResponse({ error: 'Unsupported alias action' }, false);
  }
  if (pathname === '/api/cameras/0/controls' && (!options.method || options.method === 'GET')) {
    const payload = JSON.parse(JSON.stringify(serverState.controls));
    const camera = cameraByRef(0);
    if (camera) {
      payload.display_name = camera.display_name || '';
      payload.effective_name = camera.effective_name || camera.label || 'cam0';
      payload.alias_key = camera.alias_key || camera.by_path;
    }
    return jsonResponse(payload);
  }
  if (pathname === '/api/cameras/0/controls' && options.method === 'POST') {
    const body = JSON.parse(options.body || '{}');
    const values = body.values || { [body.control]: body.value };
    postLog.push(JSON.parse(JSON.stringify(values)));
    const results = [];
    const findControl = id => serverState.controls.layers.flatMap(layer => layer.controls).find(control => control.id === id);
    const setControl = (id, value) => {
      const control = findControl(id);
      if (!control) return null;
      const previous = control.value;
      if (control.type === 'bool') control.value = typeof value === 'boolean' ? value : !['0', 'false', ''].includes(String(value).toLowerCase());
      else control.value = value;
      return previous;
    };
    if (Object.prototype.hasOwnProperty.call(values, 'focus_absolute')) {
      // Match the real backend: setting focus_absolute disables AF first.
      setControl('focus_auto', 0);
      setControl('focus_absolute', Number(values.focus_absolute));
      results.push({ control: 'focus_absolute', status: 'applied' });
    }
    for (const layer of serverState.controls.layers) {
      for (const control of layer.controls) {
        if (control.id === 'focus_absolute') continue;
        if (Object.prototype.hasOwnProperty.call(values, control.id)) {
          const previous = setControl(control.id, values[control.id]);
          if (control.id === 'resolution') {
            results.push({
              control: 'resolution', status: 'applied', value: values[control.id],
              restart: String(previous) !== String(values[control.id]),
            });
          }
        }
      }
    }
    return jsonResponse({ ok: true, results, controls: JSON.parse(JSON.stringify(serverState.controls)) });
  }
  if (/^\/cam\d+\/state$/.test(pathname)) {
    return jsonResponse({ ok: true, result: { source: { online: true, captured_fps: 10, resolution: stateResolution() } } });
  }
  return jsonResponse({});
}

const storage = new Map();
const localStorage = {
  getItem(key) { return storage.has(key) ? storage.get(key) : null; },
  setItem(key, value) { storage.set(String(key), String(value)); },
  removeItem(key) { storage.delete(String(key)); },
};

const sandbox = {
  console,
  document,
  localStorage,
  navigator: {},
  fetch: fakeFetch,
  setTimeout: (fn, ms) => setTimeout(fn, ms),
  clearTimeout: id => clearTimeout(id),
  setInterval: () => 0,
  clearInterval: () => {},
  URL,
  URLSearchParams,
  history: { replaceState() {} },
  location: { href: 'http://webcam.example.test/', search: '' },
  addEventListener: () => {},
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
const exportCode = `
;globalThis.__webcamTest = {
  openDrawer,
  closeDrawer,
  loadControls,
  applyControls,
  revertActiveEdits,
  refreshInventory,
  refreshStates,
  getActiveLayer: () => activeLayer,
  getCurrentSlot: () => currentSlot,
  getBaseline: () => baselineValues,
  getPreviewStreamSlot: () => previewStreamSlot,
  getInventoryCameras: () => currentInventoryCameras,
  setLayer: (layer) => { activeLayer = layer; renderControls(); },
  isDirty: (id) => dirtyControls.has(id),
  getPending: (id) => pendingValues.get(id)
};
`;
vm.runInContext(source + exportCode, sandbox, { filename: 'hil_grid_client.js' });

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

(async () => {
  const api = sandbox.__webcamTest;
  const drawer = document.getElementById('settingsDrawer');
  const layerContent = document.getElementById('layerContent');
  const previewImage = document.getElementById('drawerPreviewImage');
  const previewBadge = document.getElementById('drawerPreviewBadge');
  const status = document.getElementById('drawerStatus');

  await api.openDrawer(0);
  assert(drawer.classList.contains('open'), 'drawer should open');
  assert.strictEqual(api.getActiveLayer(), 1, 'drawer should open on layer 1');
  assert.strictEqual(previewImage.getAttribute('src'), '/cam0/stream');
  assert.strictEqual(previewImage.hidden, false);
  assert(api.getPreviewStreamSlot() === 0);
  assert(previewBadge.textContent.includes('cam0'), 'preview badge should show selected slot');
  const baseline = api.getBaseline();
  assert.strictEqual(baseline.brightness, 50, 'baseline should snapshot brightness');
  assert.strictEqual(baseline.exposure_auto, 1, 'baseline should snapshot menu value');
  assert.strictEqual(baseline.resolution, '640x480', 'baseline should snapshot resolution');
  assert(Object.isFrozen(baseline), 'baseline snapshot should be immutable');

  let slider = document.getElementById('ctl_0_brightness');
  let select = document.getElementById('ctl_0_exposure_auto');
  assert(slider && select, 'controls should render');
  const rowsBefore = layerContent._rows;
  const tabCount = document.getElementById('layerTabs').children.length;

  slider.focus();
  slider.value = '70';
  slider.dispatch('input');
  slider.value = '71';
  slider.dispatch('input');
  slider.value = '73';
  slider.dispatch('input');
  assert.strictEqual(status.textContent, 'Unsaved changes');
  assert(api.isDirty('brightness'));
  assert.strictEqual(document.activeElement, slider, 'editing should keep focus on the slider');
  assert.strictEqual(postLog.length, 0, 'live preview POST should be debounced');
  await wait(90);
  assert.strictEqual(postLog.length, 0, 'rapid drag changes should coalesce before debounce');
  await wait(160);
  assert.strictEqual(postLog.length, 1, 'debounced live preview should send one POST');
  assert.deepStrictEqual(postLog[0], { brightness: 73 }, 'live preview should send the latest coalesced value');

  select.focus();
  select.value = '3';
  select.dispatch('change');
  await wait(240);
  assert.deepStrictEqual(postLog[postLog.length - 1], { exposure_auto: '3' });

  await api.refreshInventory();
  await api.refreshStates();
  await api.loadControls(false);
  await wait(40);
  assert(drawer.classList.contains('open'), 'poll must keep drawer open');
  assert.strictEqual(api.getActiveLayer(), 1, 'poll must keep active layer');
  assert.strictEqual(layerContent._rows, rowsBefore, 'poll must not re-render controls via innerHTML');
  assert.strictEqual(previewImage.getAttribute('src'), '/cam0/stream', 'poll must not reset preview stream');
  assert.strictEqual(document.getElementById('layerTabs').children.length, tabCount);
  assert.strictEqual(status.textContent, 'Unsaved changes');
  assert.strictEqual(String(document.getElementById('ctl_0_brightness').value), '73');
  assert.strictEqual(String(document.getElementById('ctl_0_exposure_auto').value), '3');
  assert.strictEqual(api.getPending('brightness'), 73);
  assert.strictEqual(document.activeElement, select, 'poll must not steal focus');

  const postsBeforeClose = postLog.length;
  await api.closeDrawer();
  assert(!drawer.classList.contains('open'), 'close should close drawer');
  assert.strictEqual(previewImage.getAttribute('src'), null, 'close must detach preview stream');
  assert.strictEqual(api.getPreviewStreamSlot(), null);
  assert.strictEqual(postLog.length, postsBeforeClose + 1, 'close with dirty edits should restore baseline');
  const baselineControls = JSON.parse(JSON.stringify(baseline));
  delete baselineControls.display_name;
  assert.deepStrictEqual(postLog[postLog.length - 1], baselineControls, 'close should send exact baseline snapshot');
  assert.strictEqual(serverState.controls.layers[0].controls[1].value, 50);
  assert.strictEqual(serverState.controls.layers[0].controls[0].value, 1);

  postLog.length = 0;
  await api.openDrawer(0);
  assert.strictEqual(previewImage.getAttribute('src'), '/cam0/stream');
  slider = document.getElementById('ctl_0_brightness');
  slider.focus();
  slider.value = '88';
  slider.dispatch('input');
  await wait(240);
  assert.deepStrictEqual(postLog[postLog.length - 1], { brightness: 88 });
  const postsBeforeApply = postLog.length;
  document.activeElement = document.getElementById('applyControls');
  await api.applyControls();
  assert(drawer.classList.contains('open'), 'apply must keep drawer open');
  assert.strictEqual(status.textContent, 'Saved');
  assert.strictEqual(document.activeElement.id, 'ctl_0_brightness', 'apply should restore focus');
  assert.strictEqual(postLog.length, postsBeforeApply + 1, 'apply should commit dirty values');
  assert.strictEqual(serverState.controls.layers[0].controls[1].value, 88);
  assert.strictEqual(api.getBaseline().brightness, 88, 'apply should update baseline snapshot');
  assert(!api.isDirty('brightness'));

  const postsAfterApply = postLog.length;
  await api.closeDrawer();
  assert(!drawer.classList.contains('open'));
  assert.strictEqual(postLog.length, postsAfterApply, 'close after apply must not revert committed edits');
  assert.strictEqual(serverState.controls.layers[0].controls[1].value, 88);

  postLog.length = 0;
  await api.openDrawer(0);
  slider = document.getElementById('ctl_0_brightness');
  slider.focus();
  slider.value = '61';
  slider.dispatch('input');
  await wait(240);
  assert.deepStrictEqual(postLog[postLog.length - 1], { brightness: 61 });
  const postsBeforeRevert = postLog.length;
  await api.revertActiveEdits();
  assert(drawer.classList.contains('open'), 'revert should keep drawer open');
  assert.strictEqual(status.textContent, 'Saved');
  assert.strictEqual(String(document.getElementById('ctl_0_brightness').value), '88');
  assert.strictEqual(serverState.controls.layers[0].controls[1].value, 88);
  assert(!api.isDirty('brightness'));
  assert.strictEqual(postLog.length, postsBeforeRevert + 1);
  const postsAfterRevert = postLog.length;
  await api.closeDrawer();
  assert.strictEqual(postLog.length, postsAfterRevert, 'close after revert must not send another revert');

  // Resolution selection: live preview restart reconnect, revert on close, and Apply persistence.
  postLog.length = 0;
  await api.openDrawer(0);
  assert.strictEqual(api.getBaseline().resolution, '640x480');
  api.setLayer(3);
  let resolutionSelect = document.getElementById('ctl_0_resolution');
  assert(resolutionSelect, 'resolution dropdown should render in Layer 3');
  const previewSrcBeforeResolution = previewImage.getAttribute('src');
  resolutionSelect.focus();
  resolutionSelect.value = '1280x720';
  resolutionSelect.dispatch('change');
  assert.strictEqual(status.textContent, 'Unsaved changes');
  assert(api.isDirty('resolution'));
  assert.strictEqual(previewImage.getAttribute('src'), previewSrcBeforeResolution, 'resolution edit must not reset preview before state confirms');
  await wait(240);
  assert.deepStrictEqual(postLog[postLog.length - 1], { resolution: '1280x720' });
  assert.strictEqual(controlValue('resolution'), '1280x720');
  await wait(380);
  assert(previewImage.getAttribute('src').startsWith('/cam0/stream?resolution=1280x720'), 'preview should reconnect once state reports new dimensions');
  assert.strictEqual(document.activeElement, resolutionSelect, 'resolution edit must keep focus');
  const previewSrcAfterRestart = previewImage.getAttribute('src');
  await api.refreshInventory();
  await api.refreshStates();
  await api.loadControls(false);
  await wait(40);
  assert.strictEqual(previewImage.getAttribute('src'), previewSrcAfterRestart, 'polls must keep restarted preview stream stable');
  const postsBeforeResolutionClose = postLog.length;
  await api.closeDrawer();
  assert.strictEqual(postLog.length, postsBeforeResolutionClose + 1);
  assert.strictEqual(postLog[postLog.length - 1].resolution, '640x480', 'close should restore baseline resolution');
  assert.strictEqual(controlValue('resolution'), '640x480');
  assert.strictEqual(previewImage.getAttribute('src'), null);

  postLog.length = 0;
  await api.openDrawer(0);
  api.setLayer(3);
  resolutionSelect = document.getElementById('ctl_0_resolution');
  resolutionSelect.focus();
  resolutionSelect.value = '1920x1080';
  resolutionSelect.dispatch('change');
  await wait(240);
  await wait(380);
  assert(previewImage.getAttribute('src').startsWith('/cam0/stream?resolution=1920x1080'));
  await api.applyControls();
  assert.strictEqual(status.textContent, 'Saved');
  assert.strictEqual(api.getBaseline().resolution, '1920x1080');
  assert.strictEqual(controlValue('resolution'), '1920x1080');
  const postsBeforeAppliedResolutionClose = postLog.length;
  await api.closeDrawer();
  assert.strictEqual(postLog.length, postsBeforeAppliedResolutionClose, 'close after applied resolution must not revert');
  assert.strictEqual(controlValue('resolution'), '1920x1080');

  // Custom camera display name edit, poll focus protection, Apply, and one-click cable-swap rename.
  aliasLog.length = 0;
  await api.openDrawer(0);
  const nameInput = document.getElementById('cameraNameInput');
  const drawerTitle = document.getElementById('drawerTitle');
  assert(nameInput, 'camera name input should exist');
  assert.strictEqual(nameInput.value, '');
  assert.strictEqual(api.getBaseline().display_name, '');
  nameInput.focus();
  nameInput.value = '  Left   Stereo  ';
  nameInput.dispatch('input');
  assert.strictEqual(status.textContent, 'Unsaved changes');
  assert(api.isDirty('display_name'));
  assert.strictEqual(document.activeElement, nameInput);
  const nameRowsBefore = layerContent._rows;
  await api.refreshInventory();
  await api.refreshStates();
  await api.loadControls(false);
  await wait(40);
  assert.strictEqual(nameInput.value, '  Left   Stereo  ', 'poll must not overwrite typed camera name');
  assert.strictEqual(document.activeElement, nameInput, 'poll must not steal name input focus');
  assert.strictEqual(layerContent._rows, nameRowsBefore, 'poll must not re-render drawer while naming');
  assert.strictEqual(aliasLog.length, 0, 'typing a name must not spam the alias API');
  document.activeElement = document.getElementById('applyControls');
  await api.applyControls();
  assert.strictEqual(aliasLog.length, 1);
  assert.strictEqual(aliasLog[0].action, 'rename');
  assert.strictEqual(status.textContent, 'Saved');
  assert.strictEqual(drawerTitle.textContent, 'Left Stereo');
  assert.strictEqual(nameInput.value, 'Left Stereo');
  assert.strictEqual(api.getBaseline().display_name, 'Left Stereo');
  assert.strictEqual(cameraList[0].effective_name, 'Left Stereo');
  assert.strictEqual(document.activeElement.id, 'cameraNameInput');
  const aliasesBeforeClose = aliasLog.length;
  await api.closeDrawer();
  assert.strictEqual(aliasLog.length, aliasesBeforeClose, 'closing after applied name must not rename again');

  await api.openDrawer(0);
  assert.strictEqual(document.getElementById('cameraNameInput').value, 'Left Stereo');
  assert.strictEqual(document.getElementById('drawerTitle').textContent, 'Left Stereo');
  const swapSelect = document.getElementById('swapNameTarget');
  assert(swapSelect && swapSelect.options && swapSelect.options.length >= 1, 'swap target list should include the other camera');
  swapSelect.value = 'cam1';
  document.getElementById('swapNameButton').dispatch('click');
  await wait(60);
  assert.strictEqual(aliasLog[aliasLog.length - 1].action, 'swap');
  assert.strictEqual(aliasLog[aliasLog.length - 1].swap_roles, true);
  assert.strictEqual(cameraList[0].effective_name, 'Right Stereo');
  assert.strictEqual(cameraList[1].effective_name, 'Left Stereo');
  assert.strictEqual(document.getElementById('cameraNameInput').value, 'Right Stereo');
  assert.strictEqual(document.getElementById('drawerTitle').textContent, 'Right Stereo');
  assert.strictEqual(api.getBaseline().display_name, 'Right Stereo');
  const aliasesBeforeSwapClose = aliasLog.length;
  await api.closeDrawer();
  assert.strictEqual(aliasLog.length, aliasesBeforeSwapClose, 'closing after name swap must not re-swap');
  assert.strictEqual(cameraList[0].effective_name, 'Right Stereo');

  // Manual focus: inactive focus_absolute remains editable, live preview/Apply
  // disable AF in the same batch, and Escape/Close restores the baseline AF state.
  postLog.length = 0;
  await api.openDrawer(0);
  api.setLayer(3);
  const focusAuto = document.getElementById('ctl_0_focus_auto');
  let focusAbsolute = document.getElementById('ctl_0_focus_absolute');
  assert(focusAuto && focusAbsolute, 'focus mode and focus_absolute should render in Layer 3');
  assert.strictEqual(focusAbsolute.disabled, false, 'inactive focus_absolute must remain editable');
  assert.strictEqual(api.getBaseline().focus_auto, true, 'baseline should snapshot auto-focus state');
  assert.strictEqual(api.getBaseline().focus_absolute, 773, 'baseline should snapshot focus_absolute');
  focusAbsolute.focus();
  focusAbsolute.value = '600';
  focusAbsolute.dispatch('input');
  assert(api.isDirty('focus_absolute'), 'focus_absolute edit should be dirty');
  assert(api.isDirty('focus_auto'), 'moving focus_absolute should mark auto-focus disabled');
  assert.strictEqual(focusAuto.checked, false, 'focus mode toggle should reflect manual focus');
  await wait(240);
  assert.deepStrictEqual(postLog[postLog.length - 1], { focus_auto: 0, focus_absolute: 600 });
  assert.strictEqual(controlValue('focus_auto'), false, 'live preview should disable auto-focus');
  assert.strictEqual(controlValue('focus_absolute'), 600, 'live preview should apply focus_absolute');

  const postsBeforeEscape = postLog.length;
  document._emit('keydown', { key: 'Escape', preventDefault() {}, stopPropagation() {} });
  await wait(140);
  assert(!drawer.classList.contains('open'), 'Escape should close the drawer');
  assert(postLog.length >= postsBeforeEscape + 1, 'Escape should revert dirty focus edits');
  const escapeRestore = postLog[postLog.length - 1];
  assert.strictEqual(escapeRestore.focus_auto, true, 'revert should restore baseline auto-focus');
  assert.strictEqual(escapeRestore.focus_absolute, 773, 'revert should restore baseline focus_absolute');
  assert.strictEqual(controlValue('focus_auto'), true, 'auto-focus should be restored on Escape');
  assert.strictEqual(controlValue('focus_absolute'), 773, 'focus_absolute should be restored on Escape');

  postLog.length = 0;
  await api.openDrawer(0);
  api.setLayer(3);
  focusAbsolute = document.getElementById('ctl_0_focus_absolute');
  focusAbsolute.focus();
  focusAbsolute.value = '650';
  focusAbsolute.dispatch('input');
  await wait(240);
  await api.applyControls();
  assert.strictEqual(status.textContent, 'Saved');
  assert.strictEqual(api.getBaseline().focus_auto, false, 'apply should commit manual focus mode');
  assert.strictEqual(api.getBaseline().focus_absolute, 650, 'apply should commit focus_absolute');
  assert(!api.isDirty('focus_absolute') && !api.isDirty('focus_auto'));
  const postsAfterFocusApply = postLog.length;
  await api.closeDrawer();
  assert.strictEqual(postLog.length, postsAfterFocusApply, 'close after applied focus must not revert');
  assert.strictEqual(controlValue('focus_auto'), false);
  assert.strictEqual(controlValue('focus_absolute'), 650);

  postLog.length = 0;
  await api.openDrawer(0);
  api.setLayer(3);
  const focusAutoToggle = document.getElementById('ctl_0_focus_auto');
  focusAutoToggle.focus();
  focusAutoToggle.checked = true;
  focusAutoToggle.dispatch('change');
  await wait(240);
  assert.deepStrictEqual(postLog[postLog.length - 1], { focus_auto: 1 });
  const postsBeforeFocusRevert = postLog.length;
  await api.revertActiveEdits();
  assert.strictEqual(postLog.length, postsBeforeFocusRevert + 1);
  assert.strictEqual(postLog[postLog.length - 1].focus_auto, false, 'revert should restore manual focus baseline');
  assert.strictEqual(controlValue('focus_auto'), false);
  await api.closeDrawer();

  console.log('webcam drawer runtime check OK: live preview, debounced preview, focus manual/AF batch and revert, resolution reconnect, revert on close, alias naming/swap, and apply persistence');
})().catch(error => {
  console.error(error);
  process.exit(1);
});

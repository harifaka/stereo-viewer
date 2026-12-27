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
function getElement(id) {
  if (!elements.has(id)) {
    const element = new FakeElement('div', id);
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
      { id: 3, key: 'optics', name: 'Optics & Geometry', controls: [] },
    ],
  },
};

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
    return jsonResponse({ updated_at: '2026-01-01T00:00:00Z', count: INITIAL_CAMERAS.length, fps_tier: 'multi', fps: 10, cameras: INITIAL_CAMERAS });
  }
  if (pathname === '/api/cameras/0/controls' && (!options.method || options.method === 'GET')) {
    return jsonResponse(JSON.parse(JSON.stringify(serverState.controls)));
  }
  if (pathname === '/api/cameras/0/controls' && options.method === 'POST') {
    const body = JSON.parse(options.body || '{}');
    const values = body.values || { [body.control]: body.value };
    for (const layer of serverState.controls.layers) {
      for (const control of layer.controls) {
        if (Object.prototype.hasOwnProperty.call(values, control.id)) control.value = values[control.id];
      }
    }
    return jsonResponse({ ok: true, results: [], controls: JSON.parse(JSON.stringify(serverState.controls)) });
  }
  if (/^\/cam\d+\/state$/.test(pathname)) {
    return jsonResponse({ ok: true, result: { source: { online: true, captured_fps: 10, resolution: { width: 640, height: 480 } } } });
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
  fetch: fakeFetch,
  setTimeout: () => 0,
  clearTimeout: () => {},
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
  refreshInventory,
  refreshStates,
  getActiveLayer: () => activeLayer,
  getCurrentSlot: () => currentSlot,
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
  api.openDrawer(0);
  await wait(40);
  assert(drawer.classList.contains('open'), 'drawer should open');
  assert.strictEqual(api.getActiveLayer(), 1, 'drawer should open on layer 1');
  let slider = document.getElementById('ctl_0_brightness');
  let select = document.getElementById('ctl_0_exposure_auto');
  assert(slider && select, 'controls should render');

  slider.focus();
  slider.value = '73';
  slider.dispatch('input');
  select.focus();
  select.value = '3';
  select.dispatch('change');
  assert.strictEqual(document.getElementById('drawerStatus').textContent, 'Unsaved changes');
  assert(api.isDirty('brightness') && api.isDirty('exposure_auto'));
  const rowsBefore = layerContent._rows;
  const tabCount = document.getElementById('layerTabs').children.length;

  await api.refreshInventory();
  await api.refreshStates();
  await api.loadControls(false);
  await wait(40);
  assert(drawer.classList.contains('open'), 'poll must keep drawer open');
  assert.strictEqual(api.getActiveLayer(), 1, 'poll must keep active layer');
  assert.strictEqual(layerContent._rows, rowsBefore, 'poll must not re-render controls via innerHTML');
  assert.strictEqual(document.getElementById('drawerStatus').textContent, 'Unsaved changes');
  assert.strictEqual(String(document.getElementById('ctl_0_brightness').value), '73');
  assert.strictEqual(String(document.getElementById('ctl_0_exposure_auto').value), '3');
  assert.strictEqual(api.getPending('brightness'), 73);

  document.activeElement = document.getElementById('applyControls');
  await api.applyControls();
  assert(drawer.classList.contains('open'), 'apply must keep drawer open');
  assert.strictEqual(document.getElementById('drawerStatus').textContent, 'Saved');
  assert.strictEqual(document.activeElement.id, 'ctl_0_exposure_auto');
  assert.strictEqual(String(document.getElementById('ctl_0_brightness').value), '73');
  assert.strictEqual(String(document.getElementById('ctl_0_exposure_auto').value), '3');
  assert.strictEqual(serverState.controls.layers[0].controls[1].value, 73);
  assert.strictEqual(String(serverState.controls.layers[0].controls[0].value), '3');
  assert(!api.isDirty('brightness'));
  console.log('webcam drawer runtime check OK: polls preserve focus/edits and Apply persists');
})().catch(error => {
  console.error(error);
  process.exit(1);
});

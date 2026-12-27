/* Runtime JS regression check for /multi-camera HIL card rendering and polling.
 * Run with: node tests/multi_camera_runtime_test.js
 */
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const assert = require('assert');

const templatePath = path.join(__dirname, '..', 'templates', 'multi_camera.html');
const html = fs.readFileSync(templatePath, 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match => match[1]);
assert(scripts.length > 0, 'multi_camera.html must contain the client script');
const source = scripts[scripts.length - 1];

const HIL_CAMERAS = Array.from({ length: 4 }, (_, index) => ({
  id: `cam${index}`,
  label: `cam${index}`,
  display_name: index === 0 ? 'Left Stereo' : '',
  effective_name: index === 0 ? 'Left Stereo' : `cam${index}`,
  slot: index,
  model: index === 2 ? 'USB V4L2 Camera' : 'SIGMASTAR FHD Camera',
  by_path: `/dev/v4l/by-path/test-cam${index}`,
  usb_port: `1-${index + 1}`,
  device: `/dev/video${index}`,
  port: 8080 + index,
  format: 'MJPEG',
  encoder: 'HW',
  fps: 10,
  resolution: '640x480',
  online: true,
  active: true,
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
    this.srcObject = null;
    this.parentNode = null;
    this._queryCache = new Map();
    this._innerHTML = '';
  }
  get className() { return [...this.classList.values].join(' '); }
  set className(value) { this.classList.values = new Set(String(value).split(/\s+/).filter(Boolean)); }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(value) { this._innerHTML = String(value); }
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
      if (index >= 0) this.children.splice(index, 0, node);
      else this.children.push(node);
    } else {
      this.children.push(node);
    }
    return node;
  }
  removeChild(node) {
    this.children = this.children.filter(child => child !== node);
    node.parentNode = null;
    return node;
  }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  replaceChildren(...nodes) {
    this.children = [];
    this.options = [];
    this.append(...nodes);
  }
  querySelector(selector) {
    if (!this._queryCache.has(selector)) {
      const child = new FakeElement(selector === 'img' ? 'img' : (selector === 'video' ? 'video' : 'div'));
      child.parentNode = this;
      this._queryCache.set(selector, child);
    }
    return this._queryCache.get(selector);
  }
  querySelectorAll() { return []; }
  addEventListener(type, handler) { (this.listeners[type] ||= []).push(handler); }
  removeEventListener() {}
  setAttribute(name, value) {
    this.attributes[name] = String(value);
    if (name === 'aria-label') this.ariaLabel = String(value);
  }
  getAttribute(name) {
    if (name === 'src') return this.src || null;
    return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null;
  }
  removeAttribute(name) {
    delete this.attributes[name];
    if (name === 'src') this.src = '';
    if (name === 'data-live') delete this.dataset.live;
  }
  closest() { return null; }
  focus() {}
}

class FakeOption {
  constructor(text, value) {
    this.tagName = 'OPTION';
    this.text = text;
    this.textContent = text;
    this.value = String(value);
    this.selected = false;
  }
}

const elements = new Map();
function getElement(id) {
  if (!elements.has(id)) {
    const element = new FakeElement('div', id);
    if (id === 'processingMode') element.value = 'preview';
    if (id === 'overlayMode') element.value = 'off';
    elements.set(id, element);
  }
  return elements.get(id);
}

const document = {
  body: new FakeElement('body'),
  documentElement: new FakeElement('html'),
  activeElement: null,
  _idCounter: 0,
  getElementById(id) { return getElement(id); },
  createElement(tag) { return new FakeElement(tag); },
  createTextNode(text) { return String(text); },
  querySelector(selector) { return new FakeElement('div'); },
  querySelectorAll() { return []; },
  addEventListener() {},
};
document.activeElement = document.body;

const storage = new Map();
const localStorage = {
  getItem(key) { return storage.has(key) ? storage.get(key) : null; },
  setItem(key, value) { storage.set(String(key), String(value)); },
  removeItem(key) { storage.delete(String(key)); },
};
const sessionStorage = {
  getItem(key) { return storage.has(`session:${key}`) ? storage.get(`session:${key}`) : null; },
  setItem(key, value) { storage.set(`session:${key}`, String(value)); },
  removeItem(key) { storage.delete(`session:${key}`); },
};

function jsonResponse(payload, ok = true) {
  return {
    ok,
    status: ok ? 200 : 500,
    async json() { return payload; },
    async text() { return JSON.stringify(payload); },
  };
}

async function fakeFetch(url) {
  const pathname = String(url).split('?')[0];
  if (pathname === '/api/webcam/config') {
    return jsonResponse({
      configured: true,
      baseUrl: 'http://hil.example.test',
      publicUrl: 'http://hil.example.test',
      internalUrl: 'http://hil.example.test',
      cameras: HIL_CAMERAS,
      error: null,
    });
  }
  if (pathname === '/api/tap-settings') {
    return jsonResponse({ enabled: false, cameraSlots: [1, 2], composite: true, backend: 'auto', maxPoints: 80, holdFrames: 12 });
  }
  if (pathname === '/api/multiview/settings') {
    return jsonResponse({
      mode: 'preview', referenceSlot: 1, detector: 'ORB', rgbSlot: 1, thermalSlots: [1, 2],
      overlayOpacity: 0.55, pictureInPicture: true, thermalLeftSlot: 1, thermalRightSlot: 2,
      claheClip: 3, slamReferenceSlot: 1,
    });
  }
  if (pathname === '/api/charuco') {
    return jsonResponse({
      squaresX: 5, squaresY: 7, squareSizeMm: 30, markerSizeMm: 22, referenceSlot: 1, message: '',
    });
  }
  if (/^\/api\/webcam\/cam\d+\/state$/.test(pathname)) {
    return jsonResponse({ result: { source: { online: true, captured_fps: 10, resolution: { width: 640, height: 480 } } } });
  }
  return jsonResponse({});
}

const intervals = [];
const sandbox = {
  console,
  document,
  localStorage,
  sessionStorage,
  navigator: {},
  location: { href: 'http://stereo.example.test/multi-camera', reload() {} },
  history: { replaceState() {} },
  URL,
  URLSearchParams,
  Option: FakeOption,
  fetch: fakeFetch,
  setTimeout: () => 0,
  clearTimeout: () => {},
  setInterval: (fn) => { intervals.push(fn); return intervals.length; },
  clearInterval: () => {},
  addEventListener: () => {},
  consoleWarn: () => {},
};
sandbox.window = sandbox;
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
const exportCode = `
;globalThis.__multiCameraTest = {
  cameraCards,
  configuredCameras,
  grid,
  syncCameraCards,
  renderCameraSettings,
  hilSettingsFromConfig,
  refreshHilMetadata,
  getCaptureSource: () => captureSource
};
`;
vm.runInContext(source + exportCode, sandbox, { filename: 'multi_camera_client.js' });

(async () => {
  await new Promise(resolve => setTimeout(resolve, 50));
  const api = sandbox.__multiCameraTest;
  assert(api, 'test hooks missing');
  assert.strictEqual(api.getCaptureSource(), 'hil', 'HIL source should auto-select when configured');
  assert.strictEqual(api.cameraCards.size, 4, 'all 4 HIL cameras should create keyed cards');
  assert.strictEqual(api.grid.children.length, 4, '4 cards should be mounted in the grid');
  const firstCards = [...api.cameraCards.values()].map(item => item.card);
  for (const item of api.cameraCards.values()) {
    assert(item.key && item.key.includes('|'), 'structural key should be stored');
    assert(item.card.dataset.structuralKey, 'card dataset key should be set');
    assert(item.card.querySelector, 'card factory should return a valid object with DOM access');
  }
  assert.strictEqual(api.cameraCards.get(1).title.textContent, 'Left Stereo');
  assert.strictEqual(api.cameraCards.get(1).idBadge.textContent, 'cam0');
  assert.strictEqual(api.cameraCards.get(1).idBadge.hidden, false);
  const card0Image = api.cameraCards.get(1).image;
  card0Image.src = '/api/webcam/cam0/stream?start=1';
  const renamedCameras = HIL_CAMERAS.map((camera, index) => (
    index === 0 ? { ...camera, display_name: 'Main Left', effective_name: 'Main Left' } : camera
  ));
  api.renderCameraSettings(api.hilSettingsFromConfig({ cameras: renamedCameras }), { preserveLive: true });
  assert.strictEqual(api.cameraCards.get(1).title.textContent, 'Main Left', 'poll should update effective name text in place');
  assert.strictEqual(api.cameraCards.get(1).idBadge.textContent, 'cam0', 'technical camN badge should stay intact');
  assert.strictEqual(api.cameraCards.get(1).card, firstCards[0], 'label update must not rebuild the card node');
  assert.strictEqual(card0Image.src, '/api/webcam/cam0/stream?start=1', 'label update must not reset active stream img');
  const settings = api.hilSettingsFromConfig({ cameras: HIL_CAMERAS });
  api.renderCameraSettings(settings);
  await api.refreshHilMetadata();
  assert.strictEqual(api.cameraCards.size, 4, 'poll should keep all 4 cards');
  assert.strictEqual(api.grid.children.length, 4, 'poll should keep grid children stable');
  const secondCards = [...api.cameraCards.values()].map(item => item.card);
  firstCards.forEach((card, index) => {
    assert.strictEqual(secondCards[index], card, 'poll must not rebuild existing HIL card nodes');
  });
  console.log('multi_camera runtime check OK: 4 HIL cards rendered and polled in place');
})().catch(error => {
  console.error(error);
  process.exit(1);
});

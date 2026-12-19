// Desktop window for the existing web UI. It asks for the fast graphics card, which browsers
// on laptops with two cards usually don't use.
const { app, BrowserWindow, Menu, protocol, shell } = require('electron');
const { readFile } = require('node:fs/promises');
const path = require('node:path');

const UI = path.join(__dirname, 'ui-dist');
// A fixed address keeps saved brains and layout between runs; Ollama accepts app:// pages by default.
const HOME = 'app://cortex/';
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.woff2': 'font/woff2',
};

app.commandLine.appendSwitch('force_high_performance_gpu');
protocol.registerSchemesAsPrivileged([
  { scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } },
]);

/** Serves the built UI, and nothing outside its folder. */
async function serve(request) {
  try {
    const name = decodeURIComponent(new URL(request.url).pathname);
    const file = path.join(UI, name === '/' ? 'index.html' : name);
    if (!file.startsWith(UI + path.sep)) return new Response('Not found', { status: 404 });
    const type = TYPES[path.extname(file).toLowerCase()] ?? 'application/octet-stream';
    return new Response(await readFile(file), { headers: { 'content-type': type } });
  } catch {
    return new Response('Not found', { status: 404 });
  }
}

let window = null;

function open() {
  window = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    show: false,
    backgroundColor: '#0b0d12',
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  window.once('ready-to-show', () => {
    window.maximize();
    window.show();
  });
  window.on('closed', () => (window = null));
  // Links open in the normal browser; the window itself never leaves the UI.
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:/.test(url)) shell.openExternal(url);
    return { action: 'deny' };
  });
  window.webContents.on('will-navigate', (event, url) => {
    if (!url.startsWith(HOME)) event.preventDefault();
  });
  window.webContents.on('before-input-event', (event, input) => {
    if (input.type !== 'keyDown') return;
    if (input.key === 'F11') window.setFullScreen(!window.isFullScreen());
    else if (input.key === 'F12') window.webContents.toggleDevTools();
    else return;
    event.preventDefault();
  });
  window.loadURL(HOME);
}

// One copy at a time: two would fight over the same saved brains.
if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (!window) return;
    if (window.isMinimized()) window.restore();
    window.focus();
  });
  app.on('window-all-closed', () => app.quit());
  app.whenReady().then(() => {
    Menu.setApplicationMenu(null);
    protocol.handle('app', serve);
    open();
  });
}

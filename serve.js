// Tiny local web server, so pages can read files that training is still writing (browsers block that for file:// pages).
//   node serve.js            then open http://localhost:8080/learning_to_walk/reel.html
// Only listens on this computer (127.0.0.1). No dependencies.
const http = require('http'), fs = require('fs'), path = require('path');
const ROOT = __dirname, PORT = +process.env.PORT || 8080;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.jsonl': 'text/plain', '.csv': 'text/csv', '.png': 'image/png', '.md': 'text/plain' };

http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0]);
  // list the snapshot files of an example's runs, newest first: /learning_to_walk/runs/
  if (url.endsWith('/runs/')) {
    const dir = path.join(ROOT, url);
    if (!dir.startsWith(ROOT) || !fs.existsSync(dir)) { res.writeHead(404); return res.end(); }
    const list = fs.readdirSync(dir).filter(f => f.endsWith('.checkpoints.jsonl'))
      .map(f => ({ name: f.replace('.checkpoints.jsonl', ''), modified: fs.statSync(path.join(dir, f)).mtimeMs }))
      .sort((a, b) => b.modified - a.modified);
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
    return res.end(JSON.stringify(list));
  }
  const file = path.normalize(path.join(ROOT, url.endsWith('/') ? url + 'index.html' : url));
  if (!file.startsWith(ROOT + path.sep)) { res.writeHead(403); return res.end(); } // stay inside the repo
  fs.readFile(file, (err, data) => {
    if (err) { res.writeHead(404); return res.end('Not found'); }
    res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(data);
  });
}).listen(PORT, '127.0.0.1', () => console.log(`Serving ${ROOT} at http://localhost:${PORT}/learning_to_walk/reel.html`));

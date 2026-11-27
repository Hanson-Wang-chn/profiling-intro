"""
================================================================================
tools/serve_traces.py — 无头服务器 + Mac 远程查看 Perfetto 轨迹的本地 Web 服务
================================================================================

解决什么痛点？
    教程原文使用 `uvx trace-util` 把 trace 上传到公开 Hugging Face Bucket 来生成
    Perfetto 链接。但在无头开发机上：
      1) 既不需要、也不应该把实验轨迹上传到公网存储桶；
      2) 每次手动 `scp` 回 Mac 再拖进网页太繁琐。

本工具的优雅解法（零额外依赖，纯 Python 标准库）：
    1. 在服务器本地 `127.0.0.1:8765` 启动轻量 HTTP 服务（不暴露公网端口，安全）；
    2. 你在 Mac 上通过 SSH 端口转发（或 Cursor / VS Code Remote SSH 自动转发 8765 端口）：
           ssh -L 8765:127.0.0.1:8765 <你的用户名>@<服务器地址>
    3. 在 Mac 浏览器打开 http://127.0.0.1:8765 ，就能看到本仓库所有轨迹列表：
       - 点击「在 Perfetto 中一键打开」：通过 Perfetto 官方 postMessage API 直接把
         轨迹内存流送入 https://ui.perfetto.dev （全程只在你的 Mac 浏览器内存里流转，
         不上传任何云端，Chrome / Edge / Safari 均可用！）；
       - 点击「终端体检摘要」：在网页里直接预览每个 Step 的 GPU 内核、Occupancy 和诊断建议；
       - 点击「查看统计表 (.txt)」：直接阅读同名的 key_averages 统计表；
       - 点击「下载 .json」：保存到 Mac 本地，也可拖入 chrome://tracing 或 ui.perfetto.dev。

用法：
    .venv/bin/python tools/serve_traces.py --port 8765
"""

import argparse
import html
import json
import os
import sys
import urllib.parse
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# 复用同目录下 analyze_trace.py 的解析能力，在网页中也能一键预览诊断摘要
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import analyze_trace  # noqa: E402


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>PyTorch Profiling Trace 浏览台 (Mac 远程直连 Perfetto)</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --card-hover: #26354d;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #10b981;
      --accent-hover: #059669;
      --blue: #38bdf8;
      --border: #334155;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 28px 20px 60px;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }
    .container { max-width: 1120px; margin: 0 auto; }
    header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 18px;
      margin-bottom: 24px;
    }
    h1 { margin: 0 0 8px; font-size: 1.55rem; }
    .subtitle { color: var(--muted); font-size: 0.94rem; margin: 0; }
    .tip {
      margin-top: 14px;
      background: rgba(16, 185, 129, 0.1);
      border: 1px solid rgba(16, 185, 129, 0.35);
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 0.88rem;
      color: #a7f3d0;
    }
    .group { margin-bottom: 26px; }
    .group-title {
      font-size: 1.05rem;
      font-weight: 600;
      color: var(--blue);
      margin: 0 0 10px;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }
    table { width: 100%; border-collapse: collapse; }
    th, td {
      text-align: left;
      padding: 11px 14px;
      border-bottom: 1px solid var(--border);
      font-size: 0.9rem;
    }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: var(--card-hover); }
    th { color: var(--muted); font-weight: 600; font-size: 0.82rem; text-transform: uppercase; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.86rem; }
    .actions { display: flex; flex-wrap: wrap; gap: 8px; }
    button, a.btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 6px 11px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #0f172a;
      color: var(--text);
      font-size: 0.82rem;
      cursor: pointer;
      text-decoration: none;
      transition: all 0.15s ease;
    }
    button:hover, a.btn:hover { border-color: var(--blue); color: #fff; }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #052e16;
      font-weight: 600;
    }
    button.primary:hover { background: var(--accent-hover); color: #ecfdf5; }
    #status {
      position: fixed;
      bottom: 18px;
      right: 18px;
      background: #1e293b;
      border: 1px solid var(--accent);
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 0.88rem;
      box-shadow: 0 10px 25px rgba(0, 0, 0, 0.45);
      display: none;
      z-index: 100;
    }
    dialog {
      width: min(980px, 94vw);
      max-height: 85vh;
      background: #0b1220;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0;
    }
    dialog::backdrop { background: rgba(2, 6, 23, 0.75); }
    .modal-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 14px 18px;
      border-bottom: 1px solid var(--border);
    }
    .modal-body {
      padding: 16px 18px;
      overflow: auto;
      max-height: calc(85vh - 58px);
    }
    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.82rem;
      line-height: 1.48;
    }
    .empty {
      padding: 28px;
      text-align: center;
      color: var(--muted);
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>🔬 PyTorch Profiling Trace 浏览台</h1>
      <p class="subtitle">
        当前目录：<code>__TRACES_DIR__</code> · 零云端上传，点击按钮即可把轨迹直传 Mac 浏览器中的 Perfetto UI
      </p>
      <div class="tip">
        💡 Perfetto 浏览快捷键：<strong>W / S</strong> 缩放时间轴，<strong>A / D</strong> 左右平移，<strong>F</strong> 聚焦选中事件，鼠标框选可测两点间精确微秒差。
        如果浏览器拦截了弹窗，请允许 <code>127.0.0.1</code> 弹出窗口，或点击「下载 .json」后手动拖入 <a href="https://ui.perfetto.dev" target="_blank" style="color:#6ee7b7">ui.perfetto.dev</a>。
      </div>
    </header>
    __BODY_HTML__
  </div>

  <div id="status"></div>

  <dialog id="viewer">
    <div class="modal-head">
      <strong id="modal-title" class="mono"></strong>
      <button onclick="document.getElementById('viewer').close()">关闭</button>
    </div>
    <div class="modal-body">
      <pre id="modal-content"></pre>
    </div>
  </dialog>

  <script>
    function showStatus(msg, autoHideMs = 4500) {
      const el = document.getElementById('status');
      el.textContent = msg;
      el.style.display = 'block';
      clearTimeout(window.__stTimer);
      if (autoHideMs > 0) {
        window.__stTimer = setTimeout(() => { el.style.display = 'none'; }, autoHideMs);
      }
    }

    // 使用 Perfetto 官方 postMessage 协议，将本地服务器的 trace 直接送入 ui.perfetto.dev
    // 优势：完全在浏览器本地完成传输，不上传任何服务器，且绕开 Safari/Chrome 混合内容限制
    async function openInPerfetto(relPath, title) {
      try {
        showStatus('正在从开发机读取轨迹文件: ' + title + ' ...', 0);
        const resp = await fetch('/raw/' + encodeURIComponent(relPath).replace(/%2F/g, '/'));
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const buffer = await resp.arrayBuffer();

        showStatus('正在打开 Perfetto UI 并推送轨迹...', 0);
        const ORIGIN = 'https://ui.perfetto.dev';
        const win = window.open(ORIGIN);
        if (!win) {
          showStatus('浏览器拦截了弹窗！请允许 127.0.0.1 弹窗，或点击「下载 .json」后拖入 ui.perfetto.dev', 7000);
          return;
        }

        const timer = setInterval(() => {
          try { win.postMessage('PING', ORIGIN); } catch (_) {}
        }, 100);

        const onMessage = (evt) => {
          if (evt.data !== 'PONG') return;
          window.removeEventListener('message', onMessage);
          clearInterval(timer);
          win.postMessage({
            perfetto: {
              buffer: buffer,
              title: title,
              fileName: title,
            }
          }, ORIGIN, [buffer]);
          showStatus('已成功推送到 Perfetto UI: ' + title, 3500);
        };

        window.addEventListener('message', onMessage);
        setTimeout(() => {
          clearInterval(timer);
          window.removeEventListener('message', onMessage);
        }, 20000);
      } catch (err) {
        showStatus('打开失败: ' + err.message, 6000);
      }
    }

    async function viewText(url, title) {
      const dlg = document.getElementById('viewer');
      document.getElementById('modal-title').textContent = title;
      document.getElementById('modal-content').textContent = '加载中...';
      dlg.showModal();
      try {
        const resp = await fetch(url);
        document.getElementById('modal-content').textContent = await resp.text();
      } catch (err) {
        document.getElementById('modal-content').textContent = '读取失败: ' + err.message;
      }
    }
  </script>
</body>
</html>
"""


def human_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


def render_index(traces_root: Path) -> str:
    """扫描 traces/ 目录，按实验子目录分组渲染 HTML 索引页。"""
    groups = {}
    if traces_root.exists():
        for json_file in sorted(traces_root.rglob("*.json")):
            rel = json_file.relative_to(traces_root)
            group_name = str(rel.parent) if str(rel.parent) != "." else "root"
            groups.setdefault(group_name, []).append(json_file)

    if not groups:
        body = (
            '<div class="card"><div class="empty">'
            '尚未发现 <code>.json</code> 轨迹文件。请先运行任意剖析脚本（例如 '
            '<code>.venv/bin/python 01_matmul_add.py --size 64</code>），然后刷新本页。'
            '</div></div>'
        )
    else:
        parts = []
        for gname, files in sorted(groups.items()):
            rows = []
            for fpath in files:
                rel_posix = fpath.relative_to(traces_root).as_posix()
                stat = fpath.stat()
                mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%m-%d %H:%M:%S")
                size_s = human_size(stat.st_size)
                txt_path = fpath.with_suffix(".txt")
                has_txt = txt_path.exists()
                txt_rel = txt_path.relative_to(traces_root).as_posix() if has_txt else ""

                rel_js = json.dumps(rel_posix)
                title_js = json.dumps(f"{gname}/{fpath.name}")
                raw_url = "/raw/" + urllib.parse.quote(rel_posix)
                sum_url = "/summary/" + urllib.parse.quote(rel_posix)
                txt_url = "/raw/" + urllib.parse.quote(txt_rel) if has_txt else ""

                txt_btn = (
                    f"<button onclick='viewText({json.dumps(txt_url)}, {json.dumps(txt_path.name)})'>📊 统计表 (.txt)</button>"
                    if has_txt else ""
                )
                rows.append(
                    "<tr>"
                    f"<td class='mono'>{html.escape(fpath.name)}</td>"
                    f"<td>{html.escape(size_s)}</td>"
                    f"<td class='mono' style='color:#94a3b8'>{mtime}</td>"
                    f"<td><div class='actions'>"
                    f"<button class='primary' onclick='openInPerfetto({rel_js}, {title_js})'>🚀 在 Perfetto 中打开</button>"
                    f"<button onclick='viewText({json.dumps(sum_url)}, {json.dumps('体检报告: ' + fpath.name)})'>🔎 体检摘要</button>"
                    f"{txt_btn}"
                    f"<a class='btn' href='{raw_url}' download='{html.escape(fpath.name)}'>⬇️ 下载 .json</a>"
                    f"</div></td>"
                    "</tr>"
                )
            parts.append(
                "<div class='group'>"
                f"<div class='group-title'>📁 {html.escape(gname)} <span style='color:#64748b;font-weight:400;font-size:0.85rem'>({len(files)} 份轨迹)</span></div>"
                "<div class='card'><table>"
                "<thead><tr><th>轨迹文件</th><th>大小</th><th>生成时间</th><th>操作</th></tr></thead>"
                f"<tbody>{''.join(rows)}</tbody>"
                "</table></div></div>"
            )
        body = "\n".join(parts)

    return INDEX_HTML.replace("__TRACES_DIR__", html.escape(str(traces_root))).replace("__BODY_HTML__", body)


def make_handler(traces_root: Path):
    """构造绑定到指定 traces 目录的 HTTP 请求处理器。"""

    class TraceHandler(BaseHTTPRequestHandler):
        def _send_cors(self):
            # 兼容直接通过 ?url=http://127.0.0.1:8765/raw/... 加载 Perfetto 的方式
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")

        def do_OPTIONS(self):
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors()
            self.end_headers()

        def _safe_resolve(self, rel_encoded: str) -> Path:
            rel = urllib.parse.unquote(rel_encoded).lstrip("/")
            full = (traces_root / rel).resolve()
            if not str(full).startswith(str(traces_root.resolve())):
                raise PermissionError("非法路径访问")
            return full

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                content = render_index(traces_root).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if path.startswith("/raw/"):
                try:
                    target = self._safe_resolve(path[len("/raw/"):])
                    if not target.is_file():
                        self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                        return
                    data = target.read_bytes()
                    ctype = "application/json; charset=utf-8" if target.suffix == ".json" else "text/plain; charset=utf-8"
                    self.send_response(HTTPStatus.OK)
                    self._send_cors()
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except PermissionError:
                    self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                return

            if path.startswith("/summary/"):
                try:
                    target = self._safe_resolve(path[len("/summary/"):])
                    if not target.is_file():
                        self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                        return
                    # 捕获 analyze_trace.print_single_report 的文本输出返回给弹窗
                    import io
                    from contextlib import redirect_stdout

                    buf = io.StringIO()
                    info = analyze_trace.parse_trace(str(target))
                    with redirect_stdout(buf):
                        analyze_trace.print_single_report(info)
                    out = buf.getvalue().encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                except Exception as e:
                    msg = f"解析失败: {e}".encode("utf-8")
                    self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(msg)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def log_message(self, format, *args):
            # 精简终端日志，避免刷屏
            sys.stdout.write(f"[serve_traces] {self.address_string()} - {format % args}\n")
            sys.stdout.flush()

    return TraceHandler


def main():
    p = argparse.ArgumentParser(description="启动本地 Trace 浏览台，方便 Mac 通过 SSH 端口转发一键在 Perfetto 查看轨迹")
    p.add_argument("--traces_dir", default="./traces", help="存放 trace 的根目录 (默认: ./traces)")
    p.add_argument("--host", default="127.0.0.1", help="监听地址，强烈建议保持 127.0.0.1 并配合 SSH 转发 (默认: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="监听端口 (默认: 8765)")
    args = p.parse_args()

    traces_root = Path(args.traces_dir).resolve()
    traces_root.mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(traces_root))
    print("=" * 78)
    print("🚀 PyTorch Profiling Trace 浏览台已启动！")
    print(f"   监控目录 : {traces_root}")
    print(f"   监听地址 : http://{args.host}:{args.port}")
    print("")
    print("📱 Mac 远程访问方式（任选其一）：")
    print(f"   方式 1 (SSH 端口转发): 在 Mac 终端另开窗口运行")
    print(f"           ssh -N -L {args.port}:127.0.0.1:{args.port} <用户名>@<服务器IP>")
    print(f"   方式 2 (VS Code / Cursor Remote SSH): 端口 {args.port} 通常会自动转发，")
    print(f"           若未自动转发请在底部「端口 / Ports」面板手动添加 {args.port}。")
    print(f"   然后直接在 Mac 浏览器打开: http://127.0.0.1:{args.port}")
    print("   按 Ctrl+C 退出服务。")
    print("=" * 78)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止 Trace 浏览台。")


if __name__ == "__main__":
    main()

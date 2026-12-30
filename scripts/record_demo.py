"""Record the demo video:  python scripts/record_demo.py data/casecite-demo.mp4 [voice] [report.txt ...]  (needs the app running, Chrome, ffmpeg, Kokoro).

The .txt reports are uploaded and converted on the Library tab, and deleted from the library afterwards.
Drives the app in a headless Chrome and turns what it paints into an MP4 (DevTools screencast)."""
import asyncio, base64, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
import websockets

APP, PORT, W, H = "http://127.0.0.1:8000", 9333, 1536, 864
OUT = Path(sys.argv[1]); VOICE = sys.argv[2] if len(sys.argv) > 2 else "af_heart"; SHOTS = Path(tempfile.gettempdir()) / "casecite-frames"
REPORTS = [str(Path(p).resolve()) for p in sys.argv[3:]]

# What the voice says while each caption is on screen.
NARRATION = {
    "CaseCite: supporting evidence from 2,748 published case reports":
        "This is Case Cite. It finds published case reports that are similar to a patient record, and shows them as supporting evidence.",
    "Pick a published example record": "We start from an example record, taken from a published case.",
    "Hybrid search: meaning (embeddings) + exact words (BM25)":
        "The search is hybrid. Embeddings match the meaning, and B M twenty five matches the exact words.",
    "Five candidate diseases, each backed by similar published cases":
        "It returns five candidate diseases, each with the cases that support it.",
    "Ask why: the model must quote the patient record":
        "We can ask why. A small language model explains, and every quote is checked against the record.",
    "Then reveal the published diagnosis": "Then we can reveal the diagnosis that was actually published.",
    "Every training case as a point: close points are similar cases":
        "This map shows every indexed case as a point. Cases that are close together are similar.",
    "Where does this patient sit?": "We can place our patient on the map, next to its nearest cases.",
    "The same map in 3D": "The same map also works in three dimensions.",
    "An agent with two tools: read a case, or finish":
        "Next is an agent built with Lang Graph. It has two tools: read a case, or finish.",
    "Every message between the program and the model is on screen":
        "Every message between the program and the model appears on screen, one column for each turn.",
    "Code checks each call, and removes quotes that are not in the record":
        "Code checks each tool call, and removes any quote that is not in the record.",
    "Open any step to see exactly what the model was sent": "Any step can be opened, to see exactly what the model was sent.",
    "Multi-agent: one specialist per candidate, working in parallel":
        "Finally, the multi agent view. One specialist studies each candidate disease, and all five work in parallel.",
    "Each specialist reads published cases of its own disease":
        "Each specialist reads published cases of its own disease, then reports what fits and what does not.",
    "A reporter compares the five reports and keeps three": "A reporter compares the five reports, and keeps three.",
    "Click an agent to read its report": "Clicking an agent shows its full report.",
    "Library: add your own case reports as text files":
        "New cases can be added in the library. We upload case reports as plain text files.",
    "The model converts each report into structured fields, with the diagnosis hidden":
        "A model converts each report into structured fields, and hides the diagnosis.",
    "Highlights show where each fact came from":
        "Highlights show where each fact came from, so the result can be checked against the original.",
    "CaseCite: a research demo, not a medical diagnosis": "Case Cite is a research demo. It is not a medical diagnosis.",
}

HELPERS = r"""
(() => {
  const css = document.createElement('style');
  css.textContent = `#cap{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);background:#141a2ee8;color:#fff;font:600 19px system-ui;padding:11px 22px;border-radius:12px;z-index:99;max-width:90%;text-align:center;transition:opacity .3s;white-space:nowrap}
  #fast{position:fixed;right:20px;bottom:22px;background:#f2b01e;color:#141a2e;font:700 15px system-ui;padding:6px 12px;border-radius:99px;z-index:99}
  #cur{position:fixed;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:#4a47d655;border:2.5px solid #4a47d6;z-index:100;pointer-events:none;transition:left .55s ease,top .55s ease,transform .15s}
  #cur.down{transform:scale(.6);background:#4a47d6bb}`;
  document.head.append(css);
  for (const [id, hidden] of [['cap', true], ['fast', true], ['cur', false]]) { const d = document.createElement('div'); d.id = id; d.hidden = hidden; document.body.append(d); }
  const cur = document.getElementById('cur'); cur.style.left = '760px'; cur.style.top = '600px';
})()
"""


def narrate():
    voice_dir = Path(tempfile.gettempdir()) / "casecite-voice"
    voice_dir.mkdir(exist_ok=True)
    (voice_dir / "lines.json").write_text(json.dumps(NARRATION))
    python = Path(os.getenv("TTS_PYTHON", "~/.local/share/daad-tts/venv/bin/python")).expanduser()
    subprocess.run([str(python), str(Path(__file__).parent / "narrate.py"), str(voice_dir / "lines.json"),
                    str(voice_dir), VOICE], check=True)
    return json.loads((voice_dir / "clips.json").read_text())


async def main():
    clips = narrate()
    spoken = []  # (time it starts, file, seconds)
    profile = tempfile.mkdtemp(prefix="rec-")
    chrome = subprocess.Popen(["google-chrome", "--headless=new", f"--remote-debugging-port={PORT}", f"--user-data-dir={profile}",
                               f"--window-size={W},{H}", "--hide-scrollbars", "--no-first-run", "about:blank"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json")); break
            except OSError:
                await asyncio.sleep(0.2)
        url = next(p for p in pages if p["type"] == "page")["webSocketDebuggerUrl"]
        async with websockets.connect(url, max_size=None) as ws:
            waiting, frames, marks, count = {}, [], [], [0]

            async def send(method, **params):
                count[0] += 1
                waiting[count[0]] = future = asyncio.get_running_loop().create_future()
                await ws.send(json.dumps({"id": count[0], "method": method, "params": params}))
                return await future

            async def read():
                async for message in ws:
                    m = json.loads(message)
                    if m.get("id") in waiting:
                        waiting.pop(m["id"]).set_result(m.get("result", m.get("error")))
                    elif m.get("method") == "Page.screencastFrame":
                        p = m["params"]
                        path = SHOTS / f"{len(frames):05d}.jpg"
                        path.write_bytes(base64.b64decode(p["data"]))
                        frames.append((p["metadata"]["timestamp"], path))
                        asyncio.ensure_future(send("Page.screencastFrameAck", sessionId=p["sessionId"]))

            async def js(code):
                r = await send("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
                if r.get("exceptionDetails"):
                    raise RuntimeError(f"{code[:80]}: {r['exceptionDetails'].get('exception', {}).get('description', '')[:200]}")
                return r["result"].get("value")

            sleep = asyncio.sleep

            async def until(expression, seconds=200):
                end = time.time() + seconds
                while not await js(expression):
                    if time.time() > end:
                        raise TimeoutError(expression)
                    await sleep(0.3)

            def shown(a, b):
                """Seconds of finished video between two moments, given the speed-ups."""
                edges = sorted({a, b, *[t for t, _ in marks if a < t < b]})
                return sum((y - x) / next((f for t, f in reversed(marks) if t <= x + 1e-6), 1) for x, y in zip(edges, edges[1:]))

            async def finish_speaking():
                if spoken:
                    start, _, seconds = spoken[-1]
                    left = seconds + 0.35 - shown(start, time.time())
                    if left > 0:
                        await sleep(left * marks[-1][1])

            async def caption(text):
                await finish_speaking()
                await js(f"cap.hidden = false; cap.textContent = {json.dumps(text)}")
                spoken.append((time.time(), *clips[text]))

            def speed(factor):
                marks.append((time.time(), factor))

            async def fast(factor):
                speed(factor)
                await js(f"fast.hidden = {str(factor == 1).lower()}; fast.textContent = '{factor}× speed'")

            async def point(selector):
                x, y = await js(f"(()=>{{const r=({selector}).getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]}})()")
                await js(f"cur.style.left='{x}px';cur.style.top='{y}px'")
                await sleep(0.7)

            async def click(selector, pause=0.6):
                await point(selector)
                await js("cur.classList.add('down')"); await sleep(0.15)
                await js(f"({selector}).click(); cur.classList.remove('down')")
                await sleep(pause)

            async def scroll(selector, block="start", pause=1.2):
                await js(f"({selector}).scrollIntoView({{behavior:'smooth',block:'{block}'}})"); await sleep(pause)

            async def top(pause=0.9):
                await js("window.scrollTo({top:0,behavior:'smooth'})"); await sleep(pause)

            q = lambda s: f"document.querySelector({json.dumps(s)})"
            reader = asyncio.ensure_future(read())
            SHOTS.mkdir(exist_ok=True)
            await send("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)
            await send("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
            await send("Page.enable")
            await send("Page.navigate", url=APP)
            await sleep(1.5)
            await until("document.querySelectorAll('.example').length > 0")
            await js(HELPERS)
            await send("Page.startScreencast", format="jpeg", quality=92, maxWidth=W, maxHeight=H, everyNthFrame=1)
            speed(1)

            # 1. Search
            await caption("CaseCite: supporting evidence from 2,748 published case reports"); await sleep(3)
            await caption("Pick a published example record")
            await click(q(".example"), 1.5)
            await caption("Hybrid search: meaning (embeddings) + exact words (BM25)")
            await click(q("#run"), 0.3)
            await until("document.querySelectorAll('#results > li .why').length === 5"); await sleep(2.5)
            await caption("Five candidate diseases, each backed by similar published cases")
            await scroll(q("#results"), "center", 3)
            await caption("Ask why: the model must quote the patient record")
            await click(q("#results .why"), 0.3)
            await until("!!document.querySelector('#results > li .explain .note')"); await sleep(1)
            await scroll(q("#results"), "end", 4)
            await caption("Then reveal the published diagnosis")
            await scroll(q("#truth"), "center", 1)
            await click(q("#truth button"), 3)

            # 2. Embedding map
            await top()
            await caption("Every training case as a point: close points are similar cases")
            await click(q("[data-tab=map]"), 3.5)
            await caption("Where does this patient sit?")
            await click(q("#locate"), 0.5)
            await until("mapnote.textContent.startsWith('Yellow')"); await sleep(3)
            await caption("The same map in 3D")
            await point(q("#dims"))
            await js("dims.value='3'; dims.dispatchEvent(new Event('change'))"); await sleep(1.5)
            box = await js("(()=>{const r=canvas.getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]})()")
            x, y = box[0] - 160, box[1]
            await js(f"cur.style.left='{x}px';cur.style.top='{y}px'"); await sleep(0.7)
            await js("cur.style.transition='none'")
            speed(5)  # a browser without a graphics card redraws the map slowly; this restores the real pace
            await send("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
            for i in range(1, 71):
                nx, ny = x + i * 4.5, y + (i * 0.8 if i < 35 else (70 - i) * 0.8)
                await send("Input.dispatchMouseEvent", type="mouseMoved", x=nx, y=ny, button="left", buttons=1)
                await js(f"cur.style.left='{nx}px';cur.style.top='{ny}px'"); await sleep(0.04)
            await send("Input.dispatchMouseEvent", type="mouseReleased", x=nx, y=ny, button="left", clickCount=1)
            speed(1)
            await js("cur.style.transition=''"); await sleep(1.5)

            # 3. Single agent
            await caption("An agent with two tools: read a case, or finish")
            await click(q("[data-tab=trace]"), 1.5)
            await click(q("#go"), 0.5)
            await caption("Every message between the program and the model is on screen")
            await fast(2)
            await until("tracenote.textContent === 'Finished.'"); await fast(1); await sleep(2)
            await caption("Code checks each call, and removes quotes that are not in the record"); await sleep(3)
            await js("chat.scrollTo({left:0,behavior:'smooth'})"); await sleep(1.2)
            await caption("Open any step to see exactly what the model was sent")
            await click("[...document.querySelectorAll('#chat summary')].find(s => s.textContent.startsWith('System prompt'))", 0.3)
            await scroll("[...document.querySelectorAll('#chat details')].find(d => d.open && d.textContent.startsWith('System prompt'))", "center", 4)

            # 4. Multi-agent
            await top()
            await caption("Multi-agent: one specialist per candidate, working in parallel")
            await click(q("[data-tab=multi]"), 1.5)
            await click(q("#mgo"), 3)
            await caption("Each specialist reads published cases of its own disease"); await sleep(4)
            await fast(3)
            await until("[...document.querySelectorAll('.node.lane .state')].every(s => /report/.test(s.textContent))")
            await fast(1)
            await caption("A reporter compares the five reports and keeps three")
            await until("!mgo.disabled"); await sleep(5)
            await caption("Click an agent to read its report")
            await click("document.querySelector('.node.lane.kept')", 0.5)
            await scroll("detail.lastElementChild.lastElementChild", "end", 5)
            await top()

            # 5. Library
            if REPORTS:
                await caption("Library: add your own case reports as text files")
                await click(q("[data-tab=library]"), 2)
                await point(q("#drop"))
                await send("DOM.enable")
                root = (await send("DOM.getDocument"))["root"]["nodeId"]
                node = (await send("DOM.querySelector", nodeId=root, selector="#files"))["nodeId"]
                await send("DOM.setFileInputFiles", nodeId=node, files=REPORTS)
                await until("waiting.length > 0 && !convert.disabled"); await sleep(2)
                await caption("The model converts each report into structured fields, with the diagnosis hidden")
                await click(q("#convert"), 2)
                await fast(3)
                await until("!converting && libnote.textContent.startsWith('Converted')")
                await fast(1); await sleep(2)
                await caption("Highlights show where each fact came from")
                await click("document.querySelector('.fcard li.traced')", 2.5)
                await scroll("libcase.querySelector('.cards').lastElementChild", "end", 3)
            await caption("CaseCite: a research demo, not a medical diagnosis"); await sleep(4)

            await finish_speaking()
            end = time.time()
            await send("Page.stopScreencast")
            reader.cancel()

        # Frames arrive only when the page changes: give each its real duration, divided by the speed at that time.
        stamps = [t for t, _ in frames] + [end]
        lines = []
        for i, (t, path) in enumerate(frames):
            lines += [f"file '{path}'", f"duration {max(shown(t, stamps[i + 1]), 0.001):.3f}"]
        lines.append(f"file '{frames[-1][1]}'")
        (SHOTS / "list.txt").write_text("\n".join(lines))
        inputs, delays = [], []
        for n, (start, path, _) in enumerate(spoken, 1):
            ms = int(shown(frames[0][0], start) * 1000)
            inputs += ["-i", path]
            delays.append(f"[{n}:a]adelay={ms}:all=1[a{n}]")
        mix = ";".join(delays) + ";" + "".join(f"[a{n}]" for n in range(1, len(spoken) + 1)) + \
            f"amix=inputs={len(spoken)}:normalize=0,apad[a]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(SHOTS / "list.txt"), *inputs,
                        "-filter_complex", f"[0:v]fps=30,scale={W}:{H},format=yuv420p[v];{mix}", "-map", "[v]", "-map", "[a]",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "28", "-c:a", "aac", "-b:a", "80k", "-shortest",
                        "-movflags", "+faststart", str(OUT)], check=True)
        print("frames", len(frames))
    finally:
        for path in REPORTS:  # leave the library as it was
            try:
                urllib.request.urlopen(urllib.request.Request(f"{APP}/api/library/{Path(path).stem}", method="DELETE"), timeout=60)
            except OSError:
                pass
        chrome.terminate(); chrome.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)

asyncio.run(main())

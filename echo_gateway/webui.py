"""A live control panel for the Mac<->Echo gateway link.

Serves one page. The page opens a websocket that (a) streams everything the Echo
sends the Mac - mic level, wake words, button presses, playback drains, raw
control events - and (b) sends back every command the Mac can issue to the Echo
- LEDs, volume, a speaker test tone, music, mic on/off, AEC, a device re-init.

No AI is involved. This is purely the device link, so it can be tightened by
eye before Gemini is layered back on. It talks to the gateway object directly;
the MCP endpoint and the Gemini bridge are untouched.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import struct
import subprocess

from starlette.applications import Starlette
from starlette.responses import HTMLResponse
from starlette.routing import Route, WebSocketRoute

from .protocol import clear_led_message

log = logging.getLogger("echo_gateway")

# Mic config keys exposed to the panel. The three gain stages (adcMicpga,
# adcDigitalGain, micGainDb) are deliberately excluded - left alone per design.
_MIC_CONFIG_KEYS = {
    "agcEnabled",
    "owwOnDevice", "owwModel", "owwThreshold",
    "vadThreshold", "vadSpeechMs", "vadSilenceMs",
    "aecEnabled", "aecDelayMs", "aecTailMs",
    "beamformingEnabled", "beamAngle",
    "bargeInEnabled", "bargeInThreshold",
}


def _tone_pcm(hz: float, seconds: float, rate: int = 48_000, amp: int = 18_000) -> bytes:
    n = int(rate * seconds)
    return b"".join(
        struct.pack("<h", int(amp * math.sin(2 * math.pi * hz * i / rate)))
        for i in range(n)
    )


def _leds_solid(r: int, g: int, b: int) -> dict:
    r, g, b = (max(0, min(255, int(x))) for x in (r, g, b))
    return {
        "type": "leds",
        "listening": False,
        "leds": [{"id": i, "r": r, "g": g, "b": b} for i in range(12)],
    }


async def _dispatch(gateway, cmd: str, msg: dict) -> dict:
    """Run one browser command against the gateway. Returns a small result."""
    if cmd == "get_state":
        return gateway.current_mcp_state()

    if cmd == "led_solid":
        await gateway.send_control_to_current(
            _leds_solid(msg.get("r", 0), msg.get("g", 0), msg.get("b", 0)))
        return {"ok": True}

    if cmd == "clear_led":
        await gateway.send_control_to_current(clear_led_message())
        return {"ok": True}

    if cmd == "led_anim":
        r, g, b = int(msg.get("r", 0)), int(msg.get("g", 0)), int(msg.get("b", 0))
        anim = {
            "pattern": msg.get("pattern", "spin"),
            "colors": [[r, g, b]],
            "periodMs": int(msg.get("period_ms", 800)),
            "ttlSec": int(msg.get("ttl", 20)),
            "listening": False,
        }
        await gateway.send_control_to_current({"type": "led_anim", "anim": anim})
        return {"ok": True}

    if cmd == "volume":
        level = max(0, min(100, int(msg.get("level", 50))))
        await gateway.send_control_to_current(
            {"type": "volume_set", "level": round(level * 127 / 100)})
        return {"ok": True, "volume": level}

    if cmd == "mic":
        await gateway.send_control_to_current(
            {"type": "mic_start" if msg.get("on") else "mic_stop"})
        return {"ok": True, "mic": bool(msg.get("on"))}

    if cmd == "aec":
        await gateway.send_control_to_current(
            {"type": "config", "aecEnabled": bool(msg.get("on"))})
        return {"ok": True, "aec": bool(msg.get("on"))}

    if cmd == "tone":
        hz = float(msg.get("hz", 440))
        secs = max(0.1, min(5.0, float(msg.get("seconds", 1.5))))
        await gateway.speak_to_current(_tone_pcm(hz, secs), 48_000)
        return {"ok": True, "tone": hz}

    if cmd == "music_play":
        return await gateway.play_music_on_current(str(msg.get("query", "")))

    if cmd == "music_sample":
        import os
        path = os.path.join(os.path.dirname(__file__), "assets", "sample.mp3")
        if not os.path.exists(path):
            return {"ok": False, "error": "sample.mp3 not found"}
        return await gateway.play_music_file_on_current(path)

    if cmd == "music_stop":
        return await gateway.stop_music_on_current()

    if cmd == "full_duplex":
        gateway.full_duplex = bool(msg.get("on"))
        return {"ok": True, "full_duplex": gateway.full_duplex}

    if cmd == "voice_gain":
        try:
            g = float(msg.get("gain", 1.0))
        except (TypeError, ValueError):
            return {"ok": False, "error": "bad gain"}
        gateway.voice_gain = max(1.0, min(10.0, g))
        return {"ok": True, "voice_gain": gateway.voice_gain}

    if cmd == "get_prompt":
        return {"ok": True, "prompt": gateway.system_prompt}

    if cmd == "set_prompt":
        text = str(msg.get("text", ""))
        if not text.strip():
            return {"ok": False, "error": "empty prompt"}
        gateway.system_prompt = text
        # Takes effect on the next Gemini connect (system_instruction is fixed
        # for a live session).
        return {"ok": True, "saved": True, "applies": "next connect"}

    if cmd == "gemini":
        device = gateway.current_device()
        if device is None:
            return {"ok": False, "error": "no device connected"}
        if msg.get("on"):
            if not getattr(gateway.settings, "google_api_key", ""):
                return {"ok": False, "error": "no GOOGLE_API_KEY / GEMINI_API_KEY available"}
            # keep_alive: an on-demand connection stays up until disconnected
            # (no 20s idle auto-close).
            await gateway._start_bridge(device, keep_alive=True)
            return {"ok": bool(device.bridge),
                    "gemini": "connected" if device.bridge else "connect failed"}
        await gateway._teardown_bridge(device)
        return {"ok": True, "gemini": "disconnected"}

    if cmd == "set_config":
        key = str(msg.get("key", ""))
        if key not in _MIC_CONFIG_KEYS:
            return {"ok": False, "error": f"key not exposed: {key}"}
        value = msg.get("value")
        await gateway.send_control_to_current({"type": "config", key: value})
        return {"ok": True, "set": {key: value}}

    if cmd == "mon_echo_mic":
        if msg.get("on"):
            return await gateway.start_echo_mic_monitor()
        return await gateway.stop_echo_mic_monitor()

    if cmd == "mon_mac_mic":
        if msg.get("on"):
            return await gateway.start_mac_mic_to_echo(str(msg.get("device", "0")))
        return await gateway.stop_mac_mic_to_echo()

    if cmd == "reinit":
        return await asyncio.to_thread(_reinit_device_server)

    return {"ok": False, "error": f"unknown cmd {cmd}"}


def _reinit_device_server() -> dict:
    """Restart the on-device EchoMuse server (fixes the dead-speaker HAL state)."""
    try:
        ps = subprocess.run(["adb", "shell", "ps"], capture_output=True,
                            text=True, timeout=10).stdout
    except Exception as exc:
        return {"ok": False, "error": f"adb unavailable: {exc}"}
    pid = None
    for line in ps.splitlines():
        if "/data/local/bin/server" in line:
            parts = line.split()
            if len(parts) > 1 and parts[1].isdigit():
                pid = parts[1]
                break
    if pid is None:
        return {"ok": False, "error": "server process not found"}
    try:
        subprocess.run(["adb", "shell", "su", "-c", f"kill -TERM {pid}"], timeout=10)
        return {"ok": True, "reinit": pid}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def build_webui_app(gateway, hub) -> Starlette:
    async def index(_request):
        return HTMLResponse(_PAGE)

    async def ws_endpoint(ws):
        await ws.accept()
        q = hub.register()
        # Send current state immediately so the panel is populated on open.
        try:
            await ws.send_text(json.dumps(
                {"kind": "state", "data": gateway.current_mcp_state()}))
        except Exception:
            pass

        async def pump():
            while True:
                event = await q.get()
                await ws.send_text(json.dumps(event))

        pump_task = asyncio.create_task(pump())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                    cmd = msg.get("cmd", "")
                    result = await _dispatch(gateway, cmd, msg)
                    await ws.send_text(json.dumps(
                        {"kind": "reply", "cmd": cmd, "result": result}))
                except Exception as exc:
                    await ws.send_text(json.dumps(
                        {"kind": "reply", "cmd": msg.get("cmd", "?"),
                         "result": {"ok": False, "error": str(exc)}}))
        except Exception:
            pass
        finally:
            pump_task.cancel()
            hub.unregister(q)

    return Starlette(routes=[
        Route("/", index),
        WebSocketRoute("/ws", ws_endpoint),
    ])


_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Echo Gateway Panel</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root{--bg:#0e1116;--panel:#171c24;--line:#2a323d;--txt:#e6edf3;--dim:#8b98a5;
        --accent:#3fb950;--warn:#d29922;--bad:#f85149;--blue:#58a6ff}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--txt);
    font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
  header{padding:10px 16px;border-bottom:1px solid var(--line);display:flex;
    align-items:center;gap:14px;flex-wrap:wrap}
  .dot{width:11px;height:11px;border-radius:50%;background:var(--bad);display:inline-block}
  .dot.on{background:var(--accent);box-shadow:0 0 8px var(--accent)}
  .wrap{display:grid;grid-template-columns:1fr 1fr;gap:14px;padding:14px;max-width:1200px}
  @media(max-width:820px){.wrap{grid-template-columns:1fr}}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
  .card h2{margin:0 0 10px;font-size:13px;color:var(--dim);text-transform:uppercase;letter-spacing:.06em}
  .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:8px 0}
  button{background:#21262d;color:var(--txt);border:1px solid var(--line);border-radius:7px;
    padding:8px 12px;cursor:pointer;font:inherit} button:hover{border-color:var(--blue)}
  button.go{background:#1f6feb;border-color:#1f6feb} button.warn{background:#9e6a03;border-color:#9e6a03}
  input[type=text],input[type=number]{background:#0d1117;border:1px solid var(--line);color:var(--txt);
    border-radius:7px;padding:7px 9px;font:inherit} input[type=range]{flex:1}
  .meterwrap{height:34px;background:#0d1117;border:1px solid var(--line);border-radius:7px;overflow:hidden;position:relative}
  .meter{height:100%;width:0%;background:linear-gradient(90deg,var(--accent),var(--warn),var(--bad));transition:width .05s}
  .meterlbl{position:absolute;right:8px;top:7px;font-size:12px;color:var(--dim)}
  #log{height:340px;overflow:auto;background:#0d1117;border:1px solid var(--line);border-radius:7px;
    padding:8px;font-size:12.5px} .le{padding:2px 0;border-bottom:1px solid #1b2029;white-space:pre-wrap;word-break:break-word}
  .k-wake{color:var(--accent)} .k-button{color:var(--blue)} .k-event{color:var(--dim)}
  .k-connected{color:var(--accent)} .k-disconnected{color:var(--bad)} .k-reply{color:var(--warn)}
  .flash{animation:fl .5s} @keyframes fl{from{background:#243b53}to{background:transparent}}
  .big{font-size:26px} .tag{font-size:12px;color:var(--dim)} pre{margin:6px 0 0;white-space:pre-wrap;color:var(--dim);font-size:12px}
  label{color:var(--dim);font-size:12px}
</style></head><body>
<header>
  <span id="cdot" class="dot"></span><b id="cstat">disconnected</b>
  <span class="tag" id="cinfo"></span>
  <span style="flex:1"></span>
  <button onclick="send('get_state')">refresh state</button>
</header>
<div class="wrap">
  <div class="card">
    <h2>Echo &rarr; Mac (live)</h2>
    <div class="row"><label style="width:70px">MIC LEVEL</label>
      <div class="meterwrap" style="flex:1"><div id="mic" class="meter"></div>
        <span id="miclbl" class="meterlbl">0</span></div></div>
    <div class="row"><span class="tag">last wake:</span><b id="lwake" class="big" style="font-size:15px">-</b>
      <span class="tag" style="margin-left:14px">last button:</span><b id="lbtn" style="font-size:15px">-</b></div>
    <h2 style="margin-top:14px">Event log</h2>
    <div id="log"></div>
  </div>
  <div class="card">
    <h2>Mac &rarr; Echo (controls)</h2>
    <div class="row" style="border-bottom:1px solid var(--line);padding-bottom:10px">
      <label>GEMINI</label>
      <button class="go" onclick="send('gemini',{on:true})">connect</button>
      <button onclick="send('gemini',{on:false})">disconnect</button>
      <span id="gstat" class="tag">disconnected</span>
      <span style="width:18px"></span>
      <label>Full-duplex</label>
      <button onclick="fdpx(true)">on</button>
      <button onclick="fdpx(false)">off</button>
      <span id="fdstat" class="tag">off (half-duplex)</span>
    </div>
    <div class="row">
      <label>LED</label>
      <input type="color" id="col" value="#3fb950">
      <button onclick="ledSolid()">set solid</button>
      <button onclick="ledAnim('spin')">spin</button>
      <button onclick="ledAnim('pulse')">pulse</button>
      <button onclick="send('clear_led')">clear</button>
    </div>
    <div class="row">
      <label style="width:70px">VOLUME</label>
      <input type="range" id="vol" min="0" max="100" value="100" oninput="vlbl.textContent=this.value">
      <span id="vlbl" class="tag">100</span>
      <button onclick="send('volume',{level:+vol.value})">set</button>
    </div>
    <div class="row">
      <label style="width:70px">OUTPUT GAIN</label>
      <input type="range" id="vgain" min="1" max="10" step="0.5" value="1" oninput="vglbl.textContent=this.value+'x';send('voice_gain',{gain:+this.value})">
      <span id="vglbl" class="tag">1x</span>
      <span class="tag">software boost (distorts high); loudness is via codec driver gain</span>
    </div>
    <div class="row">
      <label>SPEAKER TEST</label>
      <button class="go" onclick="send('tone',{hz:440,seconds:1.5})">440Hz tone</button>
      <button onclick="send('tone',{hz:880,seconds:1.0})">880Hz</button>
      <button onclick="send('aec',{on:false})">AEC off</button>
      <button onclick="send('aec',{on:true})">AEC on</button>
    </div>
    <div class="row">
      <label>MUSIC</label>
      <input type="text" id="mq" value="lofi hip hop" style="flex:1">
      <button class="go" onclick="send('music_play',{query:mq.value})">play</button>
      <button class="go" onclick="send('music_sample')">sample file</button>
      <button onclick="send('music_stop')">stop</button>
    </div>
    <div class="row">
      <label>MIC</label>
      <button onclick="send('mic',{on:true})">mic start</button>
      <button onclick="send('mic',{on:false})">mic stop</button>
    </div>
    <div class="row" style="border-top:1px solid var(--line);padding-top:10px">
      <label>LOOPBACK</label>
      <button class="go" onclick="send('mon_echo_mic',{on:true})">Echo mic &rarr; Mac spkr</button>
      <button onclick="send('mon_echo_mic',{on:false})">stop</button>
    </div>
    <div class="row">
      <label></label>
      <button class="go" onclick="send('mon_mac_mic',{on:true})">Mac mic &rarr; Echo spkr</button>
      <button onclick="send('mon_mac_mic',{on:false})">stop</button>
    </div>
    <div class="row"><span class="tag">Run one direction at a time - both at once = feedback howl.</span></div>
    <div class="row">
      <label>RECOVER</label>
      <button class="warn" onclick="if(confirm('Restart the on-device server to fix dead speaker?'))send('reinit')">re-init device</button>
    </div>
    <h2 style="margin-top:14px">Device state</h2>
    <pre id="state">-</pre>
  </div>
  <div class="card" style="grid-column:1/-1">
    <h2>Mic settings - live config (gain stages excluded)</h2>
    <div class="row">
      <label>AGC</label><button onclick="cfg('agcEnabled',true)">on</button><button onclick="cfg('agcEnabled',false)">off</button>
      <span style="width:18px"></span>
      <label>AEC</label><button onclick="cfg('aecEnabled',true)">on</button><button onclick="cfg('aecEnabled',false)">off</button>
      <span style="width:18px"></span>
      <label>Beamform</label><button onclick="cfg('beamformingEnabled',true)">on</button><button onclick="cfg('beamformingEnabled',false)">off</button>
      <span style="width:18px"></span>
      <label>Barge-in</label><button onclick="cfg('bargeInEnabled',true)">on</button><button onclick="cfg('bargeInEnabled',false)">off</button>
    </div>
    <div class="row">
      <label>Wake mode</label>
      <button onclick="cfg('owwOnDevice','on')">on</button>
      <button onclick="cfg('owwOnDevice','shadow')">shadow</button>
      <button onclick="cfg('owwOnDevice','off')">off</button>
      <span style="width:18px"></span>
      <label>Wake thresh</label><input type="number" id="c_oww" value="0.5" step="0.05" style="width:80px"><button onclick="cfgn('owwThreshold','c_oww')">set</button>
      <label>Barge thresh</label><input type="number" id="c_barge" value="0.05" step="0.01" style="width:80px"><button onclick="cfgn('bargeInThreshold','c_barge')">set</button>
    </div>
    <div class="row">
      <label>VAD thresh</label><input type="number" id="c_vadt" value="0.001" step="0.001" style="width:90px"><button onclick="cfgn('vadThreshold','c_vadt')">set</button>
      <label>speech ms</label><input type="number" id="c_vads" value="32" style="width:70px"><button onclick="cfgn('vadSpeechMs','c_vads')">set</button>
      <label>silence ms</label><input type="number" id="c_vadsil" value="900" style="width:70px"><button onclick="cfgn('vadSilenceMs','c_vadsil')">set</button>
    </div>
    <div class="row">
      <label>AEC delay ms</label><input type="number" id="c_aecd" value="0" style="width:70px"><button onclick="cfgn('aecDelayMs','c_aecd')">set</button>
      <label>AEC tail ms</label><input type="number" id="c_aect" value="300" style="width:70px"><button onclick="cfgn('aecTailMs','c_aect')">set</button>
      <label>Beam angle</label><input type="number" id="c_beam" value="0" style="width:70px"><button onclick="cfgn('beamAngle','c_beam')">set</button>
    </div>
    <div class="row"><span class="tag">Sends one config key live to the device. Gain stages (adcMicpga / adcDigitalGain / micGainDb) are intentionally not here.</span></div>
  </div>
  <div class="card" style="grid-column:1/-1">
    <h2>System prompt (Gemini)</h2>
    <textarea id="prompt" spellcheck="false" style="width:100%;height:140px;background:#0d1117;border:1px solid var(--line);color:var(--txt);border-radius:7px;padding:9px;font:inherit;resize:vertical"></textarea>
    <div class="row">
      <button class="go" onclick="savePrompt()">save prompt</button>
      <button onclick="send('get_prompt')">reload</button>
      <span id="pstat" class="tag">edit, save, then reconnect Gemini to apply (a live session's prompt is fixed)</span>
    </div>
  </div>
</div>
<script>
function savePrompt(){var t=document.getElementById('prompt').value;send('set_prompt',{text:t});pstat.textContent='saved - reconnect Gemini to apply';pstat.style.color='var(--accent)'}
function cfg(k,v){send('set_config',{key:k,value:v})}
function cfgn(k,id){send('set_config',{key:k,value:parseFloat(document.getElementById(id).value)})}
function fdpx(on){send('full_duplex',{on:on});fdstat.textContent=on?'ON (barge-in)':'off (half-duplex)';fdstat.style.color=on?'var(--accent)':'var(--dim)'}
let ws, micPeak=0;
function connect(){
  ws=new WebSocket((location.protocol==='https:'?'wss':'ws')+'://'+location.host+'/ws');
  ws.onopen=()=>{logline('reply','ws open');send('get_prompt')};
  ws.onclose=()=>{setConn(false);setTimeout(connect,1000)};
  ws.onmessage=e=>handle(JSON.parse(e.data));
}
function send(cmd,extra){ if(ws&&ws.readyState===1) ws.send(JSON.stringify(Object.assign({cmd},extra||{}))); }
function hx(){const h=col.value;return{r:parseInt(h.substr(1,2),16),g:parseInt(h.substr(3,2),16),b:parseInt(h.substr(5,2),16)}}
function ledSolid(){send('led_solid',hx())}
function ledAnim(p){send('led_anim',Object.assign({pattern:p,period_ms:800,ttl:20},hx()))}
function setConn(on,info){cdot.className='dot'+(on?' on':'');cstat.textContent=on?'connected':'disconnected';if(info!==undefined)cinfo.textContent=info}
function ts(t){const d=new Date((t||Date.now()/1000)*1000);return d.toLocaleTimeString('en-US',{hour12:false})+'.'+String(d.getMilliseconds()).padStart(3,'0')}
function logline(kind,txt,t){const el=document.getElementById('log');const d=document.createElement('div');
  d.className='le';d.innerHTML='<span class="tag">'+ts(t)+'</span> <span class="k-'+kind+'">'+kind+'</span> '+txt;
  el.appendChild(d); while(el.children.length>400)el.removeChild(el.firstChild); el.scrollTop=el.scrollHeight;}
function handle(m){
  if(m.kind==='mic'){const v=Math.min(100,m.rms/10000*100);mic.style.width=v+'%';
     miclbl.textContent=Math.round(m.rms)+(m.speaking?' (model speaking)':'');return;}
  if(m.kind==='connected'){setConn(true,m.device_id+' '+m.version+' ['+(m.caps||[]).join(',')+']');logline('connected',m.device_id,m.t);return;}
  if(m.kind==='disconnected'){setConn(false);logline('disconnected',m.device_id,m.t);return;}
  if(m.kind==='wake'){lwake.textContent=ts(m.t);lwake.parentElement.classList.remove('flash');void lwake.offsetWidth;lwake.parentElement.classList.add('flash');logline('wake','WAKE WORD',m.t);return;}
  if(m.kind==='button'){lbtn.textContent=ts(m.t);logline('button','BUTTON press',m.t);return;}
  if(m.kind==='gemini'){gstat.textContent=m.state;gstat.style.color=m.state==='connected'?'var(--accent)':'var(--dim)';logline('reply','gemini '+m.state,m.t);return;}
  if(m.kind==='event'){logline('event',m.event+' '+JSON.stringify(m.data).slice(0,160),m.t);return;}
  if(m.kind==='state'){state.textContent=JSON.stringify(m.data,null,1);if(m.data&&m.data.connected)setConn(true,(m.data.device_id||'')+' '+(m.data.version||''));
     if(m.data){gstat.textContent=m.data.voice_active?'connected':'disconnected';gstat.style.color=m.data.voice_active?'var(--accent)':'var(--dim)';
       if(m.data.full_duplex!==undefined){fdstat.textContent=m.data.full_duplex?'ON (barge-in)':'off (half-duplex)';fdstat.style.color=m.data.full_duplex?'var(--accent)':'var(--dim)'}
       if(m.data.voice_gain!==undefined){vgain.value=m.data.voice_gain;vglbl.textContent=m.data.voice_gain+'x'}}return;}
  if(m.kind==='reply'){logline('reply',m.cmd+' -> '+JSON.stringify(m.result).slice(0,200),m.t);
     if(m.cmd==='get_state')state.textContent=JSON.stringify(m.result,null,1);
     if(m.cmd==='get_prompt'&&m.result&&m.result.prompt!==undefined)document.getElementById('prompt').value=m.result.prompt;return;}
}
connect();
setInterval(()=>{mic.style.width=(parseFloat(mic.style.width)||0)*0.6+'%'},120);
</script>
</body></html>
"""

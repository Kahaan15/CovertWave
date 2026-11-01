/* ══════════════════════════════════════════════════════════════════
   CovertWave — front end
   Talks to /api/{capacity,encode,decode,analyze}. Everything visual
   is derived in the browser from the WAV bytes themselves, so the
   fidelity numbers shown are measured, not asserted by the server.
   ══════════════════════════════════════════════════════════════════ */

var API_BASE = '/api';

/* ── toasts ───────────────────────────────────────────────────── */

function showToast(message, isError) {
    var container = document.getElementById('toast-container');
    var toast = document.createElement('div');
    toast.className = 'toast ' + (isError ? 'error' : 'success');
    var icon = document.createElement('span');
    icon.textContent = isError ? '!' : '✓';
    var text = document.createElement('span');
    text.textContent = message;
    toast.appendChild(icon);
    toast.appendChild(text);
    container.appendChild(toast);
    setTimeout(function () {
        toast.classList.add('fade-out');
        setTimeout(function () { toast.remove(); }, 300);
    }, 4000);
}

/* ── navigation ───────────────────────────────────────────────── */

document.querySelectorAll('.nav-item').forEach(function (item) {
    function go() {
        document.querySelectorAll('.nav-item').forEach(function (n) { n.classList.remove('active'); });
        item.classList.add('active');
        document.querySelectorAll('.view').forEach(function (s) { s.classList.add('hidden'); });
        document.getElementById(item.getAttribute('data-target')).classList.remove('hidden');
        redrawAll();
    }
    item.addEventListener('click', go);
    item.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); }
    });
});

/* ── helpers ──────────────────────────────────────────────────── */

function toggleLoading(btn, isLoading) {
    var text = btn.querySelector('.btn-text');
    var loader = btn.querySelector('.loader');
    text.style.visibility = isLoading ? 'hidden' : 'visible';
    loader.classList.toggle('hidden', !isLoading);
    btn.disabled = isLoading;
}

function fmtBytes(n) {
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
    return (n / 1048576).toFixed(1) + ' MB';
}

function fmtInt(n) { return n.toLocaleString('en-US'); }

function fmtTime(sec) {
    var m = Math.floor(sec / 60), s = sec - m * 60;
    return m > 0 ? m + 'm ' + s.toFixed(1) + 's' : s.toFixed(2) + 's';
}

function statTile(key, value, unit, good) {
    return '<div class="stat' + (good ? ' good' : '') + '">' +
        '<div class="stat-k">' + key + '</div>' +
        '<div class="stat-v">' + value + (unit ? '<small>' + unit + '</small>' : '') + '</div></div>';
}

/* ── WAV parsing ──────────────────────────────────────────────────
   Reads 16-bit PCM and returns channel 0 as Int16Array. The API only
   ever writes the left channel, so channel 0 is what we compare.      */

function parseWav(buffer) {
    var view = new DataView(buffer);
    function tag(off) {
        return String.fromCharCode(view.getUint8(off), view.getUint8(off + 1),
                                   view.getUint8(off + 2), view.getUint8(off + 3));
    }
    if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('Not a RIFF/WAVE file');

    var pos = 12, fmt = null, dataOff = -1, dataLen = 0;
    while (pos + 8 <= view.byteLength) {
        var id = tag(pos);
        var size = view.getUint32(pos + 4, true);
        var body = pos + 8;
        if (id === 'fmt ') {
            fmt = {
                format:   view.getUint16(body, true),
                channels: view.getUint16(body + 2, true),
                rate:     view.getUint32(body + 4, true),
                bits:     view.getUint16(body + 14, true)
            };
        } else if (id === 'data') {
            dataOff = body;
            dataLen = Math.min(size, view.byteLength - body);
        }
        pos = body + size + (size % 2);        // chunks are word-aligned
    }
    if (!fmt || dataOff < 0) throw new Error('Missing fmt or data chunk');
    if (fmt.bits !== 16) throw new Error(fmt.bits + '-bit audio is not supported here (need 16-bit PCM)');

    var frames = Math.floor(dataLen / 2 / fmt.channels);
    var out = new Int16Array(frames);
    var step = fmt.channels * 2;
    for (var i = 0; i < frames; i++) out[i] = view.getInt16(dataOff + i * step, true);

    return { rate: fmt.rate, channels: fmt.channels, bits: fmt.bits,
             samples: out, duration: frames / fmt.rate };
}

/* ── canvas drawing ───────────────────────────────────────────── */

var drawRegistry = [];   // redrawn on resize / tab switch

function prepCanvas(canvas) {
    var dpr = window.devicePixelRatio || 1;
    var rect = canvas.getBoundingClientRect();
    if (rect.width === 0) return null;                 // hidden tab
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    var ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    return { ctx: ctx, w: rect.width, h: rect.height };
}

/** min/max envelope, one column per pixel */
function envelope(samples, columns) {
    var per = samples.length / columns;
    var mins = new Float32Array(columns), maxs = new Float32Array(columns);
    for (var c = 0; c < columns; c++) {
        var s = Math.floor(c * per), e = Math.min(samples.length, Math.floor((c + 1) * per));
        if (e <= s) e = s + 1;
        var mn = 32767, mx = -32768;
        var stride = Math.max(1, Math.floor((e - s) / 512));   // cap work per column
        for (var i = s; i < e; i += stride) {
            var v = samples[i];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        mins[c] = mn / 32768; maxs[c] = mx / 32768;
    }
    return { mins: mins, maxs: maxs };
}

function drawWaveform(canvas, samples, opts) {
    opts = opts || {};
    var d = prepCanvas(canvas);
    if (!d) return;
    var ctx = d.ctx, w = d.w, h = d.h, mid = h / 2;
    var env = envelope(samples, Math.max(1, Math.floor(w)));

    var grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0,   opts.color || 'rgba(0,255,157,.85)');
    grad.addColorStop(0.5, opts.colorMid || 'rgba(0,255,157,.45)');
    grad.addColorStop(1,   opts.color || 'rgba(0,255,157,.85)');
    ctx.fillStyle = grad;

    for (var x = 0; x < env.mins.length; x++) {
        var top = mid - env.maxs[x] * mid * 0.94;
        var bot = mid - env.mins[x] * mid * 0.94;
        ctx.fillRect(x, top, 1, Math.max(1, bot - top));
    }

    ctx.strokeStyle = 'rgba(255,255,255,.07)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();
}

/** per-frame RMS, drawn as a filled envelope */
function drawEnergy(canvas, samples, frameSize) {
    var d = prepCanvas(canvas);
    if (!d) return;
    var ctx = d.ctx, w = d.w, h = d.h;
    var cols = Math.max(1, Math.floor(w));
    var per = samples.length / cols;
    var vals = new Float32Array(cols), peak = 0;

    for (var c = 0; c < cols; c++) {
        var s = Math.floor(c * per), e = Math.min(samples.length, Math.floor((c + 1) * per));
        if (e <= s) e = s + 1;
        var stride = Math.max(1, Math.floor((e - s) / 512));
        var sum = 0, n = 0;
        for (var i = s; i < e; i += stride) { var v = samples[i] / 32768; sum += v * v; n++; }
        vals[c] = Math.sqrt(sum / Math.max(1, n));
        if (vals[c] > peak) peak = vals[c];
    }
    if (peak <= 0) peak = 1;

    var grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(34,211,238,.6)');
    grad.addColorStop(1, 'rgba(34,211,238,.06)');

    ctx.beginPath();
    ctx.moveTo(0, h);
    for (var x = 0; x < cols; x++) ctx.lineTo(x, h - (vals[x] / peak) * h * 0.92);
    ctx.lineTo(cols, h);
    ctx.closePath();
    ctx.fillStyle = grad; ctx.fill();

    ctx.beginPath();
    for (var x2 = 0; x2 < cols; x2++) {
        var y = h - (vals[x2] / peak) * h * 0.92;
        if (x2 === 0) ctx.moveTo(x2, y); else ctx.lineTo(x2, y);
    }
    ctx.strokeStyle = 'rgba(34,211,238,.95)'; ctx.lineWidth = 1.4; ctx.stroke();
}

/** waveform in grey with embedding density in green, revealed progressively */
function drawEmbedding(canvas, samples, changed, progress) {
    var d = prepCanvas(canvas);
    if (!d) return;
    var ctx = d.ctx, w = d.w, h = d.h;
    var cols = Math.max(1, Math.floor(w));
    var waveH = h * 0.62, mid = waveH / 2, barTop = waveH + 10, barH = h - barTop - 2;

    // cover waveform, dimmed
    var env = envelope(samples, cols);
    ctx.fillStyle = 'rgba(255,255,255,.17)';
    for (var x = 0; x < cols; x++) {
        var top = mid - env.maxs[x] * mid * 0.92;
        var bot = mid - env.mins[x] * mid * 0.92;
        ctx.fillRect(x, top, 1, Math.max(1, bot - top));
    }

    // density of modified samples per column
    var per = samples.length / cols;
    var dens = new Float32Array(cols), peak = 0;
    for (var i = 0; i < changed.length; i++) {
        var c = Math.min(cols - 1, Math.floor(changed[i] / per));
        dens[c]++;
        if (dens[c] > peak) peak = dens[c];
    }
    if (peak <= 0) peak = 1;

    // sqrt keeps sparse payloads visible; a single changed sample in a column
    // still reads as a tick rather than vanishing into a sub-pixel bar.
    var shown = Math.floor(cols * progress);
    for (var x2 = 0; x2 < shown; x2++) {
        if (dens[x2] === 0) continue;
        var frac = Math.sqrt(dens[x2] / peak);

        // marker on the waveform
        var top2 = mid - env.maxs[x2] * mid * 0.92;
        var bot2 = mid - env.mins[x2] * mid * 0.92;
        ctx.fillStyle = 'rgba(0,255,157,' + (0.45 + frac * 0.5) + ')';
        ctx.fillRect(x2, top2, 1, Math.max(2, bot2 - top2));

        // density bar underneath
        var bh = Math.max(3, frac * barH);
        var g = ctx.createLinearGradient(0, barTop + barH - bh, 0, barTop + barH);
        g.addColorStop(0, 'rgba(0,255,157,1)');
        g.addColorStop(1, 'rgba(0,255,157,.35)');
        ctx.fillStyle = g;
        ctx.fillRect(x2, barTop + barH - bh, 1, bh);
    }

    // sweep line while animating
    if (progress < 1) {
        ctx.fillStyle = 'rgba(255,255,255,.55)';
        ctx.fillRect(shown, 0, 1, h);
    }

    ctx.strokeStyle = 'rgba(255,255,255,.07)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, barTop - 5); ctx.lineTo(w, barTop - 5); ctx.stroke();
}

function redrawAll() {
    drawRegistry.forEach(function (fn) { try { fn(); } catch (e) { /* canvas not visible */ } });
}

var resizeTimer = null;
window.addEventListener('resize', function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(redrawAll, 140);
});

/* ── drag & drop ──────────────────────────────────────────────── */

document.querySelectorAll('.dropzone').forEach(function (zone) {
    var input = document.getElementById(zone.getAttribute('for'));
    ['dragenter', 'dragover'].forEach(function (ev) {
        zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.add('dragover'); });
    });
    ['dragleave', 'drop'].forEach(function (ev) {
        zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.remove('dragover'); });
    });
    zone.addEventListener('drop', function (e) {
        if (!e.dataTransfer.files.length) return;
        input.files = e.dataTransfer.files;
        input.dispatchEvent(new Event('change'));
    });
});

function markLoaded(input, metaId, wav) {
    var zone = document.querySelector('[for="' + input.id + '"]');
    var f = input.files[0];
    zone.classList.add('loaded');
    zone.querySelector('.file-name').textContent = f.name;
    var meta = document.getElementById(metaId);
    if (meta) {
        meta.textContent = wav
            ? fmtBytes(f.size) + '  ·  ' + (wav.rate / 1000).toFixed(1) + ' kHz  ·  ' +
              (wav.channels > 1 ? 'stereo' : 'mono') + '  ·  ' + fmtTime(wav.duration)
            : fmtBytes(f.size);
    }
}

function readFile(file) {
    return new Promise(function (resolve, reject) {
        var fr = new FileReader();
        fr.onload = function () { resolve(fr.result); };
        fr.onerror = function () { reject(new Error('Could not read the file')); };
        fr.readAsArrayBuffer(file);
    });
}

/* ══════════════ ENCODE ══════════════ */

var encAudio    = document.getElementById('enc-audio');
var encLsb      = document.getElementById('enc-lsb');
var encMessage  = document.getElementById('enc-message');
var meterBox    = document.getElementById('capacity-meter-container');
var meterText   = document.getElementById('capacity-meter-text');
var meterFill   = document.getElementById('capacity-meter-fill');
var capacityFoot= document.getElementById('capacity-display');

var coverWav = null;        // parsed cover
var maxChars = 0;
var stegoBlob = null;
var stegoName = 'stego.wav';

function updateMeter() {
    if (maxChars <= 0) return;
    var used = encMessage.value.length;
    var pct = (used / maxChars) * 100;
    meterText.textContent = pct.toFixed(pct < 10 ? 1 : 0) + '%';
    capacityFoot.textContent = fmtInt(used) + ' / ' + fmtInt(maxChars) + ' characters';
    meterFill.style.width = Math.min(100, pct) + '%';
    meterFill.classList.remove('warning', 'danger');
    if (pct > 65) meterFill.classList.add('danger');
    else if (pct >= 25) meterFill.classList.add('warning');
}
encMessage.addEventListener('input', updateMeter);

function showEncStage(which) {
    ['enc-empty', 'enc-preview', 'enc-result'].forEach(function (id) {
        document.getElementById(id).classList.toggle('hidden', id !== which);
    });
}

function renderCoverPreview() {
    if (!coverWav) return;
    drawWaveform(document.getElementById('enc-wave'), coverWav.samples);
    drawEnergy(document.getElementById('enc-energy'), coverWav.samples, 512);
}
drawRegistry.push(function () {
    if (coverWav && !document.getElementById('enc-preview').classList.contains('hidden')) renderCoverPreview();
});

encAudio.addEventListener('change', function () {
    var file = this.files[0];
    if (!file) return;
    stegoBlob = null;
    maxChars = 0;
    meterBox.hidden = true;
    meterFill.style.width = '0%';

    readFile(file).then(function (buf) {
        coverWav = parseWav(buf);
        markLoaded(encAudio, 'enc-file-meta', coverWav);
        showEncStage('enc-preview');
        document.getElementById('enc-chip').textContent = fmtInt(coverWav.samples.length) + ' samples';
        document.getElementById('enc-cover-stats').innerHTML =
            statTile('Duration', fmtTime(coverWav.duration), '') +
            statTile('Sample rate', (coverWav.rate / 1000).toFixed(1), 'kHz') +
            statTile('Channels', coverWav.channels === 1 ? 'Mono' : 'Stereo', '') +
            statTile('Depth', coverWav.bits, 'bit');
        requestAnimationFrame(renderCoverPreview);
        return fetchCapacity();
    }).catch(function (err) {
        coverWav = null;
        markLoaded(encAudio, 'enc-file-meta', null);
        showEncStage('enc-empty');
        showToast(err.message, true);
    });
});

function fetchCapacity() {
    if (!encAudio.files.length) return;
    var fd = new FormData();
    fd.append('file', encAudio.files[0]);
    fd.append('lsb_bits', encLsb.value);
    capacityFoot.textContent = 'Calculating…';
    meterBox.hidden = false;
    return fetch(API_BASE + '/capacity', { method: 'POST', body: fd })
        .then(function (r) { if (!r.ok) throw new Error('Capacity check failed'); return r.json(); })
        .then(function (d) { maxChars = d.message_capacity; updateMeter(); })
        .catch(function (e) { capacityFoot.textContent = e.message; });
}
encLsb.addEventListener('change', function () { if (coverWav) fetchCapacity(); });

document.getElementById('encode-form').addEventListener('submit', function (e) {
    e.preventDefault();
    var btn = this.querySelector('button[type=submit]');
    toggleLoading(btn, true);

    var fd = new FormData();
    fd.append('file', encAudio.files[0]);
    fd.append('message', encMessage.value);
    fd.append('password', document.getElementById('enc-password').value);
    fd.append('algorithm', document.getElementById('enc-algo').value);
    fd.append('lsb_bits', encLsb.value);

    var lsbBits = parseInt(encLsb.value, 10);
    var algoLabel = document.getElementById('enc-algo').value === 'adaptive'
        ? 'Energy-adaptive' : 'Uniform random';

    fetch(API_BASE + '/encode', { method: 'POST', body: fd })
        .then(function (r) {
            if (!r.ok) return r.json().then(function (j) { throw new Error(j.detail || 'Encoding failed'); });
            return r.blob();
        })
        .then(function (blob) {
            stegoBlob = blob;
            stegoName = 'stego_' + encAudio.files[0].name;
            return blob.arrayBuffer();
        })
        .then(function (buf) {
            var stego = parseWav(buf);
            showEncResult(stego, lsbBits, algoLabel);
            showToast('Embedded ' + encMessage.value.length + ' characters successfully.', false);
        })
        .catch(function (err) { showToast(err.message, true); })
        .finally(function () { toggleLoading(btn, false); });
});

var lastResult = null;

function showEncResult(stego, lsbBits, algoLabel) {
    var a = coverWav.samples, b = stego.samples;
    var n = Math.min(a.length, b.length);

    // measure the embedding by comparing the two files directly
    var changed = [], sigEnergy = 0, noiseEnergy = 0;
    for (var i = 0; i < n; i++) {
        var diff = a[i] - b[i];
        sigEnergy += a[i] * a[i];
        if (diff !== 0) { changed.push(i); noiseEnergy += diff * diff; }
    }

    var mse = noiseEnergy / n;
    var psnr = mse === 0 ? Infinity : 10 * Math.log10((32767 * 32767) / mse);
    var snr  = noiseEnergy === 0 ? Infinity : 10 * Math.log10(sigEnergy / noiseEnergy);
    var pctTouched = (changed.length / n) * 100;

    lastResult = { samples: a, changed: changed };
    showEncStage('enc-result');

    document.getElementById('enc-result-stats').innerHTML =
        statTile('PSNR', psnr === Infinity ? '∞' : psnr.toFixed(1), 'dB', true) +
        statTile('SNR', snr === Infinity ? '∞' : snr.toFixed(1), 'dB', true) +
        statTile('Samples changed', fmtInt(changed.length), '') +
        statTile('Of cover', pctTouched.toFixed(2), '%');

    document.getElementById('enc-result-note').innerHTML =
        algoLabel + ' placement at ' + lsbBits + '-bit depth modified <strong>' +
        fmtInt(changed.length) + '</strong> of ' + fmtInt(n) + ' samples. ' +
        'PSNR and SNR above are measured from the returned file, not reported by the server — ' +
        'anything past 40&nbsp;dB is inaudible.';

    animateEmbedding();
}

var embedAnimDone = true;

function animateEmbedding() {
    if (!lastResult) return;
    var canvas = document.getElementById('enc-result-wave');
    var start = null, dur = 900;
    embedAnimDone = false;

    function frame(ts) {
        if (embedAnimDone) return;                 // a fallback already finished it
        if (start === null) start = ts;
        var p = Math.min(1, (ts - start) / dur);
        drawEmbedding(canvas, lastResult.samples, lastResult.changed, p);
        if (p < 1) requestAnimationFrame(frame); else embedAnimDone = true;
    }
    requestAnimationFrame(frame);

    // rAF is throttled in background tabs and can stall mid-sweep, which would
    // strand a half-drawn canvas. Settle on the final frame regardless.
    setTimeout(function () {
        if (embedAnimDone) return;
        embedAnimDone = true;
        drawEmbedding(canvas, lastResult.samples, lastResult.changed, 1);
    }, dur + 350);
}
drawRegistry.push(function () {
    if (lastResult && !document.getElementById('enc-result').classList.contains('hidden')) {
        drawEmbedding(document.getElementById('enc-result-wave'), lastResult.samples, lastResult.changed, 1);
    }
});

document.getElementById('enc-download').addEventListener('click', function () {
    if (!stegoBlob) return;
    var url = URL.createObjectURL(stegoBlob);
    var a = document.createElement('a');
    a.href = url; a.download = stegoName;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    showToast('Saved ' + stegoName, false);
});

/* ══════════════ DECODE ══════════════ */

var payloadChart = null;

document.getElementById('dec-audio').addEventListener('change', function () {
    var file = this.files[0];
    if (!file) return;
    document.getElementById('decode-result').classList.add('hidden');
    document.getElementById('dec-empty').classList.remove('hidden');
    readFile(file)
        .then(function (buf) { markLoaded(document.getElementById('dec-audio'), 'dec-file-meta', parseWav(buf)); })
        .catch(function () { markLoaded(document.getElementById('dec-audio'), 'dec-file-meta', null); });
});

document.getElementById('decode-form').addEventListener('submit', function (e) {
    e.preventDefault();
    var btn = this.querySelector('button[type=submit]');
    toggleLoading(btn, true);

    var fd = new FormData();
    fd.append('file', document.getElementById('dec-audio').files[0]);
    fd.append('password', document.getElementById('dec-password').value);
    fd.append('algorithm', document.getElementById('dec-algo').value);
    fd.append('lsb_bits', document.getElementById('dec-lsb').value);

    fetch(API_BASE + '/decode', { method: 'POST', body: fd })
        .then(function (r) {
            if (!r.ok) return r.json().then(function (j) {
                throw new Error(j.detail || 'Extraction failed — wrong password, wrong settings, or no payload.');
            });
            return r.json();
        })
        .then(function (d) {
            document.getElementById('dec-empty').classList.add('hidden');
            document.getElementById('decode-result').classList.remove('hidden');
            document.getElementById('decrypted-text').textContent = d.message;

            document.getElementById('dec-stats').innerHTML =
                statTile('Characters', fmtInt(d.message.length), '', true) +
                statTile('Bits', fmtInt(d.bits_embedded), '') +
                statTile('Positions', fmtInt(d.positions_used), '');

            document.getElementById('extraction-summary').innerHTML =
                'Decrypted with AES-256-CBC. The payload occupied <strong>' + fmtInt(d.positions_used) +
                '</strong> sample positions, regenerated from your password alone. ' +
                'Green shows where those samples fall; blue is the cover’s own energy.';

            if (d.energy_profile && d.payload_density) renderPayloadChart(d.energy_profile, d.payload_density);
            showToast('Message recovered.', false);
        })
        .catch(function (err) { showToast(err.message, true); })
        .finally(function () { toggleLoading(btn, false); });
});

function renderPayloadChart(energy, density) {
    var ctx = document.getElementById('payloadChart').getContext('2d');
    if (payloadChart) payloadChart.destroy();

    payloadChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: energy.map(function (_, i) { return i; }),
            datasets: [
                { label: 'Embedded density', data: density, borderColor: '#00ff9d',
                  backgroundColor: 'rgba(0,255,157,.22)', borderWidth: 1.6, fill: true,
                  pointRadius: 0, tension: .25, yAxisID: 'y1' },
                { label: 'Cover energy', data: energy, borderColor: 'rgba(34,211,238,.85)',
                  backgroundColor: 'rgba(34,211,238,.1)', borderWidth: 1.2, fill: true,
                  pointRadius: 0, tension: .4, yAxisID: 'y' }
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            scales: {
                x:  { display: false },
                y:  { display: false },
                y1: { display: false, grid: { drawOnChartArea: false } }
            },
            plugins: {
                legend: { labels: { color: '#9aa8bd', boxWidth: 10, boxHeight: 10,
                                    font: { family: 'Outfit', size: 11 }, usePointStyle: true } },
                tooltip: {
                    backgroundColor: 'rgba(14,20,32,.96)', borderColor: 'rgba(255,255,255,.14)',
                    borderWidth: 1, titleColor: '#e8eef7', bodyColor: '#9aa8bd', padding: 10,
                    callbacks: { title: function () { return ''; } }
                }
            }
        }
    });
}

/* ══════════════ ANALYZE ══════════════ */

document.getElementById('ana-audio').addEventListener('change', function () {
    var file = this.files[0];
    if (!file) return;
    document.getElementById('analyze-results').classList.add('hidden');
    document.getElementById('ana-empty').classList.remove('hidden');
    readFile(file)
        .then(function (buf) { markLoaded(document.getElementById('ana-audio'), 'ana-file-meta', parseWav(buf)); })
        .catch(function () { markLoaded(document.getElementById('ana-audio'), 'ana-file-meta', null); });
});

document.getElementById('analyze-form').addEventListener('submit', function (e) {
    e.preventDefault();
    var btn = this.querySelector('button[type=submit]');
    toggleLoading(btn, true);

    var fd = new FormData();
    fd.append('file', document.getElementById('ana-audio').files[0]);

    fetch(API_BASE + '/analyze', { method: 'POST', body: fd })
        .then(function (r) {
            if (!r.ok) return r.json().then(function (j) { throw new Error(j.detail || 'Analysis failed'); });
            return r.json();
        })
        .then(function (d) {
            document.getElementById('ana-empty').classList.add('hidden');
            renderDashboard(d);
            document.getElementById('analyze-results').classList.remove('hidden');
        })
        .catch(function (err) { showToast(err.message, true); })
        .finally(function () { toggleLoading(btn, false); });
});

var DETECTORS = [
    { key: 'chi_square',  name: 'Chi-Square',          role: 'value-pair equalisation', stat: 'equalized_block_fraction', label: 'equalised fraction' },
    { key: 'rs_analysis', name: 'RS Analysis',          role: 'regular / singular skew',  stat: 'rs_diff',                 label: 'RS difference' },
    { key: 'spa',         name: 'Sample Pair Analysis', role: 'embedding-rate estimate',  stat: 'beta',                    label: 'β estimate' },
    { key: 'histogram',   name: 'Histogram',            role: 'amplitude distribution',   stat: 'pov_equalization',        label: 'PoV equalisation' }
];

function renderDashboard(data) {
    var box = document.getElementById('analyze-results');
    var s = data.detection_summary;
    var fired = s.discriminative_triggered;

    var cls  = fired === 0 ? 'clean' : (fired === 1 ? 'suspect' : 'detected');
    var title = fired === 0 ? 'No payload indicated'
              : (fired === 1 ? 'Suspicious' : 'Payload indicated');
    var sub = fired === 0
        ? 'Neither discriminative detector fired. At a 5% false-positive rate this is what clean audio looks like — though a small payload can also sit below the threshold.'
        : (fired === 1
            ? 'One of the two discriminative detectors fired. At a 5% false-positive rate this happens on clean audio too, so treat it as weak evidence.'
            : 'Both discriminative detectors fired. Together that is well past what a 5% false-positive rate explains.');

    var html = '<div class="verdict-banner ' + cls + '">' +
        '<span class="verdict-dot"></span>' +
        '<div class="verdict-main"><div class="verdict-title">' + title + '</div>' +
        '<div class="verdict-sub">' + sub + '</div></div>' +
        '<div class="verdict-count">' + fired + '<small>/' + s.discriminative_methods + ' fired</small></div>' +
        '</div><div class="detector-grid">';

    DETECTORS.forEach(function (det, idx) {
        var d = data[det.key];
        if (!d) return;
        var value = d[det.stat];
        var thresh = d.threshold;
        var dead = d.saturated === true || det.key === 'histogram';

        // threshold sits at 62% of the track; the bar shows value relative to it
        var pos = 62;
        var pct = (thresh > 0 && isFinite(value)) ? Math.min(100, (value / thresh) * pos) : 0;

        var flagCls = dead ? 'na' : (d.detected ? 'fire' : 'pass');
        var flagTxt = dead ? 'NO POWER' : (d.detected ? 'FIRED' : 'PASS');

        html += '<div class="det-card' + (d.detected && !dead ? ' fired' : '') + (dead ? ' mute' : '') +
                '" style="animation-delay:' + (idx * 55) + 'ms">' +
            '<div class="det-head"><div><div class="det-name">' + det.name + '</div>' +
            '<div class="det-role">' + esc(det.role) + '</div></div>' +
            '<span class="det-flag ' + flagCls + '">' + flagTxt + '</span></div>' +
            '<div class="gauge"><div class="gauge-track">' +
            '<div class="gauge-fill" data-w="' + pct + '"></div>' +
            '<div class="gauge-thresh" style="left:' + pos + '%"></div></div>' +
            '<div class="gauge-nums"><span>' + det.label + ' <b>' + fmtStat(value) + '</b></span>' +
            '<span>thr <b>' + fmtStat(thresh) + '</b></span></div></div>' +
            '<div class="det-verdict">' + esc(d.verdict) + '</div></div>';
    });

    html += '</div>';
    box.innerHTML = html;

    // let the width transition play
    requestAnimationFrame(function () {
        box.querySelectorAll('.gauge-fill').forEach(function (el) {
            el.style.width = el.getAttribute('data-w') + '%';
        });
    });
}

/* Detector verdicts are server-built strings containing comparisons such as
   "CLEAN (rs_diff=0.0134 <= 0.0164)". Injected raw, that "<=" opens a bogus tag
   and swallows the rest of the markup — which silently dropped three of the four
   detector cards. Escape anything that reaches innerHTML. */
function esc(s) {
    return String(s === null || s === undefined ? '' : s)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function fmtStat(v) {
    if (v === null || v === undefined || !isFinite(v)) return '—';
    if (v === 0) return '0';
    if (Math.abs(v) >= 100) return v.toFixed(0);
    if (Math.abs(v) >= 1) return v.toFixed(3);
    if (Math.abs(v) >= 0.001) return v.toFixed(4);
    return v.toExponential(2);
}

/* ── password reveal (hold) ───────────────────────────────────── */

document.querySelectorAll('.pw-toggle').forEach(function (toggle) {
    var input = toggle.parentElement.querySelector('input');
    function show() { input.type = 'text'; }
    function hide() { input.type = 'password'; }
    toggle.addEventListener('mousedown', show);
    toggle.addEventListener('touchstart', function (e) { e.preventDefault(); show(); });
    ['mouseup', 'mouseleave', 'touchend', 'touchcancel', 'blur'].forEach(function (ev) {
        toggle.addEventListener(ev, hide);
    });
});

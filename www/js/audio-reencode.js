/* Audio Re-encoder - decode arbitrary audio codecs and re-encode to Opus via WebCodecs.
 *
 * Streaming model: submitPackets() feeds the decoder fire-and-forget;
 * drainPackets() returns whatever the encoder has emitted since the last drain.
 * This decouples audio encode from the video pump — the decoder and encoder
 * run asynchronously via their own WebCodecs queues, and we pick up output
 * whenever it's ready rather than blocking on per-batch flush.
 *
 * Decoder fallback: when the browser's native AudioDecoder rejects a codec
 * (AudioDecoder.isConfigSupported returns false — common for AC3/EAC3/DTS on
 * some Chromium Linux builds), we fall back to the libav.js-backed
 * LibAVWebCodecs.AudioDecoder from vendor/libavjs-webcodecs-polyfill.js. The
 * polyfill is configured to share our already-loaded LibAV wrapper so no
 * second WASM is downloaded — its decoder pool just creates additional
 * instances against the same WASM. Native stays the fast-path (hardware-
 * accelerated where available); polyfill is strictly a fallback.
 *
 * NEVER MIX FLAVOURS. The polyfill codecs only accept polyfill data objects —
 * their decode()/encode() call `chunk._libavGetData()`, which a native
 * EncodedAudioChunk / AudioData does not have. This matters far beyond the
 * exotic-codec fallback: Chrome gates AudioDecoder/AudioEncoder behind a
 * *secure context* but exposes AudioData/EncodedAudioChunk unconditionally, so
 * on any plain-http origin (LAN IP, host.docker.internal, an http deploy) we
 * end up with polyfill codecs and native data objects. Feeding a native chunk
 * to the polyfill decoder throws inside its async queue, which *closes* the
 * decoder, after which every decode() throws InvalidStateError "Unconfigured"
 * — one per packet, forever. So each codec below is paired with the data
 * classes of its own flavour (_EncodedAudioChunkClass / _AudioDataClass) and
 * the globals are never used for construction.
 *
 * ORDER IS NOT SELF-ENFORCING. The WebCodecs decoder and encoder queues each
 * preserve order internally, but anything we `await` *between* them does not:
 * the polyfill's decoder fires its output callback for a whole decode batch in
 * a synchronous loop, so ~30 conversions start back-to-back and complete in
 * whatever order the browser finishes them. An `OfflineAudioContext` per frame
 * (the old convert path) resolves out of order in ~5% of bursts when idle and
 * ~33% under main-thread contention, displacing frames by up to 5 positions —
 * and the native Opus encoder derives its output timestamps from its own sample
 * counter, so the swap produces byte-different audio under an *identical*
 * timestamp ladder: no gap, no duplicate PTS, no muxer clamp, no MSE error, no
 * log line. Just occasional ~32 ms of audio played out of sequence.
 *
 * So: everything that touches shared state (_anchorTsUs, _sampleAccum,
 * _totalOutSamples) or hands samples to the encoder must run in decoder-callback
 * order. `_extractFrame` is synchronous and does all the accounting; the encode
 * is synchronous too whenever no resampling is needed — which covers every
 * flavour-mismatch repackage (AC3/E-AC3/DTS decoded by the polyfill and encoded
 * natively, already at 48 kHz stereo). Only a genuine resample/downmix still
 * needs the OfflineAudioContext, and those are serialized through `_renderChain`.
 *
 * Output timestamps are rescaled from WebCodecs microseconds to the Opus
 * native 1/48000 timebase that the muxer is initialized with.
 */

var OPUS_TB_DEN = 48000; // output timebase denominator (Hz)

// Failure containment. A WebCodecs codec that hits an error transitions to
// "closed" (the libav.js polyfill reports *any* non-configured state as
// "Unconfigured"), and then every single decode()/encode() call throws — at
// ~43 AAC packets/s that is a throw + a console line per packet, forever, which
// on its own pegs the main thread hard enough to hang the tab. So: recreate the
// codec pair a bounded number of times, rate-limit the warn, and give up (the
// owner drops audio) rather than spin.
var AUDIO_RECONFIG_LIMIT = 3;      // codec-pair recreations before giving up
var AUDIO_SUBMIT_FAIL_LIMIT = 10;  // consecutive submit throws before giving up
var AUDIO_ENCODE_FAIL_LIMIT = 20;  // consecutive encode throws before giving up
var AUDIO_WARN_GAP_MS = 2000;      // min gap between the failure warns

// Lazy one-time bootstrap for the polyfill. Loads the vendor JS, then calls
// LibAVWebCodecs.load({LibAV}) pointing it at our existing LibAV wrapper so
// its decoder instances reuse our WASM build. Resolves with the polyfill's
// exported namespace; subsequent calls return the cached promise.
// Bump this when the vendored polyfill is patched so previously-cached copies
// aren't reused. Matches the ?v= suffix convention used in index.html.
var POLYFILL_VERSION = "sp2";

// The native WebCodecs classes, or null where the browser doesn't expose them.
// Captured once, at load, and always used by name rather than by reading the
// globals later: a browser may expose only *some* of these (see the flavour
// note above), and nothing here ever patches a global.
var NATIVE_AudioDecoder = (typeof AudioDecoder !== "undefined") ? AudioDecoder : null;
var NATIVE_AudioEncoder = (typeof AudioEncoder !== "undefined") ? AudioEncoder : null;
var NATIVE_EncodedAudioChunk = (typeof EncodedAudioChunk !== "undefined") ? EncodedAudioChunk : null;
var NATIVE_AudioData = (typeof AudioData !== "undefined") ? AudioData : null;

var _polyfillReady = null;
function ensurePolyfillReady() {
    if (_polyfillReady) return _polyfillReady;
    _polyfillReady = (async function() {
        await loadVendor("webcodecs-polyfill",
            "vendor/libavjs-webcodecs-polyfill.js?v=" + POLYFILL_VERSION);
        if (typeof LibAVWebCodecs === "undefined") {
            throw new Error("LibAVWebCodecs polyfill failed to load");
        }
        await LibAVWebCodecs.load({
            LibAV: (typeof LibAV !== "undefined") ? LibAV : undefined
        });
        return LibAVWebCodecs;
    })();
    return _polyfillReady;
}

function AudioReencoder() {
    this.decoder = null;
    this.encoder = null;
    this._outputQueue = [];
    this.ready = false;
    this.inputCodec = null;
    this.inputSampleRate = 48000;
    this.inputChannels = 2;
    this.inputExtradata = null;
    // Source stream timebase (ticks-to-seconds = num/den). Used to convert
    // demuxer packet timestamps (stream-native ticks) into the microseconds
    // that WebCodecs requires on EncodedAudioChunk. Default 1/1000000 (µs).
    this.inputTimeBaseNum = 1;
    this.inputTimeBaseDen = 1000000;
    this.outputSampleRate = 48000;
    this.outputChannels = 2;
    // Codec + data classes, resolved in init(). Two independent flavour
    // decisions — the decoder may be polyfill while the encoder is native — and
    // each codec is paired with the data class it can actually consume.
    this._AudioDecoderClass = NATIVE_AudioDecoder;
    this._EncodedAudioChunkClass = NATIVE_EncodedAudioChunk;   // decoder input
    this._AudioEncoderClass = NATIVE_AudioEncoder;
    this._AudioDataClass = NATIVE_AudioData;                   // encoder input
    this._usingPolyfill = false;      // decoder is the polyfill's
    this._encoderIsPolyfill = false;  // encoder is the polyfill's
    this._codecError = null;    // last error reported by a codec error callback
    // Bresenham accumulator for frame-count resampling — bounded by srcRate, so
    // long-run output count converges to the exact srcFrames × out/in ratio.
    this._sampleAccum = 0;
    // Timestamp anchor: the first input frame's timestamp seeds this, then all
    // subsequent output AudioData timestamps are derived from a running output-
    // sample count so the encoder sees a self-consistent (sample-count, ts) pair.
    this._anchorTsUs = null;
    this._totalOutSamples = 0;
    // Serialization for the resample/downmix path (see the ordering note at the
    // top). Only frames that actually need an OfflineAudioContext go through it;
    // everything else is encoded synchronously in decoder-callback order.
    this._renderChain = Promise.resolve();
    // Bumped by reset()/reconfigureInput()/destroy() and by the codec-pair
    // recreate in _ensureConfigured. A render queued against the old codec pair
    // must not be encoded into the new one — post-seek that would splice
    // pre-seek audio into the stream.
    this._generation = 0;
    // Failure containment (see the limits at the top of the file).
    this._reconfigs = 0;        // codec-pair recreations so far
    this._submitFails = 0;      // consecutive submitPackets() throws
    this._encodeFails = 0;      // consecutive encoder.encode() throws
    this._lastWarnTs = 0;       // rate-limiter for the failure warns
    this._failed = false;       // audio is dead; onFailure already fired
    // Set by the owner (ClientPlayer) to be told that audio is unrecoverable so
    // it can rebuild the pipeline video-only. Without this the muxed
    // SourceBuffer keeps an audio track with zero samples, and MSE — whose
    // buffered range is the *intersection* of all tracks — never becomes
    // playable: readyState sticks at 1 and currentTime never leaves 0.
    this.onFailure = null;
}

// Map ffprobe codec names to WebCodecs codec strings for AudioDecoder
function mapAudioCodecToWebCodecs(codec) {
    switch (codec.toLowerCase()) {
        case "ac3": return "ac-3";
        case "eac3": case "e-ac-3": return "ec-3";
        case "aac": return "mp4a.40.2";
        case "mp3": return "mp3";
        case "opus": return "opus";
        case "flac": return "flac";
        case "vorbis": return "vorbis";
        case "dts":
            // DTS is not universally supported by WebCodecs; the libav.js
            // polyfill fallback handles it.
            return "dts";
        default: return null;
    }
}

// Check if an audio codec needs re-encoding for MSE playback
function audioNeedsReencode(codec) {
    var mseCodec = mapAudioCodecToMSE(codec);
    if (!mseCodec) return true;
    var mimeType = 'audio/mp4; codecs="' + mseCodec + '"';
    return !MediaSource.isTypeSupported(mimeType);
}

AudioReencoder.prototype._buildDecoderConfig = function() {
    var decoderCodec = mapAudioCodecToWebCodecs(this.inputCodec);
    if (!decoderCodec) {
        throw new Error("Unsupported audio codec for WebCodecs: " + this.inputCodec);
    }
    var cfg = {
        codec: decoderCodec,
        sampleRate: this.inputSampleRate || 48000,
        numberOfChannels: this.inputChannels || 2
    };
    // Pass AudioSpecificConfig / codec private data when we have it. WebCodecs
    // trusts `description` over our channel-count guesses, which matters for
    // AAC streams where the container channel field is zero and the real
    // layout lives in the ASC bytes (patched by demuxer.fixAudioParams).
    if (this.inputExtradata && this.inputExtradata.length > 0) {
        cfg.description = this.inputExtradata;
    }
    return cfg;
};

// Pick a decoder implementation that actually supports the current config.
// Tries native first (hardware-accelerated where possible), falls back to the
// libav.js polyfill (CPU decode in WASM) when native rejects the codec.
// Throws if neither supports it.
AudioReencoder.prototype._selectDecoderImpl = async function() {
    var cfg = this._buildDecoderConfig();

    // Native path.
    if (NATIVE_AudioDecoder) {
        try {
            var nativeSupport = await NATIVE_AudioDecoder.isConfigSupported(cfg);
            if (nativeSupport && nativeSupport.supported) {
                this._AudioDecoderClass = NATIVE_AudioDecoder;
                this._EncodedAudioChunkClass = NATIVE_EncodedAudioChunk;
                this._usingPolyfill = false;
                return;
            }
        } catch (e) { /* fall through to polyfill */ }
    }

    // Polyfill path.
    var pf;
    try {
        pf = await ensurePolyfillReady();
    } catch (e) {
        throw new Error("No decoder available for " + this.inputCodec
            + " (native rejected, polyfill load failed: " + e.message + ")");
    }
    var pfSupport = await pf.AudioDecoder.isConfigSupported(cfg);
    if (!pfSupport || !pfSupport.supported) {
        throw new Error("No decoder available for " + this.inputCodec
            + " (native rejected, polyfill also rejected)");
    }
    this._AudioDecoderClass = pf.AudioDecoder;
    this._EncodedAudioChunkClass = pf.EncodedAudioChunk;
    this._usingPolyfill = true;
    SP.log.debug("AudioReencoder", "Using libav polyfill for codec:", this.inputCodec);
};

AudioReencoder.prototype._createDecoder = function() {
    var self = this;
    // ⚠ Generation captured at construction. Closing a WebCodecs decoder does
    // not un-queue callbacks already in flight (least of all on the libav
    // polyfill), so a frame from the PREVIOUS track can arrive after
    // reset()/reconfigureInput() nulled `_anchorTsUs` and re-seed the anchor —
    // a constant A/V offset after an audio-track switch that nothing corrects.
    // The _renderChain check is too late: _extractFrame anchors before it.
    var gen = this._generation;
    this.decoder = new this._AudioDecoderClass({
        output: function(frame) {
            if (gen !== self._generation) {
                try { frame.close(); } catch (e) {}
                return;
            }
            self._onDecodedFrame(frame);
        },
        error: function(e) {
            // A WebCodecs error callback means the codec has closed itself —
            // it will never accept another packet. Remember it so the next
            // submit re-creates the pair instead of throwing per packet.
            SP.log.error("AudioReencoder", "Decode error:", e);
            self._codecError = e;
        }
    });
    this.decoder.configure(this._buildDecoderConfig());
};

AudioReencoder.prototype._createEncoder = function() {
    var self = this;
    // Same generation guard one step later: a chunk still in flight from the old
    // encoder would otherwise land in the NEW _outputQueue and be muxed.
    var gen = this._generation;
    // Encoder stays native — AudioEncoder for Opus is reliably available.
    this.encoder = new this._AudioEncoderClass({
        output: function(chunk, metadata) {
            if (gen !== self._generation) return;
            self._onEncodedChunk(chunk, metadata);
        },
        error: function(e) {
            SP.log.error("AudioReencoder", "Encode error:", e);
            self._codecError = e;
        }
    });
    this.encoder.configure({
        codec: "opus",
        sampleRate: this.outputSampleRate,
        numberOfChannels: this.outputChannels,
        bitrate: 128000
    });
};

// Give up on audio for good. The owner (ClientPlayer) rebuilds the pipeline
// video-only so the user still gets a picture instead of a wedged player.
AudioReencoder.prototype._fail = function(err) {
    if (this._failed) return;
    this._failed = true;
    this.ready = false;
    SP.log.error("AudioReencoder", "Audio pipeline unrecoverable — dropping audio:", err);
    var cb = this.onFailure;
    if (typeof cb === "function") {
        try { cb(err); } catch (e) { SP.log.error("AudioReencoder", "onFailure threw:", e); }
    }
};

// True when both codecs are live and can take packets. If either has fallen out
// of "configured" (an error callback closed it), recreate the pair — configure()
// runs again — a bounded number of times before failing the audio tier.
AudioReencoder.prototype._ensureConfigured = function() {
    if (this._failed || !this.ready) return false;
    var decOk = this.decoder && this.decoder.state === "configured";
    var encOk = this.encoder && this.encoder.state === "configured";
    if (decOk && encOk) return true;

    if (this._reconfigs >= AUDIO_RECONFIG_LIMIT) {
        this._fail(this._codecError || new Error("audio codec stuck in state dec="
            + (this.decoder && this.decoder.state) + " enc="
            + (this.encoder && this.encoder.state)));
        return false;
    }
    this._reconfigs++;
    // Anything already queued on _renderChain belongs to the codec pair we are
    // about to discard.
    this._generation++;
    SP.log.warn("AudioReencoder", "Codec not configured (dec="
        + (this.decoder && this.decoder.state) + " enc="
        + (this.encoder && this.encoder.state) + ") — re-configuring, attempt "
        + this._reconfigs + "/" + AUDIO_RECONFIG_LIMIT);
    try {
        try { this.decoder.close(); } catch (e) {}
        try { this.encoder.close(); } catch (e) {}
        this._outputQueue = [];
        this._sampleAccum = 0;
        this._anchorTsUs = null;
        this._totalOutSamples = 0;
        this._codecError = null;
        this._encodeFails = 0;
        this._createDecoder();
        this._createEncoder();
    } catch (e) {
        this._fail(e);
        return false;
    }
    return this.decoder.state === "configured" && this.encoder.state === "configured";
};

AudioReencoder.prototype.init = async function(inputCodec, sampleRate, channels, extradata, timeBase) {
    this.inputCodec = inputCodec;
    this.inputSampleRate = sampleRate || 48000;
    this.inputChannels = channels || 2;
    this.inputExtradata = extradata || null;
    if (timeBase && timeBase.den > 0) {
        this.inputTimeBaseNum = timeBase.num;
        this.inputTimeBaseDen = timeBase.den;
    }

    // Encoder: native AudioEncoder where the browser has one (it always speaks
    // Opus), else the polyfill's (libopus, compiled into our sp-audio libav
    // build). A missing native AudioEncoder is the norm on any non-secure-context
    // origin, not just on browsers without WebCodecs. Whichever we pick, the
    // AudioData class we hand it must be of the same flavour.
    if (NATIVE_AudioEncoder) {
        this._AudioEncoderClass = NATIVE_AudioEncoder;
        this._AudioDataClass = NATIVE_AudioData;
        this._encoderIsPolyfill = false;
    } else {
        var pfEnc = await ensurePolyfillReady();
        this._AudioEncoderClass = pfEnc.AudioEncoder;
        this._AudioDataClass = pfEnc.AudioData;
        this._encoderIsPolyfill = true;
    }

    // Select decoder implementation (native fast-path or polyfill fallback).
    // Sets _AudioDecoderClass + the matching _EncodedAudioChunkClass.
    await this._selectDecoderImpl();

    // Downmix to stereo for compatibility
    this.outputChannels = Math.min(this.inputChannels, 2);
    this.outputSampleRate = OPUS_TB_DEN; // Opus works best at 48 kHz

    this._createDecoder();
    this._createEncoder();

    this.ready = true;
    SP.log.debug("AudioReencoder", "Initialized:", inputCodec, "->", "Opus",
        this.outputChannels + "ch", this.outputSampleRate + "Hz",
        "decoder=" + (this._usingPolyfill ? "polyfill" : "native"),
        "encoder=" + (this._encoderIsPolyfill ? "polyfill" : "native"));
};

// Pack per-channel float planes into the interleaved f32 layout AudioData
// wants. `read(ch)` returns the plane for channel ch (a Float32Array from the
// decoded frame, or an AudioBuffer channel after rendering).
function interleaveF32(read, frames, channels) {
    var out = new Float32Array(frames * channels);
    for (var c = 0; c < channels; c++) {
        var plane = read(c);
        for (var i = 0; i < frames; i++) out[i * channels + c] = plane[i];
    }
    return out;
}

// Pull a decoded frame apart into plain arrays and advance every piece of
// shared timing state. SYNCHRONOUS ON PURPOSE — this is what makes the whole
// path order-correct (see the ordering note at the top). It also closes the
// frame immediately rather than holding decoder-owned memory across an await.
//
// Returns a descriptor the encode step can consume with no further access to
// the AudioData.
AudioReencoder.prototype._extractFrame = function(frame) {
    var srcRate = frame.sampleRate;
    var srcCh = frame.numberOfChannels;
    var srcFrames = frame.numberOfFrames;

    // Extract planar float samples from the decoded frame.
    var planes = new Array(srcCh);
    for (var c = 0; c < srcCh; c++) {
        var buf = new Float32Array(srcFrames);
        frame.copyTo(buf, { planeIndex: c, format: "f32-planar" });
        planes[c] = buf;
    }

    // Seed the timestamp anchor from the first input frame so output stays
    // tied to the source media timeline (including post-seek positions).
    if (this._anchorTsUs === null) this._anchorTsUs = frame.timestamp;

    frame.close();

    // Bresenham frame-count selection: maintain an integer accumulator so
    // outFrames alternates between floor and ceil of the true ratio, keeping
    // the long-run average exact. Bounded by srcRate, never grows unbounded.
    // An OfflineAudioContext renders exactly the length it was constructed with,
    // so this is also the rendered frame count on the resample path.
    this._sampleAccum += srcFrames * this.outputSampleRate;
    var outFrames = Math.floor(this._sampleAccum / srcRate);
    this._sampleAccum -= outFrames * srcRate;
    if (outFrames < 1) outFrames = 1;

    // Derive timestamp from cumulative output samples so the (numberOfFrames,
    // timestamp) pair the encoder sees is internally consistent across the run.
    var tsUs = this._anchorTsUs + Math.round(
        this._totalOutSamples * 1e6 / this.outputSampleRate);
    this._totalOutSamples += outFrames;

    return {
        planes: planes,
        srcRate: srcRate,
        srcCh: srcCh,
        srcFrames: srcFrames,
        outFrames: outFrames,
        tsUs: tsUs,
        generation: this._generation
    };
};

// Build the encoder's AudioData from an extracted frame whose sample rate and
// channel count ALREADY match the encoder config — a pure repackage into the
// encoder's flavour, no resampling, no downmix, no await.
//
// This is the common case and it used to run through an OfflineAudioContext for
// nothing: Chrome rejects `ec-3`/`ac-3` in AudioDecoder but ships a native
// AudioEncoder, so every AC3/E-AC3 track lands on polyfill-decoder +
// native-encoder — a flavour mismatch with an identical 48 kHz stereo format.
// That was ~31 OfflineAudioContexts (each spinning a Blink render thread) per
// second of audio, all of them racing each other. See the ordering note.
AudioReencoder.prototype._repackage = function(ex) {
    return new this._AudioDataClass({
        format: "f32",
        sampleRate: this.outputSampleRate,
        numberOfFrames: ex.outFrames,
        numberOfChannels: this.outputChannels,
        timestamp: ex.tsUs,
        data: interleaveF32(function(c) { return ex.planes[c]; },
            ex.outFrames, this.outputChannels)
    });
};

// Resample and/or downmix an extracted frame to the encoder's expected format
// using an OfflineAudioContext (which uses the browser's built-in high-quality
// resampler and standard ITU-R BS.775-1 downmix). WebCodecs AudioEncoder
// requires frames to match encoder.configure() exactly — it does NOT
// auto-convert. Common mismatch: source is 44.1 kHz or multichannel.
//
// ⚠ Callers MUST go through _renderChain: two OfflineAudioContexts started
// back-to-back do not resolve in order.
AudioReencoder.prototype._render = async function(ex) {
    var oac = new OfflineAudioContext(this.outputChannels, ex.outFrames, this.outputSampleRate);
    var srcBuf = oac.createBuffer(ex.srcCh, ex.srcFrames, ex.srcRate);
    for (var ch = 0; ch < ex.srcCh; ch++) srcBuf.copyToChannel(ex.planes[ch], ch);
    var bs = oac.createBufferSource();
    bs.buffer = srcBuf;
    bs.connect(oac.destination);
    bs.start();
    var rendered = await oac.startRendering();

    var renderedFrames = rendered.length;
    return new this._AudioDataClass({
        format: "f32",
        sampleRate: this.outputSampleRate,
        numberOfFrames: renderedFrames,
        numberOfChannels: this.outputChannels,
        timestamp: ex.tsUs,
        data: interleaveF32(function(c) { return rendered.getChannelData(c); },
            renderedFrames, this.outputChannels)
    });
};

// Hand one converted frame to the encoder. Closes it either way.
AudioReencoder.prototype._encodeConverted = function(data) {
    try {
        this.encoder.encode(data);
        this._encodeFails = 0;
    } finally {
        data.close();
    }
};

// Shared failure handling for the decode→encode path.
//
// Teardown races legitimately land here (the encoder was closed while a decoded
// frame was in flight), so don't shout on the first one — but do NOT swallow
// this unconditionally either: a *persistent* encode failure means zero Opus
// chunks reach the muxer, and since MSE's buffered range is the intersection of
// all tracks in the SourceBuffer, an audio track with no samples silently wedges
// playback at readyState 1 / currentTime 0. A catch swallowing it whole is what
// made that bug invisible.
AudioReencoder.prototype._onConvertError = function(e) {
    if (this._failed || !this.ready) return;
    this._encodeFails = (this._encodeFails || 0) + 1;
    var now = Date.now();
    if (now - this._lastWarnTs > AUDIO_WARN_GAP_MS) {
        this._lastWarnTs = now;
        SP.log.warn("AudioReencoder", "Encode failed ("
            + this._encodeFails + " consecutive):", e);
    }
    if (this._encodeFails >= AUDIO_ENCODE_FAIL_LIMIT) this._fail(e);
};

// Decoder output callback. Called back-to-back for every frame of a decode
// batch, so each branch below either completes synchronously or hands off to
// the serialized _renderChain — never a bare await (see the ordering note).
AudioReencoder.prototype._onDecodedFrame = function(frame) {
    // Fast path: format already matches AND both codecs are the same flavour,
    // so the decoded frame is exactly what the encoder can consume.
    var sameFormat = frame.sampleRate === this.outputSampleRate
        && frame.numberOfChannels === this.outputChannels;
    var sameFlavour = (this._usingPolyfill === this._encoderIsPolyfill);
    if (sameFormat && sameFlavour) {
        try { this._encodeConverted(frame); }
        catch (e) { this._onConvertError(e); }
        return;
    }

    var ex;
    try {
        ex = this._extractFrame(frame);
    } catch (e) {
        try { frame.close(); } catch (_) {}
        this._onConvertError(e);
        return;
    }

    // Flavour repackage only — no resampling needed, so stay synchronous.
    // outFrames === srcFrames whenever the rates match and the Bresenham
    // accumulator is clean; if it somehow isn't, fall through to the render
    // path, which handles an arbitrary in/out length pair correctly.
    if (sameFormat && ex.outFrames === ex.srcFrames) {
        try { this._encodeConverted(this._repackage(ex)); }
        catch (e) { this._onConvertError(e); }
        return;
    }

    // Genuine resample/downmix: queue behind whatever is already rendering so
    // the encoder still sees decode order.
    var self = this;
    this._renderChain = this._renderChain.then(function() {
        // A reset()/reconfigure landed while this frame was queued — its samples
        // belong to the previous codec pair and would splice stale audio in.
        if (ex.generation !== self._generation || self._failed || !self.ready) return;
        return self._render(ex).then(function(data) {
            if (ex.generation !== self._generation) { data.close(); return; }
            self._encodeConverted(data);
        });
    }).catch(function(e) { self._onConvertError(e); });
};

AudioReencoder.prototype._onEncodedChunk = function(chunk, metadata) {
    // Rescale timestamp from WebCodecs microseconds to the muxer's 1/48000
    // timebase (the audio stream's time_base set at ff_init_muxer time).
    var ptsTicks = Math.round((chunk.timestamp || 0) * OPUS_TB_DEN / 1e6);
    var durTicks = Math.round((chunk.duration || 0) * OPUS_TB_DEN / 1e6);

    // Optional drift-tap — populated only when window.__driftTap is enabled.
    // Captures per-chunk timestamp directly from the encoder, bypassing the
    // muxer-lastDts staircase noise that polluted earlier measurements.
    if (typeof window !== "undefined" && window.__driftTap && window.__driftTap.enabled) {
        window.__driftTap.outputs.push({
            ts_us: chunk.timestamp,
            dur_us: chunk.duration,
            bytes: chunk.byteLength,
            wall: performance.now()
        });
    }

    var data = new Uint8Array(chunk.byteLength);
    chunk.copyTo(data);

    this._outputQueue.push({
        data: data,
        pts: ptsTicks,
        dts: ptsTicks,
        duration: durTicks,
        flags: (chunk.type === "key") ? 1 : 0
    });
};

// Feed a batch of raw audio packets to the decoder. Fire-and-forget — the
// WebCodecs decoder queues internally and emits decoded frames asynchronously
// via _onDecodedFrame; encoded chunks arrive at _onEncodedChunk and accumulate
// in _outputQueue. Use drainPackets() to collect.
//
// Packet timestamps arrive in the source stream's native timebase ticks; we
// convert to microseconds here before handing to WebCodecs.
AudioReencoder.prototype.submitPackets = function(packets) {
    if (!this.ready || !packets || packets.length === 0) return;
    // A closed/unconfigured codec throws on every decode() — never spin on it.
    if (!this._ensureConfigured()) return;
    // ticks * tickToUs = microseconds
    var tickToUs = 1e6 * this.inputTimeBaseNum / this.inputTimeBaseDen;
    for (var i = 0; i < packets.length; i++) {
        var pkt = packets[i];
        try {
            var tsUs = Math.round((pkt.pts || 0) * tickToUs);
            var durUs = Math.round((pkt.duration || 0) * tickToUs);
            if (typeof window !== "undefined" && window.__driftTap && window.__driftTap.enabled) {
                window.__driftTap.inputs.push({ ts_us: tsUs, dur_us: durUs, dataLen: (pkt.data && pkt.data.byteLength) || 0 });
            }
            var chunk = new this._EncodedAudioChunkClass({
                type: (pkt.flags & 1) ? "key" : "delta",
                timestamp: tsUs,
                duration: durUs,
                data: pkt.data
            });
            this.decoder.decode(chunk);
            this._submitFails = 0;
        } catch (e) {
            this._submitFails++;
            // Rate-limited: the unbounded version of this log line was itself
            // enough to hang the tab (one throw + one console line per packet).
            var now = Date.now();
            if (now - this._lastWarnTs > AUDIO_WARN_GAP_MS) {
                this._lastWarnTs = now;
                SP.log.warn("AudioReencoder", "Failed to submit packet ("
                    + this._submitFails + " consecutive):", e);
            }
            if (this._submitFails >= AUDIO_SUBMIT_FAIL_LIMIT) {
                this._fail(e);
                return;
            }
        }
    }
};

// Return and clear the encoded-chunk queue. Non-blocking — returns whatever
// the encoder has emitted so far. Call this once per pump iteration.
AudioReencoder.prototype.drainPackets = function() {
    if (this._outputQueue.length === 0) return [];
    var out = this._outputQueue;
    this._outputQueue = [];
    return out;
};

// Await full decode+encode drain and return remaining packets. Use on EOF to
// recover any still-queued tail frames before writing the muxer trailer.
//
// The _renderChain await between the two flushes is load-bearing:
// decoder.flush() resolves once the output callbacks have *fired*, not once
// their conversions have reached the encoder. Flushing the encoder first would
// drain it before the tail frames were ever handed to it, so the last batch of
// audio would be encoded after the final drainPackets() and lost with it.
AudioReencoder.prototype.flush = async function() {
    if (!this.ready) return [];
    try {
        await this.decoder.flush();
        await this._renderChain;
        await this.encoder.flush();
    } catch (e) {
        // Decoder/encoder may have been closed by an error callback.
    }
    return this.drainPackets();
};

// Reset decoder and encoder state without changing input/output configuration.
// Used on seek: Opus is stateful and any half-filled 20 ms frame would corrupt
// output after the seek discontinuity.
AudioReencoder.prototype.reset = async function() {
    if (!this.ready) return;
    // Close and recreate — WebCodecs .reset() semantics vary across polyfill
    // implementations, and recreating is straightforward and cheap.
    try { this.decoder.close(); } catch (e) {}
    try { this.encoder.close(); } catch (e) {}
    this._outputQueue = [];
    // Invalidate anything still queued on _renderChain: those samples were
    // decoded before the seek and must not be spliced into the new stream.
    this._generation++;
    // Re-anchor timestamps to the first post-seek input frame and clear the
    // Bresenham accumulator so frame-count rounding stays unbiased after seek.
    this._sampleAccum = 0;
    this._anchorTsUs = null;
    this._totalOutSamples = 0;
    this._codecError = null;
    this._submitFails = 0;
    this._encodeFails = 0;
    this._createDecoder();
    this._createEncoder();
};

// Swap the input codec for track-switching. Output config (Opus 48 kHz stereo)
// is unchanged, so the muxer's audio codecpar stays valid and the MSE init
// segment does not change.
//
// Verifies decoder support BEFORE tearing down the existing decoder so that
// a failed switch (e.g. neither native nor polyfill handles the codec) leaves
// the previous audio pipeline intact. Re-selects between native/polyfill based
// on the NEW codec's config — a switch from AAC (native) to EAC3 (polyfill)
// swaps the decoder class as well.
AudioReencoder.prototype.reconfigureInput = async function(inputCodec, sampleRate, channels, extradata, timeBase) {
    var prev = {
        inputCodec: this.inputCodec,
        inputSampleRate: this.inputSampleRate,
        inputChannels: this.inputChannels,
        inputExtradata: this.inputExtradata,
        inputTimeBaseNum: this.inputTimeBaseNum,
        inputTimeBaseDen: this.inputTimeBaseDen,
        _AudioDecoderClass: this._AudioDecoderClass,
        _EncodedAudioChunkClass: this._EncodedAudioChunkClass,
        _usingPolyfill: this._usingPolyfill
    };
    this.inputCodec = inputCodec;
    this.inputSampleRate = sampleRate || 48000;
    this.inputChannels = channels || 2;
    this.inputExtradata = extradata || null;
    if (timeBase && timeBase.den > 0) {
        this.inputTimeBaseNum = timeBase.num;
        this.inputTimeBaseDen = timeBase.den;
    }

    try {
        await this._selectDecoderImpl();
    } catch (e) {
        // Roll back — neither native nor polyfill supports the new codec.
        this.inputCodec = prev.inputCodec;
        this.inputSampleRate = prev.inputSampleRate;
        this.inputChannels = prev.inputChannels;
        this.inputExtradata = prev.inputExtradata;
        this.inputTimeBaseNum = prev.inputTimeBaseNum;
        this.inputTimeBaseDen = prev.inputTimeBaseDen;
        this._AudioDecoderClass = prev._AudioDecoderClass;
        this._EncodedAudioChunkClass = prev._EncodedAudioChunkClass;
        this._usingPolyfill = prev._usingPolyfill;
        throw e;
    }

    // Keep the same outputChannels — changing it mid-stream would invalidate
    // the already-written OpusHead. If the new track is mono and the previous
    // was stereo, Opus will re-expand to stereo silently.
    await this.reset();
};

AudioReencoder.prototype.destroy = function() {
    this._generation++;   // drop anything still queued on _renderChain
    if (this.decoder) {
        try { this.decoder.close(); } catch (e) {}
        this.decoder = null;
    }
    if (this.encoder) {
        try { this.encoder.close(); } catch (e) {}
        this.encoder = null;
    }
    this.ready = false;
    this._outputQueue = [];
};

/* Client Player - MediaSource pipeline for client-side container transmux.
 *
 * Single MediaSource, single SourceBuffer containing muxed video + Opus audio.
 * Both tracks share one MediaSource timeline — the browser guarantees A/V
 * sync. Audio is always decoded via WebCodecs AudioDecoder and re-encoded to
 * Opus via WebCodecs AudioEncoder, then fed as a second input stream to the
 * ClientMuxer alongside the video. The muxer produces interleaved fMP4 with
 * both tracks in one init segment + media fragments.
 */

function ClientPlayer(videoElement) {
    this.video = videoElement;
    this.mediaSource = null;
    this.sourceBuffer = null;
    this.demuxer = null;
    this.muxer = null;
    this.audioReencoder = null;
    this.running = false;
    this.probeData = null;
    this.currentAudioTrack = 0;
    this._audioAbsIdx = -1;          // absolute stream index for the active audio track
    this._seekHandler = null;
    this._playingHandler = null;     // 'playing' listener — disarms escalation
    this._waitingHandler = null;     // 'waiting' listener — arms escalation on rebuffer
    this._hasPlayed = false;         // true once playback actually started (gates 'waiting')
    this._seekGeneration = 0;
    this._seekDebounceTimer = null;  // coalesces a scrub into one rebuild
    this._restartInFlight = false;   // a _restartPipeline is running (seek duplicate guard)
    this._restartTarget = 0;
    this._demuxPtsSec = 0;           // furthest source PTS the demuxer has emitted — see _noteDemuxPts
    this._pumpPromise = null;
    this._primerBatch = null;        // first post-seek packet batch (peeked to derive muxer base)
    this._audioDisabled = false;     // sticky: audio tier gave up → rebuild + play video-only

    // Self-healing state (see _startWatchdog / _recover). The pump never dies
    // permanently anymore: any silent stall (error cap, premature EOF, restart
    // throw, wedged playback) is caught by the watchdog and recovered via a
    // re-seek to the current position. onFatal is invoked only after recovery
    // repeatedly fails inside CLIENT_RECOVER_WINDOW_MS — the caller wires it to
    // the transcode fallback.
    this.onFatal = null;
    this._watchdogTimer = null;
    this._recovering = false;
    this._ended = false;             // true once a *legitimate* EOF sealed the MediaSource
    this._lastObservedTime = 0;      // last currentTime the watchdog saw
    this._lastProgressTs = 0;        // wall-clock of the last forward progress
    this._recoveryTimes = [];        // recent recovery timestamps (sliding window)
    this._filepath = null;           // stored so _hardReload can rebuild the pipeline

    // Adaptive buffer escalation (see _escalateBuffer). Per-instance = per-file
    // (player.js builds a fresh ClientPlayer per file), and deliberately NOT reset
    // in load(), so the escalated state survives a _hardReload recovery.
    this._aheadTarget = (SP.config && SP.config.CLIENT_BUFFER_AHEAD) || 30; // dynamic read-ahead cap (s)
    this._escalated = false;         // sticky: switched to big-buffer mode after first lag
    this._prebuffering = false;      // holding playback paused while the escalated buffer fills
    this._quotaCapped = false;       // MSE SourceBuffer refused to grow (append quota hit)
    this._stallEscalateTimer = null; // debounce: escalate only if a stall persists
    this._bufferMonitorTimer = null; // drives the "Building buffer" progress + resume check
    this._pendingAppend = null;      // fMP4 bytes held back when the SourceBuffer was full

    // Subordinate concerns kept as separate objects — see end of file.
    this.subtitles = new ClientSubtitleCollector(this);
}

// Combined video+audio MIME for the single muxed SourceBuffer. Audio half is
// always "opus" because we always re-encode to Opus regardless of source.
ClientPlayer.prototype._buildMimeType = function() {
    var pd = this.probeData;
    var v = mapVideoCodecToMSE(pd.video.codec, pd.video.profile,
        pd.video.bit_depth, pd.video.width, pd.video.height);
    if (!v) throw new Error("Cannot map video codec: " + pd.video.codec);
    if (pd.audio && pd.audio.length > 0 && !this._audioDisabled) {
        return 'video/mp4; codecs="' + v + ',opus"';
    }
    return 'video/mp4; codecs="' + v + '"';
};

function waitForSBUpdate(sb) {
    // Null when a teardown (e.g. _hardReload's load()) dropped the SourceBuffer
    // under an append still in flight. Resolving is right: every caller
    // re-checks for teardown next. Throwing only buried the real error as
    // "Cannot read properties of null (reading 'updating')".
    if (!sb) return Promise.resolve();
    if (!sb.updating) return Promise.resolve();
    return new Promise(function(resolve) {
        sb.addEventListener("updateend", resolve, { once: true });
    });
}

function getBufferedAhead(video) {
    if (!video.buffered || video.buffered.length === 0) return 0;
    for (var i = 0; i < video.buffered.length; i++) {
        if (video.buffered.start(i) <= video.currentTime && video.buffered.end(i) > video.currentTime) {
            return video.buffered.end(i) - video.currentTime;
        }
    }
    return 0;
}

function sleep(ms) {
    return new Promise(function(resolve) { setTimeout(resolve, ms); });
}

ClientPlayer.prototype.load = async function(filepath, probeData, audioTrackIdx) {
    this.cleanup();
    this._filepath = filepath;       // stored so _hardReload can rebuild the pipeline
    this.probeData = probeData;
    this.currentAudioTrack = audioTrackIdx || 0;
    this.stats = { bytesRead: 0, packetsRead: 0, startTime: Date.now(), framesDropped: 0 };
    this._ended = false;
    this._demuxPtsSec = 0;
    this._recovering = false;
    this._recoveryTimes = [];

    var fileUrl = "/direct/" + encodeFilePath(filepath);

    // 1. Create MediaSource
    this.mediaSource = new MediaSource();
    this.video.src = URL.createObjectURL(this.mediaSource);

    await new Promise(function(resolve, reject) {
        var timeout = setTimeout(function() {
            reject(new Error("MediaSource sourceopen timeout after 10s"));
        }, 10000);
        this.mediaSource.addEventListener("sourceopen", function() {
            clearTimeout(timeout);
            resolve();
        }, { once: true });
    }.bind(this));

    // 2. Build combined video+Opus MIME
    var mimeType = this._buildMimeType();
    SP.log.debug("ClientPlayer", "MSE MIME:", mimeType);
    if (!MediaSource.isTypeSupported(mimeType)) {
        throw new Error("MediaSource does not support: " + mimeType);
    }
    this.sourceBuffer = this.mediaSource.addSourceBuffer(mimeType);
    this.sourceBuffer.mode = "segments";

    // 3. Demuxer
    setStatus("Loading decoder...", "#4dabf7", true);
    this.demuxer = new ClientDemuxer(fileUrl, probeData.file_size);
    // Buffering UI hooks: the demuxer retries failed range reads indefinitely
    // rather than faking EOF, so the right UX during a network hiccup is the
    // browser-native buffer-pause feel — same status badge change a stalled
    // HLS player would do. We also log stall start/recovery (with how long the
    // outage lasted) so a copied log shows the network timeline.
    var self = this;
    this.demuxer.onStallStart = function() {
        self._stallStartTs = Date.now();
        SP.log.warn("ClientPlayer", "Network stall — range read retrying ["
            + self._diag() + "]");
        if (!self._prebuffering) setStatus("Buffering…", "#ffd43b", true);
        // A failing byte source is one kind of "network lag" — arm escalation.
        self._armEscalation();
    };
    this.demuxer.onStallEnd = function() {
        var ms = self._stallStartTs ? (Date.now() - self._stallStartTs) : 0;
        SP.log.info("ClientPlayer", "Network stall recovered after " + ms + "ms");
        self._stallStartTs = 0;
        self._disarmEscalation(); // cleared before the debounce fired → not persistent
        if (!self._prebuffering) setStatus("Client-side", "#51cf66");
    };
    await this.demuxer.init();

    // Discover subtitle streams (piggyback collection during playback)
    var subIndices = [];
    for (var i = 0; i < this.demuxer.streams.length; i++) {
        var s = this.demuxer.streams[i];
        if (s.codec_type === this.demuxer.libav.AVMEDIA_TYPE_SUBTITLE) {
            subIndices.push(s.index);
        }
    }
    this.subtitles.reset();
    this.subtitles.setStreamIndices(subIndices);

    // 4. Resolve active audio stream and init the re-encoder. Skipped when a
    //    prior audio failure disabled the tier (sticky) — see _dropAudio.
    if (probeData.audio && probeData.audio.length > 0 && !this._audioDisabled) {
        await this.demuxer.fixAudioParams(probeData);
        this._audioAbsIdx = this.demuxer.getAudioStreamIndex(this.currentAudioTrack);
        if (this._audioAbsIdx < 0) {
            throw new Error("Audio track " + this.currentAudioTrack + " not found in container");
        }
        this.demuxer.setAudioStream(this._audioAbsIdx);
        var audioInfo = probeData.audio[this.currentAudioTrack];
        var extradata = await this.demuxer.getAudioExtradata(this._audioAbsIdx);
        var audioStream = this.demuxer.streams[this._audioAbsIdx];
        this.audioReencoder = new AudioReencoder();
        // If the audio tier declares itself unrecoverable mid-stream (codec
        // stuck unconfigured / repeated submit or encode failures), rebuild the
        // pipeline video-only rather than feed a dead codec forever.
        var self2 = this;
        this.audioReencoder.onFailure = function(err) { self2._dropAudio(err); };
        await this.audioReencoder.init(
            audioInfo.codec,
            audioInfo.sample_rate || 48000,
            audioInfo.channels || 2,
            extradata,
            { num: audioStream.time_base_num, den: audioStream.time_base_den }
        );
    } else {
        this._audioAbsIdx = -1;
        this.demuxer.audioStreamIndex = -1;
    }

    // 5. Muxer (video + Opus audio if present)
    this.muxer = new ClientMuxer(this.demuxer.libav);
    await this.muxer.init(await this._buildStreamInfos());

    // 6. Duration
    if (probeData.duration > 0) {
        this.mediaSource.duration = probeData.duration;
    }

    // 7. Seek handler
    this._setupSeekHandler();

    // 8. Pump
    this.running = true;
    this._pumpPromise = this._pumpLoop();

    // 9. Stall watchdog — turns any silent pipeline death into a re-seek+resume.
    this._startWatchdog();

    SP.log.debug("ClientPlayer", "Started unified video+audio pipeline");
};

ClientPlayer.prototype._pumpLoop = async function() {
    var firstData = true;
    var leadHeld = false;
    SP.log.debug("ClientPlayer", "Pump start [" + this._diag() + "]");
    try {
    while (this.running) {
        try {
            // Flush any batch held back by a full SourceBuffer before reading
            // more — fMP4 fragments must append in order, so pending goes first.
            if (this._pendingAppend) {
                if (await this._tryAppend(this._pendingAppend)) {
                    this._pendingAppend = null;
                } else {
                    await sleep(500);
                    continue;
                }
            }

            var ahead = getBufferedAhead(this.video);
            // Idle once we've filled the current read-ahead target. _aheadTarget
            // starts at CLIENT_BUFFER_AHEAD and jumps to the escalated cushion
            // after the first persistent stall (see _escalateBuffer).
            if (ahead > this._aheadTarget) {
                if (!this._prebuffering) setStatus("Client-side", "#51cf66");
                await sleep(1000);
                continue;
            }

            if (firstData) {
                setStatus("Buffering...", "#ffd43b", true);
            }

            // Consume the primer batch from _restartPipeline first — those
            // packets were already read from the demuxer to derive the muxer
            // base PTS, so re-reading here would skip past them.
            var result;
            if (this._primerBatch) {
                result = this._primerBatch;
                this._primerBatch = null;
            } else if (this._demuxLeadExceeded()) {
                // The demuxer is minutes past the playhead and the buffer still
                // is not full: whatever it read is not reaching MSE. Reading on
                // ends with the whole file inside the muxer. Hold, keep draining
                // audio, and let the watchdog judge what it produces from here.
                if (!leadHeld) {
                    leadHeld = true;
                    SP.log.warn("ClientPlayer", "Demuxer far ahead of the buffer — holding reads ["
                        + this._diag() + "]");
                }
                await sleep(500);
                if (!this.running) break;
                result = { packets: {}, eof: false };
            } else {
                leadHeld = false;
                result = await this.demuxer.readPackets(4 * 1024 * 1024);
            }

            if (!this.running) break;

            if (result.eof && Object.keys(result.packets).length === 0) {
                // Premature EOF far from the real end is almost always a
                // transient read fault (flaky range server, proxy 416) or a
                // corrupt region, not the actual end of the file. Sealing the
                // MediaSource here would freeze playback for good. Exit the pump
                // instead; the watchdog re-seeks to currentTime (which clears
                // libav's EOF state) and resumes.
                //
                // Ask the DEMUXER whether it reached the end of the file first:
                // every timestamp here under-reports. currentTime trails the
                // buffer by up to CLIENT_BUFFER_AHEAD, and the buffered end
                // trails the demuxer by the GOP the muxer still holds — on a
                // long-GOP file a real EOF read as premature, the flush was
                // skipped, and every recovery misread it the same way until
                // _giveUp left a permanent spinner just short of the end.
                var eofDur = (this.probeData && this.probeData.duration) || 0;
                var eofCt = this.video ? this.video.currentTime : 0;
                var reachedFileEnd = this.demuxer && this.demuxer.sawFileEnd();
                var eofReached = eofCt;
                if (this.video && this.video.buffered.length) {
                    eofReached = Math.max(eofReached,
                        this.video.buffered.end(this.video.buffered.length - 1));
                }
                var nearEnd = reachedFileEnd || (eofDur <= 0) ||
                    (eofDur - eofReached) <= (SP.config.CLIENT_EOF_GUARD_SEC || 10);
                if (!nearEnd) {
                    SP.log.warn("ClientPlayer", "Premature EOF — produced "
                        + eofReached.toFixed(1) + "s of " + eofDur
                        + "s, demuxPts " + this._demuxPtsSec.toFixed(1)
                        + "s, playhead " + eofCt.toFixed(1) + "s — will recover");
                    break;
                }
                SP.log.info("ClientPlayer", "End of stream (real EOF) [" + this._diag() + "]");
                // A tail is the last GOP. If the muxer is sitting on minutes of
                // media, or holding output it cannot parse, the flush would hand
                // MSE one fragment the size of the rest of the file (meta-watch
                // measured 107 MB → "Fragment truncated" → media error 3). Leave
                // without sealing; the watchdog rebuilds at the playhead.
                var tailSec = this._demuxPtsSec - eofReached;
                var tailMax = SP.config.CLIENT_EOF_TAIL_MAX_SEC;
                var muxHeld = this.muxer && this.muxer.pendingBytes() > 0;
                if (muxHeld || (tailMax > 0 && tailSec > tailMax)) {
                    SP.log.warn("ClientPlayer", "EOF with " + tailSec.toFixed(1)
                        + "s of media unappended"
                        + (muxHeld ? " (" + (this.muxer.pendingBytes() / 1048576).toFixed(1)
                            + " MB held by the muxer)" : "")
                        + " — not flushing, will recover [" + this._diag() + "]");
                    break;
                }
                if (this.mediaSource && this.mediaSource.readyState === "open") {
                    try {
                        // Drain the audio re-encoder first so tail Opus frames
                        // make it into the final mux call alongside the
                        // muxer's lookahead tail.
                        if (this.audioReencoder) {
                            var tailAudio = await this.audioReencoder.flush();
                            if (tailAudio.length > 0 && this._audioAbsIdx >= 0) {
                                var finalBatch = {};
                                finalBatch[this._audioAbsIdx] = tailAudio;
                                var finalFrag = await this.muxer.mux(finalBatch);
                                if (finalFrag && finalFrag.length > 0) {
                                    await this._appendSafe(finalFrag);
                                }
                            }
                        }
                        var tail = await this.muxer.flush();
                        if (tail && tail.length > 0) {
                            await this._appendSafe(tail);
                        }
                    } catch (e) {
                        SP.log.warn("ClientPlayer", "Flush-on-EOF error:", e);
                    }
                    await waitForSBUpdate(this.sourceBuffer);
                    // A teardown during the flush owns the MediaSource now.
                    if (!this.running || !this.sourceBuffer) break;
                    this.mediaSource.endOfStream();
                }
                this._ended = true;
                break;
            }

            // Collect subtitle packets from this batch
            this.subtitles.collect(result.packets);

            // Filter to video + (re-encoded) audio
            var filteredPackets = {};
            var videoIdx = this.demuxer.videoStreamIndex;
            var audioIdx = this._audioAbsIdx;
            this._noteDemuxPts(result.packets, videoIdx, audioIdx);

            if (result.packets[videoIdx]) {
                filteredPackets[videoIdx] = result.packets[videoIdx];
            }
            if (audioIdx >= 0 && this.audioReencoder) {
                if (result.packets[audioIdx] && result.packets[audioIdx].length > 0) {
                    this.audioReencoder.submitPackets(result.packets[audioIdx]);
                }
                var reencoded = this.audioReencoder.drainPackets();
                if (reencoded.length > 0) {
                    filteredPackets[audioIdx] = reencoded;
                }
            }

            if (Object.keys(filteredPackets).length === 0) {
                continue;
            }

            var fmp4Data = await this.muxer.mux(filteredPackets);

            if (!this.running) break;

            // Output the collector cannot get past is never coming out (see
            // ClientMuxer._noteHeld). Leave now, while there is still buffer to
            // play: the watchdog rebuilds as it drains.
            if (this.muxer.isStuck(SP.config.CLIENT_MUX_PENDING_MAX_BYTES)) {
                SP.log.warn("ClientPlayer", "Muxer output stuck ("
                    + (this.muxer.pendingBytes() / 1048576).toFixed(1) + " MB held over "
                    + this.muxer.heldCalls() + " calls) — exiting for watchdog recovery ["
                    + this._diag() + "]");
                break;
            }

            if (fmp4Data && fmp4Data.length > 0) {
                // Append via the quota-aware helper. If the SourceBuffer is still
                // full even after evicting (the real ceiling on the escalated
                // cushion for high-bitrate files), stash the exact bytes — never
                // re-mux, the muxer is stateful — and flush them at the top of the
                // next iteration once the advancing playhead has freed space.
                var appended = await this._tryAppend(fmp4Data);
                if (!appended) {
                    this._pendingAppend = fmp4Data;
                    await sleep(500);
                    continue;
                }

                this.stats.bytesRead += fmp4Data.length;
                this.stats.packetsRead++;
                // A successful append clears the error tally: the threshold
                // below is about *consecutive* failures, not a lifetime count
                // (which would eventually kill any long playback).
                this.stats.errors = 0;

                if (firstData) {
                    firstData = false;
                    // Don't optimistic-start if we're already holding paused to
                    // fill the escalated buffer (a stall hit before first frame).
                    if (!this._prebuffering) {
                        setStatus("Client-side", "#51cf66");
                        if (this.video.paused) {
                            this.video.play().catch(function() {});
                        }
                    }
                }

                // If first few appends don't produce playable data, fail fast.
                // Skip while the muxer is still measuring reorder depth.
                var stillWarmingUp = this.muxer && typeof this.muxer.isWarmingUp === "function"
                    && this.muxer.isWarmingUp();
                if (!stillWarmingUp && this.stats.packetsRead <= 3 && this.video.readyState === 0) {
                    this.stats._noDataAppends = (this.stats._noDataAppends || 0) + 1;
                    if (this.stats._noDataAppends >= 3) {
                        throw new Error("First 3 appends produced no playable data");
                    }
                }

                this._evictOldData();
            }

        } catch (err) {
            if (!this.running) break;
            this.stats.errors = (this.stats.errors || 0) + 1;
            SP.log.error("ClientPlayer", "Pump error #" + this.stats.errors
                + " [" + this._diag() + "]:", err);

            if (this.stats.errors >= 3) {
                // Three *consecutive* failures (the counter resets on every
                // successful append). Exit the pump rather than spinning on a
                // bad batch — the watchdog re-seeks to the current position and
                // restarts a clean pipeline. Repeated failures inside the
                // recovery window escalate to the transcode fallback.
                SP.log.warn("ClientPlayer", "3 consecutive pump errors — exiting for watchdog recovery");
                setStatus("Buffering…", "#ffd43b", true);
                break;
            }
            await sleep(500);
        }
    }
    } finally {
        // Pump must clear `running` even on exception so subsequent
        // cleanup() / _restartPipeline see the right state.
        this.running = false;
        SP.log.debug("ClientPlayer", "Pump exit [" + this._diag()
            + "] ended=" + this._ended + " firstData=" + firstData);
    }
};

// Track the furthest source PTS the demuxer has handed us, per batch, in each
// track's own timebase. Unlike currentTime or buffered.end it does not lag the
// read position, so it is what tells "demuxer reached the end" apart from "the
// pipeline stopped producing" (the #760 failure: demuxer at EOF, MSE starving).
ClientPlayer.prototype._noteDemuxPts = function(packets, videoIdx, audioIdx) {
    if (!packets) return;
    var streams = (this.demuxer && this.demuxer.streams) || [];
    var self = this;
    var note = function(idx) {
        if (idx < 0) return;
        var list = packets[idx];
        if (!list || !list.length) return;
        var st = streams[idx];
        if (!st || !st.time_base_den) return;
        var pts = list[list.length - 1].pts;
        if (typeof pts !== "number" || !isFinite(pts)) return;
        var sec = pts * st.time_base_num / st.time_base_den;
        if (sec > self._demuxPtsSec) self._demuxPtsSec = sec;
    };
    note(videoIdx);
    note(audioIdx);
};

// Has the demuxer run further past the playhead than any healthy pipeline
// needs? Measured from the demux frontier, not from `buffered`: the point is
// the case where the two have come apart.
ClientPlayer.prototype._demuxLeadExceeded = function() {
    var max = SP.config.CLIENT_DEMUX_LEAD_MAX_SEC;
    if (!(max > 0) || !this.video || !(this._demuxPtsSec > 0)) return false;
    return this._demuxPtsSec - this.video.currentTime > this._aheadTarget + max;
};

// Append that tolerates a teardown landing on either side of its awaits (a
// media error during the EOF flush triggers _hardReload, whose load() nulls
// this.sourceBuffer while the flush is still awaiting it).
ClientPlayer.prototype._appendSafe = async function(bytes) {
    var generation = this._seekGeneration;
    var self = this;
    var torndown = function() {
        return !self.sourceBuffer || !self.running || generation !== self._seekGeneration;
    };
    await waitForSBUpdate(this.sourceBuffer);
    if (torndown()) return;
    this.sourceBuffer.appendBuffer(bytes);
    await waitForSBUpdate(this.sourceBuffer);
};

ClientPlayer.prototype._evictOldData = function() {
    if (!this.sourceBuffer || this.sourceBuffer.updating) return;
    var behind = this.video.currentTime - SP.config.CLIENT_BUFFER_BEHIND;
    if (behind > 1) {
        try {
            this.sourceBuffer.remove(0, behind);
        } catch (e) { /* may be updating */ }
    }
};

// Quota-aware append: appends `bytes` to the SourceBuffer, and on a full buffer
// (QuotaExceededError — the physical ceiling on the escalated cushion) evicts
// what's behind the playhead and retries once. Returns false if it still won't
// fit, so the caller can hold the exact bytes and retry later without re-muxing.
// A full buffer while prebuffering IS "the buffer is full" → resume playback so
// the advancing playhead frees space.
ClientPlayer.prototype._tryAppend = async function(bytes) {
    await waitForSBUpdate(this.sourceBuffer);
    try {
        this.sourceBuffer.appendBuffer(bytes);
        await waitForSBUpdate(this.sourceBuffer);
        this._quotaCapped = false;
        return true;
    } catch (qe) {
        if (!qe || qe.name !== "QuotaExceededError") throw qe;
        this._quotaCapped = true;
        SP.log.warn("ClientPlayer", "SourceBuffer full (quota) — capping buffer, evicting behind");
        if (this._prebuffering) this._resumeFromPrebuffer("buffer full (MSE quota)");
        this._evictOldData();
        await waitForSBUpdate(this.sourceBuffer);
        try {
            this.sourceBuffer.appendBuffer(bytes);
            await waitForSBUpdate(this.sourceBuffer);
            return true;
        } catch (qe2) {
            if (!qe2 || qe2.name !== "QuotaExceededError") throw qe2;
            return false;
        }
    }
};

// Arm the escalation debounce: escalate only if a "network lag" — a failing byte
// source (onStallStart) OR the <video> starving its buffer after it had been
// playing (a 'waiting' rebuffer, the slow-link case) — *persists* past
// CLIENT_ESCALATE_MIN_STALL_MS. A blip that clears first (onStallEnd / 'playing')
// disarms it, so a healthy link doesn't get permanently escalated on one hiccup.
ClientPlayer.prototype._armEscalation = function() {
    if (this._escalated || this._stallEscalateTimer) return;
    var self = this;
    this._stallEscalateTimer = setTimeout(function() {
        self._stallEscalateTimer = null;
        self._escalateBuffer();
    }, (SP.config.CLIENT_ESCALATE_MIN_STALL_MS || 1500));
};

ClientPlayer.prototype._disarmEscalation = function() {
    if (this._stallEscalateTimer) {
        clearTimeout(this._stallEscalateTimer);
        this._stallEscalateTimer = null;
    }
};

// ── Adaptive buffer escalation ─────────────────────────────────────────────
// The first *persistent* network lag (armed above) flips us,
// for the rest of the file, from the optimistic start buffer to a large cushion:
// pause playback and hold it paused while the pump fills to CLIENT_BUFFER_AHEAD_
// ESCALATED. "Filled" is best-effort — whichever of the target, the MSE quota
// ceiling, or EOF comes first — so a high-bitrate file that can't hold 5 min
// still resumes. A "Play now" button lets the user bail out early.
ClientPlayer.prototype._escalateBuffer = function() {
    if (this._escalated || !this.video || this._ended) return;
    this._escalated = true;
    this._aheadTarget = SP.config.CLIENT_BUFFER_AHEAD_ESCALATED || 300;
    this._prebuffering = true;
    SP.log.warn("ClientPlayer", "Persistent stall — escalating buffer to "
        + this._aheadTarget + "s and holding until filled [" + this._diag() + "]");
    try { this.video.pause(); } catch (e) {}
    setStatus("Building buffer…", "#ffd43b", true);

    var self = this;
    if (typeof showBufferOverlay === "function") {
        showBufferOverlay(function() { self._resumeFromPrebuffer("user clicked Play now"); });
    }
    if (this._bufferMonitorTimer) clearInterval(this._bufferMonitorTimer);
    this._bufferMonitorTimer = setInterval(function() { self._bufferMonitorTick(); }, 500);
    this._bufferMonitorTick();
};

// Progress + resume check while holding paused. Resume once the buffer is as
// full as it's going to get: reached the target, hit the MSE quota ceiling, or
// buffered to EOF (remaining media shorter than the target).
ClientPlayer.prototype._bufferMonitorTick = function() {
    if (!this._prebuffering || !this.video) return;
    var ahead = getBufferedAhead(this.video);
    var target = this._aheadTarget;
    if (typeof updateBufferOverlay === "function") updateBufferOverlay(ahead, target);

    var dur = (this.probeData && this.probeData.duration) || 0;
    var atEof = dur > 0 && (this.video.currentTime + ahead) >= (dur - 0.5);
    if (ahead >= target) return this._resumeFromPrebuffer("buffer target reached");
    if (this._quotaCapped) return this._resumeFromPrebuffer("buffer full (MSE quota)");
    if (atEof) return this._resumeFromPrebuffer("buffered to end of file");
};

// Leave prebuffering: stop the monitor, hide the overlay, resume playback. The
// escalated _aheadTarget stays in force, so the pump keeps padding the cushion
// in the background for the rest of the file.
ClientPlayer.prototype._resumeFromPrebuffer = function(reason) {
    if (!this._prebuffering) return;
    this._prebuffering = false;
    if (this._bufferMonitorTimer) { clearInterval(this._bufferMonitorTimer); this._bufferMonitorTimer = null; }
    if (typeof hideBufferOverlay === "function") hideBufferOverlay();
    SP.log.info("ClientPlayer", "Resuming from prebuffer (" + reason + ") ["
        + this._diag() + "]");
    setStatus("Client-side", "#51cf66");
    this._lastObservedTime = this.video ? this.video.currentTime : 0;
    this._lastProgressTs = Date.now();
    try { this.video.play().catch(function() {}); } catch (e) {}
};

// Compact one-line snapshot of the playback state, embedded in log lines at
// every interesting transition so a copied log reads as a timeline of how the
// pipeline got into trouble (buffer drained? pump dead? MSE closed?).
ClientPlayer.prototype._diag = function() {
    var v = this.video;
    var ahead = v ? getBufferedAhead(v) : 0;
    return "ct=" + (v ? v.currentTime.toFixed(2) : "?")
        + " ahead=" + ahead.toFixed(2)
        + " rs=" + (v ? v.readyState : "?")
        + " net=" + (v ? v.networkState : "?")
        + " paused=" + (v ? v.paused : "?")
        + " ms=" + (this.mediaSource ? this.mediaSource.readyState : "none")
        + " running=" + this.running
        + " errs=" + ((this.stats && this.stats.errors) || 0);
};

// ── Self-healing watchdog ──────────────────────────────────────────────────
// Runs while a file is loaded. Each tick it checks whether playback is making
// forward progress; if not — and the stall isn't an expected one (user pause,
// seek, genuine EOF, a restart already in flight) — it recovers by re-seeking
// to the current position. The native <video> "waiting" event already shows
// the spinner, so the user sees: stall → loading → playback resumes.
ClientPlayer.prototype._startWatchdog = function() {
    this._stopWatchdog();
    this._lastObservedTime = this.video ? this.video.currentTime : 0;
    this._lastProgressTs = Date.now();
    var self = this;
    this._watchdogTimer = setInterval(function() { self._watchdogTick(); }, 1000);
};

ClientPlayer.prototype._stopWatchdog = function() {
    if (this._watchdogTimer) {
        clearInterval(this._watchdogTimer);
        this._watchdogTimer = null;
    }
};

ClientPlayer.prototype._watchdogTick = function() {
    var v = this.video;
    if (!v) return;

    var now = Date.now();
    var ct = v.currentTime;
    var advancing = ct > this._lastObservedTime + 0.02;
    if (advancing) {
        this._lastObservedTime = ct;
        this._lastProgressTs = now;
    }

    // A restart already in flight, or we're intentionally holding paused to fill
    // the escalated buffer — leave it alone (don't mistake it for a wedge).
    if (this._recovering || this._prebuffering) { this._lastObservedTime = ct; return; }

    // A fatal element error (MEDIA_ERR_DECODE from a malformed append) pauses
    // the <video>, so it would otherwise look like an intentional pause below.
    // Catch it first — it needs a full MediaSource rebuild (_hardReload), not a
    // re-seek. The view-layer onerror usually fires first; this is the backstop.
    if (v.error) { this._recover("media error " + v.error.code); return; }

    // Stalls we must not fight: nothing is supposed to be playing, or a
    // teardown/restart is already underway.
    if (this._ended || v.ended || v.paused || v.seeking) {
        this._lastObservedTime = ct;
        return;
    }

    var ahead = getBufferedAhead(v);
    var pumpDead = !this.running;
    var stalledMs = now - this._lastProgressTs;

    if (pumpDead && ahead < (SP.config.CLIENT_PUMP_DEAD_REFILL_AHEAD || 2)) {
        // The pump exited (consecutive errors, premature EOF, or a restart
        // throw). Refill just before the existing buffer drains so recovery is
        // as seamless as the network allows.
        this._recover("pump exited");
    } else if (!pumpDead && !advancing && ahead < 0.5
            && stalledMs > (SP.config.CLIENT_STALL_RECOVER_MS || 12000)) {
        // Pump alive but no forward progress and the buffer is empty for a
        // sustained window — the demuxer's own read-retry hasn't resolved it
        // (e.g. a decode wedge, not just a slow network). Force a clean re-seek.
        this._recover("playback wedged");
    }
};

// Restart the pipeline at the current position to recover from a stall. Counts
// recoveries in a sliding window; if they pile up faster than the file can make
// progress, give up and let the caller fall back to the transcode tier.
ClientPlayer.prototype._recover = function(reason) {
    if (this._recovering || this._ended || !this.video) return;

    var now = Date.now();
    var win = SP.config.CLIENT_RECOVER_WINDOW_MS || 30000;
    this._recoveryTimes = (this._recoveryTimes || []).filter(function(t) {
        return now - t < win;
    });
    this._recoveryTimes.push(now);
    if (this._recoveryTimes.length > (SP.config.CLIENT_RECOVER_MAX || 4)) {
        this._giveUp(reason);
        return;
    }

    this._recovering = true;
    SP.log.warn("ClientPlayer", "Auto-recovering (" + reason + ") attempt "
        + this._recoveryTimes.length + "/" + (SP.config.CLIENT_RECOVER_MAX || 4)
        + " in window [" + this._diag() + "]");

    var self = this;
    var resumeTime = this.video.currentTime;
    var settled = function() {
        // Give the freshly-restarted pump a moment to produce data before the
        // next tick judges progress, and re-anchor the progress baseline.
        self._lastObservedTime = self.video ? self.video.currentTime : 0;
        self._lastProgressTs = Date.now();
        self._recovering = false;
    };
    var failed = function() { self._recovering = false; };

    // A fatal element error (MEDIA_ERR_DECODE — e.g. a malformed transmux
    // segment when warmup-measured B-frame reorder depth was too shallow for a
    // later, deeper GOP) can only be cleared by a *new* MediaSource; re-seeking
    // the existing (errored) one is a no-op. Rebuild client-side first — only if
    // that keeps failing does _giveUp drop to the server transcode tier.
    if (this.video.error) {
        this._hardReload(resumeTime).then(settled, failed);
    } else {
        this._restartPipeline(resumeTime, undefined, "Buffering…").then(settled, failed);
    }
};

// Public entry for a fatal <video> error, called from the view-layer onerror
// handler. Routes into the sliding-window recovery (→ _hardReload), so a
// recoverable decode glitch is retried client-side before the view falls back
// to the server transcoder.
ClientPlayer.prototype.handleMediaError = function() {
    var code = (this.video && this.video.error && this.video.error.code) || "?";
    this._recover("media error " + code);
};

// Full client-tier rebuild at resumeTime. Re-runs load() — which tears down the
// errored MediaSource and builds a fresh one (clearing MEDIA_ERR_DECODE), then
// re-inits the demuxer/muxer so a fresh warmup re-measures reorder depth for the
// *current* region of the file (the depth measured at t≈0 can be too shallow for
// a later, deeper B-pyramid GOP — the exact cause of the malformed segment).
// Keeps the client tier instead of dropping to the server transcoder.
ClientPlayer.prototype._hardReload = async function(resumeTime) {
    SP.log.warn("ClientPlayer", "Hard reload (media error) at " + resumeTime.toFixed(1) + "s");
    setStatus("Recovering…", "#ffd43b", true);
    // load() resets _recovering/_recoveryTimes; snapshot the sliding-window
    // count so repeated hard reloads still escalate to _giveUp (→ onFatal →
    // transcode) instead of looping forever.
    var savedTimes = this._recoveryTimes;
    await this.load(this._filepath, this.probeData, this.currentAudioTrack);
    this._recoveryTimes = savedTimes;
    this._recovering = true; // load() cleared it; _recover's .then() resets it
    // Resume at the failed position: setting currentTime fires the seek handler
    // → _restartPipeline seeks the demuxer to the nearest keyframe ≤ resumeTime.
    if (resumeTime > 0) {
        try { this.video.currentTime = resumeTime; } catch (e) {}
    }
    try { this.video.play().catch(function() {}); } catch (e) {}
};

// The audio tier gave up (codec stuck unconfigured / repeated submit or encode
// failures). Audio can't simply be *ignored*: the SourceBuffer's MIME declares
// an Opus track, and MSE's buffered range is the intersection of all tracks in
// it — an audio track with zero samples means nothing is ever playable
// (readyState 1, currentTime pinned at 0) no matter how good the video is. So
// rebuild the whole pipeline video-only: _audioDisabled is sticky (load() never
// clears it), so the rebuild skips the re-encoder and _buildMimeType drops the
// ",opus" half. Uses _hardReload directly, NOT _recover — an audio drop is not a
// stall recovery and must not consume the recovery budget.
ClientPlayer.prototype._dropAudio = function(err) {
    if (this._audioDisabled || !this.video) return;
    this._audioDisabled = true;
    SP.log.error("ClientPlayer", "Audio unavailable — falling back to video-only:",
        (err && err.message) || err);
    setStatus("Audio unavailable — video only", "#ffd43b");

    var self = this;
    var resumeTime = this.video.currentTime;
    // Reuse the recovery guard so the watchdog leaves the rebuild alone; clear it
    // (and re-seed progress tracking) once the video-only pipeline is back up.
    this._recovering = true;
    var done = function() {
        self._lastObservedTime = self.video ? self.video.currentTime : 0;
        self._lastProgressTs = Date.now();
        self._recovering = false;
    };
    this._hardReload(resumeTime).then(done, done);
};

ClientPlayer.prototype._giveUp = function(reason) {
    SP.log.error("ClientPlayer", "Recovery limit exceeded — giving up:", reason);
    this._stopWatchdog();
    this.running = false;
    if (typeof this.onFatal === "function") {
        this.onFatal("Client playback unrecoverable (" + (reason || "repeated stalls") + ")");
    } else {
        setStatus("Playback stalled", "#ff6b6b");
    }
};

ClientPlayer.prototype._setupSeekHandler = function() {
    var self = this;
    this._seekGeneration = 0;
    this._seekHandler = function() {
        var t = self.video.currentTime;

        // Fast path: the target is already demuxed, muxed and appended. Most
        // ±10/30 s skips and short scrubs land inside the CLIENT_BUFFER_BEHIND +
        // ahead window, and a rebuild would remove(0, Infinity) and wait for a
        // whole GOP to be demuxed again (meta-watch measured ~4.1 s vs ~265 ms
        // when the element just seeks). The pump keeps reading forward from the
        // buffered end, so nothing needs re-syncing. Not taken when the pump has
        // exited (EOF / restart in flight) or the MediaSource isn't appendable.
        if (self.running
                && !self._ended
                && self.mediaSource && self.mediaSource.readyState === "open"
                && self._bufferedRangeAt(t)) {
            SP.log.debug("ClientPlayer", "Seek to " + t.toFixed(2)
                + "s served from buffer — no pipeline restart");
            return;
        }

        // Coalesce the gesture before rebuilding. A scrub fires `seeking`
        // repeatedly, and the generation counter can only cancel stale restarts
        // AFTER each one has already wiped the buffer and destroyed the muxer.
        // Only the event path is debounced: _recover() and switchAudioTrack()
        // call _restartPipeline directly and await it.
        var wait = SP.config.CLIENT_SEEK_DEBOUNCE_MS || 0;
        if (self._seekDebounceTimer) clearTimeout(self._seekDebounceTimer);
        if (wait <= 0) {
            self._restartPipeline(t);
            return;
        }
        self._seekDebounceTimer = setTimeout(function() {
            self._seekDebounceTimer = null;
            var target = self.video ? self.video.currentTime : t;
            // A restart is self-provoking: clearing the SourceBuffer pulls data
            // out from under the playhead, so the element re-enters `seeking` at
            // the SAME position. Rebuilding again for a target already being
            // rebuilt only throws away the work in flight.
            if (self._restartInFlight && Math.abs(self._restartTarget - target) < 0.5) {
                SP.log.debug("ClientPlayer", "Seek to " + target.toFixed(2)
                    + "s already being rebuilt — skipping duplicate restart");
                return;
            }
            self._restartPipeline(target);
        }, wait);
    };
    this.video.addEventListener("seeking", this._seekHandler);

    // Buffer-escalation triggers on the <video> itself. A 'waiting' after
    // playback started is a real rebuffer (buffer ran dry on a slow link) — the
    // most common "network lag"; 'playing' means it recovered, so disarm.
    this._hasPlayed = false;
    this._playingHandler = function() {
        self._hasPlayed = true;
        self._disarmEscalation();
    };
    this._waitingHandler = function() {
        if (!self._hasPlayed || self.video.seeking || self._recovering || self._prebuffering) return;
        self._armEscalation();
    };
    this.video.addEventListener("playing", this._playingHandler);
    this.video.addEventListener("waiting", this._waitingHandler);
};

// Teardown + rebuild the decode/mux pipeline at the given resume time. Shared
// between seek (newAudioAbsIdx=null — keep current audio track) and track
// switch (newAudioAbsIdx=<new abs idx>).
//
// Because the output Opus codecpar is deterministic (always 48 kHz stereo),
// the muxer re-init produces a byte-identical init segment across both flows.
// MSE treats an identical init segment as a no-op, so the SourceBuffer stays.
// Seconds that must remain buffered past a seek target for the in-buffer fast
// path. Landing right at the live edge with no rebuild would stall visibly.
ClientPlayer.IN_BUFFER_SEEK_MARGIN_SEC = 1.5;

// The buffered range containing `t` with at least the margin still ahead, or null.
ClientPlayer.prototype._bufferedRangeAt = function(t) {
    var b = this.video ? this.video.buffered : null;
    if (!b) return null;
    var margin = ClientPlayer.IN_BUFFER_SEEK_MARGIN_SEC;
    for (var i = 0; i < b.length; i++) {
        if (t >= b.start(i) && t + margin <= b.end(i)) {
            return { start: b.start(i), end: b.end(i) };
        }
    }
    return null;
};

// Publishes _restartInFlight/_restartTarget for the seek handler's duplicate
// guard around the actual rebuild. Cleared only by the call that still owns the
// latest generation, so a superseded restart can't clear its successor's flag.
ClientPlayer.prototype._restartPipeline = async function(resumeTime, newAudioAbsIdx, statusText) {
    this._restartInFlight = true;
    this._restartTarget = resumeTime;
    var generation = this._seekGeneration + 1;
    try {
        return await this._rebuildPipeline(resumeTime, newAudioAbsIdx, statusText);
    } finally {
        if (generation === this._seekGeneration) this._restartInFlight = false;
    }
};

ClientPlayer.prototype._rebuildPipeline = async function(resumeTime, newAudioAbsIdx, statusText) {
    var generation = ++this._seekGeneration;
    this._demuxPtsSec = 0;

    // A restart re-establishes the stream from `resumeTime`, so any prior
    // legitimate-EOF state no longer applies (e.g. recovering after a spurious
    // EOF, or the user seeking backward from the end).
    this._ended = false;

    SP.log.debug("ClientPlayer", "Restarting pipeline at", resumeTime.toFixed(2) + "s",
        "(gen " + generation + ")");
    setStatus(statusText || "Seeking...", statusText ? "#ffd43b" : "#4dabf7", true);

    // 1. Stop the pump and abort any in-flight range requests.
    this.running = false;
    if (this.demuxer) this.demuxer.abortReads();
    if (this._pumpPromise) await this._pumpPromise.catch(function() {});

    if (generation !== this._seekGeneration) return;

    try {
        // 2. Clear the SourceBuffer.
        try {
            if (this.sourceBuffer.updating) this.sourceBuffer.abort();
        } catch (e) { /* abort may throw in wrong state */ }

        try {
            await waitForSBUpdate(this.sourceBuffer);
            this.sourceBuffer.remove(0, Infinity);
            await waitForSBUpdate(this.sourceBuffer);
        } catch (e) {
            SP.log.warn("ClientPlayer", "SourceBuffer clear error (non-fatal):", e);
        }

        if (generation !== this._seekGeneration) return;

        // 3. Optionally swap the active audio track on the demuxer side.
        if (typeof newAudioAbsIdx === "number" && newAudioAbsIdx >= 0
                && newAudioAbsIdx !== this._audioAbsIdx) {
            this._audioAbsIdx = newAudioAbsIdx;
            this.demuxer.setAudioStream(newAudioAbsIdx);
        }

        // 4. Seek demuxer to nearest keyframe ≤ target.
        await this.demuxer.seek(resumeTime);

        if (generation !== this._seekGeneration) return;

        // 4b. Peek the first batch of packets so we can derive the muxer's
        //     actual normalization base. AVSEEK_FLAG_BACKWARD lands on the
        //     keyframe ≤ resumeTime, so the first video PTS is typically
        //     earlier than resumeTime — and the first AAC frame can lie at a
        //     third position again. The muxer normalizes its first packet's
        //     DTS to 0, so we set timestampOffset to that base instead of
        //     resumeTime, keeping subtitle cues (which carry raw source PTS)
        //     aligned with the audio/video content at the same MSE position.
        var primerBatch = await this.demuxer.readPackets(4 * 1024 * 1024);
        var videoIdx = this.demuxer.videoStreamIndex;
        var audioIdx = this._audioAbsIdx;
        var minPts = Infinity;
        function firstPts(arr) { return (arr && arr.length > 0) ? arr[0].pts : Infinity; }
        if (primerBatch && primerBatch.packets) {
            var vFirst = firstPts(primerBatch.packets[videoIdx]);
            var aFirst = (audioIdx >= 0) ? firstPts(primerBatch.packets[audioIdx]) : Infinity;
            // Both are in their stream's native timebase (each track has its own
            // num/den). Convert to seconds via each track's time_base before
            // taking the min.
            var vStream = this.demuxer.streams[videoIdx];
            var aStream = (audioIdx >= 0) ? this.demuxer.streams[audioIdx] : null;
            var vFirstSec = (isFinite(vFirst) && vStream)
                ? vFirst * vStream.time_base_num / vStream.time_base_den : Infinity;
            var aFirstSec = (isFinite(aFirst) && aStream)
                ? aFirst * aStream.time_base_num / aStream.time_base_den : Infinity;
            minPts = Math.min(vFirstSec, aFirstSec);
        }
        // Fall back to resumeTime if the peek failed to yield any packets — the
        // pump will re-read on its first iteration.
        if (!isFinite(minPts)) minPts = resumeTime;

        // Set timestampOffset to the muxer's expected first-PTS base so MSE
        // position = source content position. Subtitle cues anchored to source
        // PTS now fire when the corresponding A/V content actually plays.
        try { this.sourceBuffer.timestampOffset = minPts; } catch (e) {}

        // 5. Reset audio re-encoder. Opus state is stateful; a half-filled
        //    frame from before the seek would corrupt output.
        if (this.audioReencoder) {
            await this.audioReencoder.reset();
        }

        // 6. Re-init muxer with fresh init segment.
        await this.muxer.destroy();
        this.muxer = new ClientMuxer(this.demuxer.libav);
        await this.muxer.init(await this._buildStreamInfos());

        if (generation !== this._seekGeneration) return;

        // 6b. Hand the peeked primer batch to the pump so it doesn't re-read
        //     (which would skip past these packets) — the pump consumes the
        //     primer on its first iteration before reading anew.
        this._primerBatch = primerBatch;

        // 7. Restart pump.
        this.running = true;
        this._pumpPromise = this._pumpLoop();
    } catch (err) {
        if (generation !== this._seekGeneration) return;
        SP.log.error("ClientPlayer", "Restart error:", err);
        setStatus("Seek error", "#ff6b6b");
        // Best-effort: try to keep playback alive by restarting the pump from
        // whatever state the demuxer is in. If this throws too, the watchdog
        // will pick up the silent-pump-death pattern next tick.
        this.running = true;
        this._pumpPromise = this._pumpLoop();
    }
};

// Returns true if the switch was applied, false if rejected (e.g. browser
// lacks a decoder for the target codec). The previous pipeline stays intact
// on rejection so the caller can revert its UI to match actual audio.
ClientPlayer.prototype.switchAudioTrack = async function(audioTrackIdx) {
    SP.log.debug("ClientPlayer", "Switching to audio track", audioTrackIdx);

    if (!this.demuxer || !this.probeData.audio || this.probeData.audio.length === 0) {
        return false;
    }

    var newAbsIdx = this.demuxer.getAudioStreamIndex(audioTrackIdx);
    if (newAbsIdx < 0) {
        SP.log.warn("ClientPlayer", "Audio track not found:", audioTrackIdx);
        return false;
    }

    // Swap decoder for the new input codec. Output stays Opus 48 kHz stereo so
    // the muxer's audio codecpar is unchanged and the re-init segment is
    // identical across switches. reconfigureInput verifies codec support
    // before tearing down the existing decoder, so an unsupported track leaves
    // the previous audio pipeline intact.
    var audioInfo = this.probeData.audio[audioTrackIdx];
    var extradata = await this.demuxer.getAudioExtradata(newAbsIdx);
    var audioStream = this.demuxer.streams[newAbsIdx];
    try {
        await this.audioReencoder.reconfigureInput(
            audioInfo.codec,
            audioInfo.sample_rate || 48000,
            audioInfo.channels || 2,
            extradata,
            { num: audioStream.time_base_num, den: audioStream.time_base_den }
        );
    } catch (err) {
        SP.log.error("ClientPlayer", "Audio track switch failed:", err.message || err);
        setStatus("Audio codec not supported: " + audioInfo.codec, "#ff6b6b");
        return false;
    }

    this.currentAudioTrack = audioTrackIdx;
    await this._restartPipeline(this.video.currentTime, newAbsIdx);
    return true;
};

// Subtitle proxies — real logic lives on `this.subtitles` (see
// ClientSubtitleCollector at the bottom of the file). These exist so
// callers (controls.js) don't need to reach through
// `clientPlayer.subtitles.X`.
ClientPlayer.prototype.loadSubtitleTrack = function(subTrackIndex) {
    return this.subtitles.show(subTrackIndex);
};
ClientPlayer.prototype.clearActiveSubtitle = function() {
    this.subtitles.clearActive();
};

// Build stream infos array for muxer initialization. Video comes from the
// demuxer; audio is a freshly-built Opus codecpar (WebCodecs does the encode,
// so libav never sees the audio encoding path).
ClientPlayer.prototype._buildStreamInfos = async function() {
    var streamInfos = [];
    var videoStream = this.demuxer.streams[this.demuxer.videoStreamIndex];
    var videoCodec = this.probeData && this.probeData.video && this.probeData.video.codec;
    if (videoStream) {
        streamInfos.push({
            inputIndex: videoStream.index,
            codecpar: videoStream.codecpar,
            time_base_num: videoStream.time_base_num,
            time_base_den: videoStream.time_base_den,
            codecName: videoCodec
        });
    }
    if (this._audioAbsIdx >= 0 && this.audioReencoder) {
        var opusCodecpar = await buildOpusCodecpar(this.demuxer.libav,
            this.audioReencoder.outputChannels, this.audioReencoder.outputSampleRate);
        streamInfos.push({
            inputIndex: this._audioAbsIdx,
            codecpar: opusCodecpar,
            time_base_num: 1,
            time_base_den: this.audioReencoder.outputSampleRate,
            codecName: "opus"
        });
    }
    return streamInfos;
};

ClientPlayer.prototype.cleanup = function() {
    this.running = false;
    this._stopWatchdog();
    this._recovering = false;
    this._ended = false;

    // Tear down buffer-escalation timers + overlay. _escalated / _aheadTarget are
    // deliberately NOT reset here so the big-buffer decision survives a
    // _hardReload; a genuinely new file gets a fresh ClientPlayer instance.
    this._prebuffering = false;
    if (this._stallEscalateTimer) { clearTimeout(this._stallEscalateTimer); this._stallEscalateTimer = null; }
    if (this._bufferMonitorTimer) { clearInterval(this._bufferMonitorTimer); this._bufferMonitorTimer = null; }
    this._pendingAppend = null;
    if (typeof hideBufferOverlay === "function") hideBufferOverlay();

    this.subtitles.reset();

    // Drop any subtitle <track> elements + disable lingering TextTracks on
    // the <video>. subtitles.reset() above already clears our managed track,
    // but this also sweeps stale <track> elements left by a server tier so an
    // old subtitle doesn't persist across file changes / tier-switches
    // (client → transcode fallback).
    this.video.querySelectorAll("track").forEach(function(t) { t.remove(); });
    for (var ti = 0; ti < this.video.textTracks.length; ti++) {
        this.video.textTracks[ti].mode = "disabled";
    }

    if (this._playingHandler) {
        this.video.removeEventListener("playing", this._playingHandler);
        this._playingHandler = null;
    }
    if (this._waitingHandler) {
        this.video.removeEventListener("waiting", this._waitingHandler);
        this._waitingHandler = null;
    }

    if (this._seekHandler) {
        this.video.removeEventListener("seeking", this._seekHandler);
        this._seekHandler = null;
    }
    if (this._seekDebounceTimer) {
        clearTimeout(this._seekDebounceTimer);
        this._seekDebounceTimer = null;
    }
    this._restartInFlight = false;

    if (this.audioReencoder) {
        this.audioReencoder.destroy();
        this.audioReencoder = null;
    }

    if (this.muxer) {
        this.muxer.destroy().catch(function() {});
        this.muxer = null;
    }

    if (this.demuxer) {
        this.demuxer.destroy().catch(function() {});
        this.demuxer = null;
    }

    if (this.mediaSource && this.mediaSource.readyState === "open") {
        try { this.mediaSource.endOfStream(); } catch (e) {}
    }
    this.mediaSource = null;
    this.sourceBuffer = null;

    this.currentAudioTrack = 0;
    this._audioAbsIdx = -1;
};


// ===========================================================================
// ClientSubtitleCollector — piggyback subtitle handling for client mode.
//
// During normal playback the pump loop forwards every demuxed packet batch
// here via `collect(packets)`. We accumulate subtitle packets per stream and,
// when the user has an active subtitle selected, rebuild cues every 5 batches
// and reconcile them into a single persistent TextTrack (PersistentSubtitleTrack)
// — cues are added incrementally and the track is never removed, so subtitles
// never blink out between refreshes. This avoids any server round-trip for
// embedded subs in client mode.
// ===========================================================================
function ClientSubtitleCollector(player) {
    this.player = player;
    this._packets = {};        // absStreamIdx -> Packet[]
    this._streamIndices = [];  // absolute indices of subtitle streams
    this._activeTrack = -1;    // probe-level subtitle index (0,1,2...) or -1 = off
    this._activeAbsIdx = -1;   // matching demuxer absolute stream index
    this._rendering = false;   // serialize async cue rebuilds (see _refreshActive)
    this._dirty = false;       // active-sub packets collected but not yet committed to cues
    this._refreshTimer = null; // pending coalesced refresh (see _scheduleRefresh)
    this._lastRefreshTs = 0;   // wall-clock of the last committed refresh
    // Single persistent TextTrack — cues are added incrementally so subtitles
    // never blink out between refreshes (see PersistentSubtitleTrack).
    this._track = new PersistentSubtitleTrack(player.video);
}

ClientSubtitleCollector.prototype.reset = function() {
    this._packets = {};
    this._streamIndices = [];
    this._activeTrack = -1;
    this._activeAbsIdx = -1;
    this._rendering = false;
    this._dirty = false;
    if (this._refreshTimer) { clearTimeout(this._refreshTimer); this._refreshTimer = null; }
    this._lastRefreshTs = 0;
    if (this._track) this._track.reset();
};

ClientSubtitleCollector.prototype.setStreamIndices = function(indices) {
    this._streamIndices = indices.slice();
};

ClientSubtitleCollector.prototype.getActiveTrack = function() {
    return this._activeTrack;
};

ClientSubtitleCollector.prototype.clearActive = function() {
    this._activeTrack = -1;
    this._activeAbsIdx = -1;
    this._dirty = false;
    if (this._refreshTimer) { clearTimeout(this._refreshTimer); this._refreshTimer = null; }
    if (this._track) this._track.hide();
};

// Append subtitle packets from one demuxer batch. If any of the new packets
// belong to the *active* subtitle stream, schedule a (coalesced) cue refresh.
//
// The cadence MUST be driven by packet arrival, not by a batch count: in MKV
// subtitle packets arrive in bursts (one 4 MB read can pull a dozen sub
// packets) separated by long dialogue-free stretches, and once the read-ahead
// buffer is full the pump sleeps and stops reading entirely. A "refresh every
// N batches" throttle (the old design) decouples committing cues from playback
// — a burst loads many cues' worth of packets but only ticks the counter once,
// so they sit uncommitted while the playhead marches past them and subtitles
// vanish until enough *later* batches finally trip the counter. _scheduleRefresh
// instead commits any pending packets within CLIENT_SUBTITLE_REFRESH_MS.
ClientSubtitleCollector.prototype.collect = function(packets) {
    var dominated = false;
    for (var i = 0; i < this._streamIndices.length; i++) {
        var subIdx = this._streamIndices[i];
        var batch = packets[subIdx];
        if (batch && batch.length > 0) {
            if (!this._packets[subIdx]) this._packets[subIdx] = [];
            for (var j = 0; j < batch.length; j++) {
                this._packets[subIdx].push(batch[j]);
            }
            if (subIdx === this._activeAbsIdx) dominated = true;
        }
    }
    if (dominated) {
        this._dirty = true;
        this._scheduleRefresh();
    }
};

// Commit pending subtitle packets to the track, coalescing bursts to at most
// one rebuild per CLIENT_SUBTITLE_REFRESH_MS. A trailing timer guarantees the
// last packets of a burst are committed even if no further batches arrive
// (e.g. the pump then sleeps on a full buffer). The post-build _dirty re-check
// catches packets collected while an async rebuild was in flight.
ClientSubtitleCollector.prototype._scheduleRefresh = function() {
    if (this._activeTrack < 0 || this._activeAbsIdx < 0) return;
    if (this._refreshTimer || this._rendering) return; // already queued / in flight
    var minGap = SP.config.CLIENT_SUBTITLE_REFRESH_MS || 1000;
    var wait = Math.max(0, minGap - (Date.now() - this._lastRefreshTs));
    var self = this;
    this._refreshTimer = setTimeout(function() {
        self._refreshTimer = null;
        self._lastRefreshTs = Date.now();
        self._dirty = false;
        self._refreshActive().then(function() {
            // More packets landed during the (async) rebuild — go again.
            if (self._dirty) self._scheduleRefresh();
        }, function() {});
    }, wait);
};

// Show the subtitle track at the given probe-level index. Resolves the
// absolute demuxer stream index, captures it for future collect() calls,
// and renders whatever packets have already been collected.
ClientSubtitleCollector.prototype.show = async function(subTrackIndex) {
    var demuxer = this.player.demuxer;
    var probeData = this.player.probeData;
    if (!demuxer) return;

    var subInfo = probeData.subtitles && probeData.subtitles[subTrackIndex];
    if (!subInfo) {
        SP.log.warn("ClientSubtitleCollector", "Subtitle track not found:", subTrackIndex);
        return;
    }

    // The probe carries each track's absolute container index. Prefer it: the
    // server drops image-based tracks (PGS/VobSub) from the list, so "the N-th
    // subtitle stream" in the demuxer can be a PGS track — whose binary payload
    // then painted garbage over the video when the user picked the text track.
    var absIndex = -1;
    if (typeof subInfo.stream_index === "number") {
        var st = demuxer.streams[subInfo.stream_index];
        if (st && st.codec_type === demuxer.libav.AVMEDIA_TYPE_SUBTITLE) absIndex = st.index;
    }
    // Older cached probes: walk the demuxer streams to find the N-th subtitle
    // stream (probe indices are dense within the subtitle list, demuxer indices
    // include video/audio streams interleaved).
    var subCount = 0;
    for (var i = 0; absIndex < 0 && i < demuxer.streams.length; i++) {
        var s = demuxer.streams[i];
        if (s.codec_type === demuxer.libav.AVMEDIA_TYPE_SUBTITLE) {
            if (subCount === subTrackIndex) { absIndex = s.index; break; }
            subCount++;
        }
    }

    if (absIndex < 0) {
        SP.log.warn("ClientSubtitleCollector", "Subtitle stream not found in demuxer");
        return;
    }

    this._activeTrack = subTrackIndex;
    this._activeAbsIdx = absIndex;
    this._dirty = false;
    this._lastRefreshTs = Date.now();

    var pkts = this._packets[absIndex] || [];
    SP.log.debug("ClientSubtitleCollector", "Showing track", subTrackIndex,
        "with", pkts.length, "packets collected so far");
    // replace=true: this is a fresh selection, so swap out any cues from a
    // previously-shown track rather than merging into them.
    await this._renderCues(absIndex, subInfo, pkts, true);
};

ClientSubtitleCollector.prototype._refreshActive = async function() {
    if (this._activeTrack < 0 || this._activeAbsIdx < 0) return;
    // Skip if a rebuild is already in flight — buildCuesFromPackets is async
    // (zlib inflate) and overlapping rebuilds could clear cues mid-add.
    if (this._rendering) return;
    var subInfo = this.player.probeData.subtitles[this._activeTrack];
    if (!subInfo) return;
    var pkts = this._packets[this._activeAbsIdx];
    if (!pkts || pkts.length === 0) return;
    await this._renderCues(this._activeAbsIdx, subInfo, pkts, false);
};

ClientSubtitleCollector.prototype._renderCues = async function(absIdx, subInfo, pkts, replace) {
    var stream = this.player.demuxer.streams[absIdx];
    var timeBase = 1;
    if (stream && stream.time_base_num && stream.time_base_den) {
        timeBase = stream.time_base_num / stream.time_base_den;
    }
    this._rendering = true;
    try {
        var cues = await buildCuesFromPackets(pkts, timeBase, subInfo.codec);
        // Guard against a track switch / file change that landed while we were
        // awaiting: only commit if this render still targets the active track.
        if (absIdx !== this._activeAbsIdx) return;
        var live = this._track.sync(cues, replace);
        // `built` is what this batch produced; `live` is the cue total on the
        // track. If the user reports missing lines, compare these against the
        // demuxer read progress in the surrounding log lines.
        SP.log.debug("ClientSubtitle", "cues synced track=" + this._activeTrack
            + " pkts=" + pkts.length + " built=" + cues.length + " live=" + live
            + " codec=" + subInfo.codec);
    } finally {
        this._rendering = false;
    }
};

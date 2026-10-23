/* Configuration and global state */

var SP = {
    // State
    state: {
        hls: null,
        currentPath: "",
        currentFile: null,
        currentResolution: "auto",
        actualResolution: null,
        subtitleProgressInterval: null,
        isPlayerMode: false,
        clientPlayer: null,
        probeCache: {},
        currentAudioIdx: 0,
        currentTranscodeBase: "",
        transcodedAudioTracks: [],
        transcodedSubtitleTracks: [],
        metricsLocalInterval: null,
        metricsServerInterval: null,
        playbackMode: localStorage.getItem('sp_playback_mode') || "auto",
        activePlaybackMode: null,
        probeData: null,
        // Monotonically incremented at the start of every playFileSetup. Tier
        // handlers and async callbacks capture this and bail out if it has
        // moved on, so a slow probe/manifest from a previously-clicked file
        // can't pollute the currently-loading one.
        loadToken: 0
    },

    // Configuration
    config: {
        MAX_BUFFER_LENGTH: parseInt(new URLSearchParams(window.location.search).get('buffer') || '300'),
        CLIENT_BUFFER_AHEAD: 30,
        CLIENT_BUFFER_BEHIND: 30,
        // Adaptive buffer escalation (see ClientPlayer._escalateBuffer). We start
        // optimistic (CLIENT_BUFFER_AHEAD) for a fast start, then on the first
        // *persistent* network stall switch — for the rest of the file — to a
        // large lead and hold playback paused until it's filled (best-effort:
        // whichever comes first of the target, the MSE quota ceiling, or EOF).
        CLIENT_BUFFER_AHEAD_ESCALATED: 300, // post-lag ahead target (s) — the "5 min" cushion
        CLIENT_ESCALATE_MIN_STALL_MS: 1500, // only escalate if a stall persists this long (debounce)
        // Client-mode self-healing (see ClientPlayer watchdog/_recover).
        CLIENT_STALL_RECOVER_MS: 12000,     // pump alive but wedged this long → force re-seek
        CLIENT_PUMP_DEAD_REFILL_AHEAD: 2,   // pump exited → recover once buffer-ahead drops below this (s)
        CLIENT_EOF_GUARD_SEC: 10,           // EOF farther than this from duration is treated as spurious
        CLIENT_RECOVER_WINDOW_MS: 30000,    // sliding window for recovery-rate escalation
        CLIENT_RECOVER_MAX: 4,              // recoveries allowed in window before falling back to transcode
        CLIENT_MAX_416_RETRIES: 6,          // consecutive in-range 416s tolerated before accepting real EOF
        CLIENT_SUBTITLE_REFRESH_MS: 1000,   // max lag between collecting a sub packet and committing its cue
        // Pipeline safety nets (see ClientMuxer._noteHeld / ClientPlayer._pumpLoop).
        CLIENT_MUX_PENDING_MAX_BYTES: 16 * 1024 * 1024, // muxer holding this much unparseable output → rebuild
        CLIENT_DEMUX_LEAD_MAX_SEC: 120,     // demuxer this far past read-ahead target with nothing reaching MSE → hold reads
        CLIENT_EOF_TAIL_MAX_SEC: 120,       // EOF with more than this unappended → rebuild instead of one giant flush
        CLIENT_BLOCK_SEND_BYTES: 2 * 1024 * 1024, // bytes handed to the libav worker per block read (0 = old view behaviour)
        CLIENT_FETCH_HEADERS_MS: 45000,     // range request with no response headers this long → retry
        CLIENT_FETCH_IDLE_MS: 10000,        // range body with no bytes this long → retry
        CLIENT_SEEK_DEBOUNCE_MS: 175,       // coalesce a scrub's 'seeking' events into one pipeline rebuild
        videoExtensions: [".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".m2ts"],
        subtitleExtensions: [".vtt", ".srt", ".ass", ".ssa"],
        PRESETS: ['ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow', 'slower', 'veryslow']
    },

    // DOM Elements (populated in app.js)
    elements: {}
};

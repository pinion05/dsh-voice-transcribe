/**
 * Voice Transcribe — client half.
 *
 * Three entries in the composer tool row (slot `conversation.input.right`):
 *
 * Speech recognition runs on whichever backend the Host is pointed at — the
 * bundled local Cohere Transcribe server, Whisper (faster-whisper, whisper.cpp,
 * vLLM, Ollama, speaches…), any OpenAI-compatible /v1/audio/transcriptions
 * endpoint, or a fully custom HTTP endpoint — always through this plugin's
 * same-origin host routes. The browser never sees API keys.
 *
 * 1. Manual mic button — click to record, click again (or stop) to finish,
 *    Escape to cancel. With autoSend (default) the recording is handed to the
 *    Host, which transcribes in the background and submits the transcript to
 *    the Session itself — the page may close right after the upload; ✕/Esc
 *    cancels until it is sent. With autoSend off, the transcript is inserted
 *    into the draft at the captured caret through InputActions.
 *
 * 2. Wake button — hands-free mode. While armed, the page keeps the microphone
 *    open and runs an energy VAD (adaptive noise floor). Speech onset starts a
 *    MediaRecorder and, after ~1.6 s, posts a 2.8 s rolling clip (16 kHz WAV
 *    from a PCM ring buffer) to this plugin's /voice-transcribe/wake bridge. The
 *    Host transcribes it with the configured wake model and, when the transcript
 *    carries the wake phrase ("hey deepseek" / "헤이 딥시크" and its common
 *    mishearings), recording is confirmed and
 *    finishes automatically on: trailing silence, 10 s of constant non-speech
 *    noise, or the 60 min cap. The transcript (wake phrase stripped) is then
 *    inserted into the draft AND submitted — a full voice round trip. While
 *    the addressed session is already running, the message is delivered as a
 *    Steer (injected into the running turn at the next step boundary) instead
 *    of queueing for the next turn, so speaking over the agent actually
 *    interrupts it.
 *
 * 3. Speak button — conversation TTS. Every finalized plain assistant message
 *    (the text between tool calls and thinking; never reasoning or tool noise)
 *    is read aloud server-first: the local edge-tts bridge synthesizes neural
 *    ko-KR-SunHiNeural mp3 (same-origin /voice-transcribe/tts proxy) in sentence
 *    batches — one synthesis spans many sentences and the next batch is
 *    prefetched while the current one plays, so sentences flow without the
 *    per-sentence fetch dead air — with the browser's built-in
 *    speechSynthesis (per-chunk) as fallback while the bridge is down. While the wake engine is recording, speech is held so the
 *    microphone never transcribes the agent's own voice. Duplicate transcripts
 *    inside 20 s are held, so a double-finished capture never double-sends.
 *
 * No downloads, no settings UI; backend, API key and models live in the
 * plugin's Host config (Settings → Plugins), never in the browser.
 */
window.__ModuleLoader__.load({
	id: "dsh-voice-transcribe",
	factory(require) {
		const React = require("react");
		const h = React.createElement;

		const NS = "voice-transcribe";
		const MAX_SECONDS = 3600; // 60 min. Browser Opus goes upstream untouched (~15 MB/h); the local server slices it for memory.
		const MIME_CANDIDATES = [
			"audio/webm;codecs=opus",
			"audio/webm",
			"audio/ogg;codecs=opus",
			"audio/mp4"
		];
		const WAKE_PREF_KEY = "voice-transcribe:wake";
		const TTS_PREF_KEY = "voice-transcribe:tts";

		/** Speech (TTS) tuning. */
		const TTS = {
			MAX_CHARS: 1600,     // per message; longer is truncated with a notice
			CHUNK_CHARS: 190,    // fallback utterance length (mobile speech engines cut long text)
			BATCH_FIRST_CHARS: 300, // first edge-tts batch — small, so speech starts fast
			BATCH_CHARS: 500,    // later edge-tts batches — one synthesis spans many sentences
			HANGUL_MIN: 0.2      // Hangul share of letters that selects a ko-KR voice
		};

		/**
		 * Text that SOUNDS like the wake phrase. When the TTS is reading text
		 * matching this out loud, any mic onset is the agent's own voice (an ASR
		 * transcribes the neural voice's "헤이 딥시크" perfectly) — echo, never the user.
		 */
		const WAKE_ECHO_RE = /(딥\s*[시씨스싀식씩칙찍직슉]\s*[크큐쿠킥킥킹]|deep\s*seek|dip\s*seek|딥\s*칙|딥\s*씩)/i;

		/** Wake engine tuning (ms / RMS units). */
		const WAKE = {
			RING_SECONDS: 3.4,        // rolling PCM history kept while listening
			CLIP_SECONDS: 2.8,        // length of the clip sent for wake verification
			WAKE_DELAY_MS: 1600,      // onset → wait this long so the phrase is fully in the ring
			WAKE_TIMEOUT_MS: 20000,   // give up on a wake verification response
			CANDIDATE_MAX_MS: 9000,   // unconfirmed candidate lifetime (no check in flight)
			PENDING_MAX_MS: 25000,    // candidate lifetime while a wake check is in flight
			SECOND_CHANCE_MS: 6000,   // near-miss → extra-sensitive window (Apple pattern)
			SECOND_CHANCE_SCORE: 0.12, // score at/above this counts as a near-miss
			COOLDOWN_MS: 1500,        // rejected candidate → next onset eligibility
			SILENCE_END_MS: 2000,     // trailing silence that ends a confirmed recording
			MIN_SPEECH_MS: 350,       // command speech required before silence may end it
			MIN_RECORD_MS: 1500,      // minimum recording length before silence-end
			COMMAND_GRACE_MS: 5000,   // confirmed but no command speech → abort quietly
			MAX_MS: 3600000,          // hard recording cap, 60 min (was referenced but never
			                          // defined — dead code since v2.2.0; 검수 A2 #8)
			STEADY_NOISE_MS: 10000,   // constant non-speech noise that ends the recording
			ABS_SPEECH: 0.018,        // absolute RMS floor for "speech"
			ABS_SILENCE: 0.011,       // absolute RMS floor for "quiet"
			NOISE_RATIO: 3.2          // speech if rms > max(ABS_SPEECH, floor * this)
		};

		const DICT = {
			ko: {
				record: "음성 입력 (Voice Transcribe) — 클릭하여 녹음",
				stop: "녹음 종료하고 전사 (Escape: 취소)",
				cancel: "취소 (Escape)",
				recording: "녹음 중",
				transcribing: "전사 중…",
				denied: "마이크 권한이 없습니다 — 브라우저 주소창에서 허용해 주세요",
				insecure: "HTTPS 필요 — 마이크는 HTTPS(또는 localhost)에서만 사용할 수 있습니다",
				noRecorder: "이 브라우저는 MediaRecorder를 지원하지 않습니다",
				failed: "전사 실패",
				empty: "인식된 음성이 없습니다",
				wakeEnable: "웨이크 대기 켜기 — \"헤이 딥시크\" 말하면 자동 녹음·전사·전송",
				wakeDisable: "웨이크 대기 끄기",
				wakeArming: "마이크 켜는 중…",
				wakeListening: "대기 중 — \"헤이 딥시크\"라고 부르세요",
				wakeSending: "전송 중…",
				wakeNoAudio: "이 브라우저는 오디오 처리(Web Audio)를 지원하지 않습니다",
				wakeNoCommand: "명령이 인식되지 않아 대기로 돌아갑니다",
				wakeRecording: "웨이크! 녹음 중",
				wakeRejected: "웨이크 아님 — 들은 말:",
				speakEnable: "응답 읽어주기 켜기 — 에이전트의 일반 메시지를 음성으로 읽어줌",
				speakDisable: "응답 읽어주기 끄기 — 현재 읽기도 즉시 정지",
				ttsTruncated: "…이하 생략",
				ttsCode: "…코드 부분 생략…",
				duplicateHeld: "같은 전사 중복 차단 — 한 번만 전송됨",
				voiceTag: "음성전사",
				steered: "스티어 전송 — 실행 중인 턴에 끼어듦",
				uploading: "업로드 중…",
				serverTranscribing: "전사 중 — 페이지를 나가도 됩니다",
				sent: "전송됨",
				cancelSend: "전송 취소 (Escape)",
				jobFailed: "전송 실패"
			},
			en: {
				record: "Voice input (Voice Transcribe) — click to record",
				stop: "Stop and transcribe (Escape: cancel)",
				cancel: "Cancel (Escape)",
				recording: "Recording",
				transcribing: "Transcribing…",
				denied: "Microphone permission denied — allow it in the browser bar",
				insecure: "HTTPS required — microphone needs HTTPS (or localhost)",
				noRecorder: "This browser does not support MediaRecorder",
				failed: "Transcription failed",
				empty: "No speech recognized",
				wakeEnable: "Arm wake word — say \"hey deepseek\" to record, transcribe and send",
				wakeDisable: "Disarm wake word",
				wakeArming: "Starting microphone…",
				wakeListening: "Listening — say \"hey deepseek\"",
				wakeSending: "Sending…",
				wakeNoAudio: "This browser does not support Web Audio processing",
				wakeNoCommand: "No command recognized — back to listening",
				wakeRecording: "WAKE! recording",
				wakeRejected: "Not the wake phrase — heard:",
				speakEnable: "Speak replies — read the agent's plain messages aloud",
				speakDisable: "Stop reading replies — also stops the current one",
				ttsTruncated: "… remainder skipped",
				ttsCode: "… code section skipped …",
				duplicateHeld: "Duplicate transcript held — sent only once",
				voiceTag: "voice-transcript",
				steered: "Steered — injected into the running turn",
				uploading: "Uploading…",
				serverTranscribing: "Transcribing on the Host — you may leave this page",
				sent: "Sent",
				cancelSend: "Cancel send (Escape)",
				jobFailed: "Send failed"
			}
		};

		// ------------------------------------------------------------------ utilities

		function fmtClock(totalSeconds) {
			const s = Math.max(0, Math.floor(totalSeconds));
			return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
		}

		function pickMime() {
			if (typeof MediaRecorder === "undefined") return "";
			for (const mime of MIME_CANDIDATES) {
				try {
					if (MediaRecorder.isTypeSupported(mime)) return mime;
				} catch {
					/* keep probing */
				}
			}
			return "";
		}

		function sleep(ms) {
			return new Promise((resolve) => setTimeout(resolve, ms));
		}

		/** Linear resample of a mono Float32 chunk to 16 kHz. */
		function resampleTo16k(input, inRate) {
			if (inRate === 16000) return input;
			const ratio = inRate / 16000;
			const outLen = Math.max(1, Math.floor(input.length / ratio));
			const out = new Float32Array(outLen);
			for (let i = 0; i < outLen; i++) {
				const pos = i * ratio;
				const i0 = Math.floor(pos);
				const frac = pos - i0;
				const a = input[i0] ?? 0;
				const b = input[i0 + 1] ?? a;
				out[i] = a + (b - a) * frac;
			}
			return out;
		}

		/** Fixed-capacity ring of mono 16 kHz samples. */
		function createRing(seconds) {
			const cap = Math.ceil(seconds * 16000);
			const buf = new Float32Array(cap);
			let w = 0;
			let filled = 0;
			return {
				write(chunk) {
					for (let i = 0; i < chunk.length; i++) {
						buf[w] = chunk[i];
						w = (w + 1) % cap;
						if (filled < cap) filled++;
					}
				},
				readLast(sec) {
					const n = Math.min(cap, filled, Math.ceil(sec * 16000));
					const out = new Float32Array(n);
					const start = (w - n + cap) % cap;
					for (let i = 0; i < n; i++) out[i] = buf[(start + i) % cap];
					return out;
				}
			};
		}

		/** 16-bit PCM mono 16 kHz WAV encoder. */
		function encodeWav16k(samples) {
			const bytes = 44 + samples.length * 2;
			const view = new DataView(new ArrayBuffer(bytes));
			const str = (off, s) => {
				for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
			};
			str(0, "RIFF");
			view.setUint32(4, bytes - 8, true);
			str(8, "WAVE");
			str(12, "fmt ");
			view.setUint32(16, 16, true);
			view.setUint16(20, 1, true); // PCM
			view.setUint16(22, 1, true); // mono
			view.setUint32(24, 16000, true);
			view.setUint32(28, 32000, true);
			view.setUint16(32, 2, true);
			view.setUint16(34, 16, true);
			str(36, "data");
			view.setUint32(40, samples.length * 2, true);
			for (let i = 0; i < samples.length; i++) {
				const s = Math.max(-1, Math.min(1, samples[i]));
				view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
			}
			return new Blob([view.buffer], { type: "audio/wav" });
		}

		// ------------------------------------------------------------------ speech (TTS)

		/**
		 * Module-level speech reader. Reads finalized assistant messages aloud,
		 * server-first: sentence batches are synthesized by the local edge-tts
		 * bridge (neural ko-KR-SunHiNeural through /voice-transcribe/tts) and played
		 * as an <audio> element, the next batch prefetched while the current
		 * one plays so batch boundaries leave no dead air; when the bridge is
		 * down the browser's built-in speechSynthesis speaks the message
		 * chunk by chunk instead. Hangul-dominant text picks
		 * the Korean voice, otherwise an English neural voice. While the wake
		 * engine is capturing, `hold()` stops and buffers speech so the
		 * microphone never transcribes the agent's own voice; `flush()` resumes
		 * with whatever arrived meanwhile.
		 */
		function createSpeechEngine() {
			const listeners = new Set();
			const synth = typeof speechSynthesis === "undefined" ? null : speechSynthesis;
			let enabled = true;
			let held = false;
			let pending = [];       // texts buffered while held
			let queue = [];         // { text, korean } chunks awaiting playback
			let pumping = false;
			let currentAudio = null;
			let currentText = "";   // text of the chunk now playing / being fetched
			let lastPlayed = { text: "", at: 0 }; // echo tail race guard
			let serverDownAt = 0;   // last bridge failure — retry it once a minute
			let voices = [];
			let koVoice = null;
			let primed = false;
			let generation = 0;     // bumped by stop()/hold() to drop late resolutions

			try {
				enabled = localStorage.getItem(TTS_PREF_KEY) !== "0";
			} catch {
				/* storage unavailable — default on */
			}

			const emit = () => {
				for (const fn of Array.from(listeners)) {
					try {
						fn();
					} catch {
						/* listener died */
					}
				}
			};

			const loadVoices = () => {
				if (!synth) return;
				try {
					voices = synth.getVoices() || [];
					koVoice = voices.find((v) => /^ko([-_]|$)/i.test(v.lang || "")) || null;
				} catch {
					/* voices unavailable */
				}
			};
			if (synth) {
				loadVoices();
				try {
					synth.addEventListener?.("voiceschanged", loadVoices);
				} catch {
					/* older engines */
				}
			}

			const HANGUL = /\p{Script=Hangul}/gu;
			const isKorean = (text) => {
				const letters = text.replace(/[^\p{L}\p{N}]/gu, "");
				if (!letters) return true; // no letters (digits/punct) — Korean default
				const hangul = letters.match(HANGUL)?.length ?? 0;
				return hangul / letters.length >= TTS.HANGUL_MIN;
			};

			/** Split cleaned text into sentence-bounded utterance chunks. */
			const chunkText = (text) => {
				const parts = String(text)
					.split(/(?<=[.!?다요죄음함임깨요네요지요하다!?。！？\n])\s+/)
					.flatMap((p) => (p.length > TTS.CHUNK_CHARS * 1.6 ? p.split(/(?<=[,;: —])\s+/) : [p]))
					.map((p) => p.trim())
					.filter(Boolean);
				const chunks = [];
				for (const part of parts) {
					if (part.length <= TTS.CHUNK_CHARS) {
						chunks.push(part);
						continue;
					}
					// Hard-split overlong pieces at word/space boundaries.
					let rest = part;
					while (rest.length > TTS.CHUNK_CHARS) {
						let cut = rest.lastIndexOf(" ", TTS.CHUNK_CHARS);
						if (cut < TTS.CHUNK_CHARS * 0.5) cut = TTS.CHUNK_CHARS;
						chunks.push(rest.slice(0, cut).trim());
						rest = rest.slice(cut);
					}
					if (rest.trim()) chunks.push(rest.trim());
				}
				return chunks.length ? chunks : [text];
			};

			/**
			 * Group sentence chunks into edge-tts synthesis batches: adjacent
			 * same-language chunks up to the size cap travel in ONE request, so
			 * a single mp3 spans many sentences (natural neural pauses between
			 * them, no fetch dead air) and the bridge round trip happens only
			 * at batch boundaries — hidden behind playback by the prefetch
			 * pipeline. The FIRST batch stays small so the first words reach
			 * the speaker quickly.
			 */
			const batchChunks = (chunks) => {
				const batches = [];
				for (const chunk of chunks) {
					const cap = batches.length === 0 ? TTS.BATCH_FIRST_CHARS : TTS.BATCH_CHARS;
					const last = batches[batches.length - 1];
					if (last && last.korean === chunk.korean && last.text.length + chunk.text.length + 1 <= cap) {
						last.text += `\n${chunk.text}`;
					} else {
						batches.push({ text: chunk.text, korean: chunk.korean });
					}
				}
				return batches;
			};

			/** Neural mp3 from the local edge-tts bridge; throws when down. */
			const fetchAudioUrl = async (text, korean) => {
				const response = await fetch("/voice-transcribe/tts", {
					method: "POST",
					headers: { "content-type": "application/json" },
					body: JSON.stringify({ text, voice: korean ? undefined : "en-US-AriaNeural" })
				});
				if (!response.ok) {
					const data = await response.json().catch(() => ({}));
					throw new Error(data.error || `HTTP ${response.status}`);
				}
				return URL.createObjectURL(await response.blob());
			};

			/** Play one object-URL audio; resolves on end/error/pause/timeout. */
			const playUrl = (url, gen) => new Promise((resolve) => {
				const audio = new Audio(url);
				currentAudio = audio;
				let done = false;
				let watchdog = 0;
				const settle = () => {
					if (done) return;
					done = true;
					clearTimeout(watchdog);
					if (currentAudio === audio) currentAudio = null;
					URL.revokeObjectURL(url);
					resolve();
				};
				audio.onended = settle;
				audio.onerror = settle;
				audio.onpause = () => {
					// A pause before natural end means stop()/hold() interrupted.
					if (gen !== generation || audio.ended) settle();
				};
				// Last-resort bound: an <audio> that never fires events must not
				// stall the queue (and let a second pump overlap it).
				const armWatchdog = () => {
					const seconds = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : 30;
					clearTimeout(watchdog);
					watchdog = setTimeout(settle, seconds * 1000 + 3000);
				};
				armWatchdog();
				audio.ondurationchange = armWatchdog;
				audio.play().catch(settle);
			});

			/** Fallback: browser speechSynthesis; resolves when done. */
			const speakSynth = (text, korean, gen) => new Promise((resolve) => {
				if (!synth) {
					resolve();
					return;
				}
				const utter = new SpeechSynthesisUtterance(text);
				if (korean && koVoice) utter.voice = koVoice;
				utter.lang = korean ? "ko-KR" : navigator.language || "en-US";
				let settled = false;
				const finish = () => {
					if (settled) return;
					settled = true;
					clearInterval(watch);
					resolve();
				};
				utter.onend = finish;
				utter.onerror = finish;
				synth.speak(utter);
				// Some engines never fire onend after cancel(); watch too — but
				// never resolve during the pending→speaking start grace, or the
				// pump would advance and overlap the still-queued utterance.
				const startedAt = Date.now();
				const watch = setInterval(() => {
					if (gen !== generation) {
						finish();
						return;
					}
					const starting = Date.now() - startedAt < 1500;
					const busy = synth.speaking === true || synth.pending === true;
					if (!busy && !starting) finish();
				}, 250);
			});

			const cancelPlayback = () => {
				generation++;
				if (currentAudio) {
					try {
						currentAudio.pause();
					} catch {
						/* best-effort */
					}
					currentAudio = null;
				}
				if (synth) {
					try {
						synth.cancel();
					} catch {
						/* best-effort */
					}
				}
			};

			/**
			 * Speak one queue item, exclusively. Two layers:
			 * 1. Web Lock — one chunk at a time across THIS browser's tabs.
			 * 2. Bridge speech lease — one chunk at a time across DEVICES
			 *    (desktop + iPhone both watching the same session would else
			 *    talk over each other); the loser drops the chunk silently.
			 * Returns false when someone else held the floor.
			 */
			const CLIENT_ID = (crypto.randomUUID?.() || `c${Date.now()}${Math.random()}`).replace(/-/g, "").slice(0, 16);

			const acquireLease = async () => {
				try {
					const response = await fetch("/voice-transcribe/tts-lease", {
						method: "POST",
						headers: { "content-type": "application/json" },
						// A lease must outlive one whole batch (~500 chars ≈ 80 s of
					// audio); the bridge clamps to its own max. Renewed per batch.
					body: JSON.stringify({ client: CLIENT_ID, ms: 120000 })
					});
					const data = await response.json().catch(() => ({}));
					if (data && data.granted === false) return false; // another device speaks
				} catch {
					/* lease endpoint unreachable — fail open */
				}
				return true;
			};

			/**
			 * Speak one message, exclusively. Batches are synthesized ahead:
			 * the next batch's mp3 is fetched WHILE the current one plays, so
			 * a batch boundary costs one cheap lease ping instead of a full
			 * edge-tts round trip — sentences flow without dead air. When the
			 * bridge is down, batches fall back to browser speechSynthesis,
			 * chunk by chunk. Returns false when another device holds the
			 * speech lease.
			 */
			const speakMessage = async (item, gen) => {
				const batches = item.parts;
				let index = 0;
				let inflight = null; // prefetch promise for the next batch's audio

				const startFetch = (batch) => {
					const promise = fetchAudioUrl(batch.text, batch.korean);
					// A prefetch rejected while the current batch is still
					// playing would stay unhandled until the next loop
					// iteration awaits it — attach a no-op handler NOW; later
					// awaiters still receive the rejection through the
					// original promise. (v2.5.3, 검수 A 재현: unhandled
					// rejection → 브라우저 콘솔 오류 / 노드 크래시.)
					promise.catch(() => {});
					return promise;
				};
				const discardInflight = () => {
					const pendingFetch = inflight;
					inflight = null;
					if (pendingFetch) pendingFetch.then((url) => URL.revokeObjectURL(url), () => {});
				};

				try {
					if (batches.length === 0) return true;
					while (index < batches.length && enabled && !held && gen === generation) {
						const batch = batches[index];
						// Fetch here when nothing is inflight: first try, or a
						// RETRY once the 60 s bridge backoff has elapsed — a
						// bridge that died mid-message is re-attempted on the
						// next batch instead of robot-voicing to the end.
						// (v2.5.3, 검수 A2: v2.4.4 대비 회귀 수정)
						if (!inflight && Date.now() - serverDownAt > 60000) {
							inflight = startFetch(batch);
						}
						let played = false;
						if (inflight) {
							try {
								const url = await inflight;
								inflight = null;
								if (gen !== generation || !enabled || held) {
									URL.revokeObjectURL(url);
									return true;
								}
								if (!(await acquireLease())) {
									URL.revokeObjectURL(url); // v2.5.3, 검수 A/B: leak path
									return false; // another device speaks
								}
								if (gen !== generation || !enabled || held) {
									URL.revokeObjectURL(url); // v2.5.3, 검수 A/B: leak path
									return true;
								}
								currentText = batch.text;
								// While this batch plays, synthesize the next one.
								if (batches[index + 1]) inflight = startFetch(batches[index + 1]);
								await playUrl(url, gen);
								lastPlayed = { text: batch.text, at: Date.now() };
								serverDownAt = 0;
								played = true;
							} catch (error) {
								inflight = null;
								serverDownAt = Date.now();
								console.warn("[voice-transcribe] edge-tts bridge unavailable, using browser speech", error);
							}
						}
						if (!played) {
							// Bridge down (or just failed): browser speech, per-chunk
							// (mobile engines cut long utterances).
							if (gen !== generation) return true;
							for (const chunk of chunkText(batch.text)) {
								if (gen !== generation || !enabled || held) return true;
								if (!(await acquireLease())) return false; // another device speaks
								currentText = chunk;
								await speakSynth(chunk, batch.korean, gen);
							}
							lastPlayed = { text: batch.text, at: Date.now() };
						}
						index++;
					}
					return true;
				} finally {
					discardInflight(); // a fetch nobody plays must not leak its blob
				}
			};

			/**
			 * One message at a time. Two layers:
			 * 1. Web Lock — one message at a time across THIS browser's tabs.
			 * 2. Bridge speech lease — renewed before every batch, one DEVICE
			 *    at a time (desktop + iPhone both watching the same session
			 *    would else talk over each other); the loser drops silently.
			 * Returns false when someone else held the floor.
			 */
			const speakExclusively = async (item, gen) => {
				if (typeof navigator !== "undefined" && navigator.locks?.request) {
					let result;
					try {
						result = await navigator.locks.request("voice-transcribe-tts", { ifAvailable: true }, async (lock) => {
							if (!lock) return "busy";
							// Propagate the lease-lost verdict: the pump's drop
							// guard (lastPlayed echo tail) must still run.
							// (v2.5.3, 검수 A BUG-3)
							return (await speakMessage(item, gen)) ? "spoke" : "lost";
						});
					} catch {
						result = "spoke"; // locks unavailable — play anyway
					}
					return result !== "busy" && result !== "lost";
				}
				return (await speakMessage(item, gen));
			};

			/** Sequential pump: one message at a time, ever. */
			const pump = async () => {
				if (pumping) return;
				pumping = true;
				emit();
				try {
					while (queue.length > 0 && enabled && !held) {
						const item = queue.shift();
						const gen = generation;
						const spoke = await speakExclusively(item, gen);
						currentText = "";
						if (!spoke) {
							// Another tab of this browser is reading this very
							// message right now — do not talk over it; drop it.
							lastPlayed = { text: item.text, at: Date.now() };
						}
					}
				} finally {
					pumping = false;
					emit();
				}
			};

			/**
			 * True while the agent's own voice could be in the microphone: the
			 * speech engine is playing (or just played) text that SOUNDS like the
			 * wake phrase. The ASR transcribes the neural ko-KR voice cleanly, so
			 * the agent reading "헤이 딥시크" aloud would wake itself and cut its
			 * own speech — those onsets are echo, not the user.
			 */
			/**
			 * Echo guard, onset-time (narrow): only what could PHYSICALLY be
			 * echoing into the mic right now — the chunk currently playing (or
			 * in its fetch gap) plus the 1.2 s tail of the last one. A message
			 * that merely mentions the wake phrase LATER must not lock the
			 * whole playback; the user may interrupt the rest of it.
			 */
			const echoSuspect = () => {
				const active = pumping || currentAudio !== null || Date.now() - lastPlayed.at < 1200;
				return active && (WAKE_ECHO_RE.test(currentText || "") || WAKE_ECHO_RE.test(lastPlayed.text || ""));
			};

			/**
			 * Echo guard, verdict-time (broad): by the time the wake verdict
			 * lands (~1.6 s after onset) the TTS may have advanced INTO a
			 * wake-sounding chunk — queued text counts as echo too then.
			 */
			const echoSuspectLate = () => {
				if (!echoSuspect()) {
					if (!(pumping || currentAudio !== null || Date.now() - lastPlayed.at < 1200)) return false;
				}
				return WAKE_ECHO_RE.test(currentText || "")
					|| WAKE_ECHO_RE.test(lastPlayed.text || "")
					|| queue.some((q) => WAKE_ECHO_RE.test(q.text || ""));
			};

			/** Prime iOS/Safari speechSynthesis: first speak() needs a gesture. */
			const prime = () => {
				if (primed || !synth) return;
				try {
					const utter = new SpeechSynthesisUtterance(" ");
					utter.volume = 0;
					synth.speak(utter);
					primed = true;
				} catch {
					/* priming is best-effort */
				}
			};

			const enqueue = (text) => {
				const chunks = chunkText(text).map((chunk) => ({ text: chunk, korean: isKorean(chunk) }));
				queue.push({ text, parts: batchChunks(chunks) });
				pump();
			};

			return {
				prime,
				/** Echo guard for the wake engine (self-wake suppression). */
				echoSuspect,
				/** Echo guard evaluated at wake-verdict time (queue-aware). */
				echoSuspectLate,
				/** Speak one finalized message (or buffer it while held). */
				speak(text) {
					if (!enabled || !text) return;
					if (held) {
						pending.push(text);
						return;
					}
					enqueue(text);
				},
				/** Drop current speech AND anything buffered while held — the
				 *  mic-ownership-loss path must not start reading held text
				 *  into the speaker while the new owner tab listens. */
				abandon() {
					pending = [];
					queue = [];
					cancelPlayback();
					emit();
				},
				/** Stop current speech and buffer incoming text until flush(). */
				hold() {
					held = true;
					queue = [];
					cancelPlayback();
					emit();
				},
				/** Resume after hold(): read whatever arrived meanwhile. */
				flush() {
					const backlog = pending;
					pending = [];
					held = false;
					emit();
					for (const text of backlog) enqueue(text);
				},
				stop() {
					queue = [];
					cancelPlayback();
					emit();
				},
				toggle() {
					enabled = !enabled;
					try {
						localStorage.setItem(TTS_PREF_KEY, enabled ? "1" : "0");
					} catch {
						/* storage unavailable */
					}
					if (enabled) prime();
					else this.stop();
					emit();
					return enabled;
				},
				isOn: () => enabled,
				/** Any speech audible right now (playing or in its tail)? */
				isAudible: () => pumping || currentAudio !== null || Date.now() - lastPlayed.at < 1200,
				isSpeaking: () => pumping || queue.length > 0 || (synth?.speaking ?? false) || currentAudio !== null,
				subscribe(fn) {
					listeners.add(fn);
					return () => listeners.delete(fn);
				}
			};
		}

		/**
		 * Markdown → speakable plain text. Code fences become one spoken
		 * placeholder; links keep their label; decorations and URLs vanish.
		 */
		function speechText(raw) {
			let text = String(raw || "");
			text = text.replace(/```[\s\S]*?(```|$)/g, ` ${t$("ttsCode")} `);
			text = text.replace(/`([^`]+)`/g, "$1");
			text = text.replace(/!\[[^\]]*\]\([^)]*\)/g, " ");
			text = text.replace(/\[([^\]]+)\]\([^)]*\)/g, "$1");
			text = text.replace(/https?:\/\/\S+/g, " ");
			text = text.replace(/^\s{0,3}#{1,6}\s+/gm, "");
			text = text.replace(/^\s{0,3}>\s?/gm, "");
			text = text.replace(/^\s*[-*+•]\s+/gm, "");
			text = text.replace(/^\s*\d+[.)]\s+/gm, "");
			text = text.replace(/\*\*?([^*]+)\*\*?/g, "$1");
			text = text.replace(/__?([^_]+)__?/g, "$1");
			text = text.replace(/~~([^~]+)~~/g, "$1");
			text = text.replace(/^\s*\|.*\|\s*$/gm, " "); // table rows — never spoken
			text = text.replace(/^\s*[-=]{3,}\s*$/gm, " ");
			text = text.replace(/[\p{Extended_Pictographic}\u200d\uFE0F]/gu, " ");
			text = text.replace(/[ \t]+/g, " ");
			text = text.replace(/\n{2,}/g, "\n").trim();
			if (!text) return "";
			if (text.length > TTS.MAX_CHARS) text = text.slice(0, TTS.MAX_CHARS).trimEnd() + ` ${t$("ttsTruncated")}`;
			return text;
		}

		// ------------------------------------------------------------------ wake verdict

		/**
		 * 서버가 판정한다: 호스트가 클립을 voice-transcribe-2.0-nano로 전사한 뒤
		 * 웨이크 문구(정규화 매칭 + "딥시크" 계열 오탈자)와 비교한다.
		 * 응답: { score, wake, elapsed, text } — score 1 = 문구 일치, 0.9 = 핵심어
		 * 오탈자 일치, 0.3 = 인사말/핵심어 절반만 들림(근접 실패), 0 = 무관.
		 * 여기서는 텍스트 매칭을 하지 않는다.
		 */
		function parseWakeVerdict(data) {
			const score = Number(data.score) || 0;
			return { score, wake: data.wake === true, text: typeof data.text === "string" ? data.text : "" };
		}

		/** Strip helper kept for transcripts arriving from the 2nd-check path. */
		function cleanTranscript(text) {
			return stripWakeLead(text);
		}

		/** Remove the leading greeting + wake-name tokens from a final transcript. */
		function stripWakeLead(text) {
			const words = String(text || "").trim().split(/\s+/).filter(Boolean);
			const wordNorm = (w) => w.toLowerCase().replace(/[^가-힣a-z0-9]/g, "");
			const isGreet = (w) => /(?:헤이|햇|핫|하이|해이|에이|야|어이|여보|저기|응|어|아|오케이|okay|ok|hey|hay|hi|yo)/i.test(wordNorm(w));
			const isFiller = (w) => /^(are|you|the|a|an|uh|um|i|my|그|니|네|이)[!.,?~]*$/i.test(w);
			const wordCore = (w) => /(?:deep|dip|dep|dead|did|chip|jip|딥|딮|집|칩|디).{0,3}(?:seek|seak|sick|sik|sake|chic|check|cheek|stick|zq|세이크|세익|시크|식|칙|씩|셉|샥|슉|스)/i.test(wordNorm(w));
			const isFragHead = (w) => /^(딥|딮|집|칩|deep|dip|dep|dead|did|chip|jip|depth|케이티브|이티브|헤이딥|에이딥)[.,!?]*$/i.test(wordNorm(w));
			const isFragTail = (w) => /^(세이크|세익|시크|씨크|스틱|칙|식|씩|seek|seak|sake|sick|sik|chic|chik|check|cheek|sheek|shik|stick|zik|zq|셉|샥|슉|스)[.,!?]*$/i.test(w);
			let i = 0;
			while (i < words.length && i < 3 && isGreet(words[i])) i++;
			let fillers = 0;
			while (i < words.length && fillers < 2 && isFiller(words[i])) {
				i++;
				fillers++;
			}
			// Locate the wake-name cluster within the next few words and cut
			// everything up to and including it — but only while the words
			// before it are still greetings/fillers; real content ("지금
			// 딥시크 쓰고 있어요") means it is not a wake lead at all.
			for (let j = i; j < Math.min(words.length, i + 3); j++) {
				const w = words[j];
				if (wordCore(w)) {
					i = j + 1;
					break;
				}
				if (isFragHead(w) && j + 1 < words.length && isFragTail(words[j + 1])) {
					i = j + 2;
					break;
				}
				if (!isGreet(w) && !isFiller(w)) break;
			}
			return words.slice(i).join(" ").trim();
		}

		// ------------------------------------------------------------------ wake engine

		/**
		 * Module-level always-on listener. Outlives React mounts and session
		 * switches; the component only mirrors its state and feeds it the
		 * current session's inputActions for insertion + submit.
		 */
		function createWakeEngine() {
			const listeners = new Set();
			let enabled = false;
			let pref = false;
			try {
				pref = localStorage.getItem(WAKE_PREF_KEY) === "1";
			} catch {
				/* storage unavailable */
			}

			// Cross-tab wake ownership: only ONE tab may hold the microphone.
			// When another tab arms its engine, ours stands down — its button
			// flips off honestly instead of ghost-capturing in the background
			// (the wake captures the user keeps seeing with an "off" icon).
			const WAKE_OWNER_KEY = "voice-transcribe:wake-owner";
			const ownerId = `${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36)}`;
			window.addEventListener("storage", (event) => {
				if (event.key !== WAKE_OWNER_KEY || event.newValue === null) return;
				if (event.newValue === ownerId || !enabled) return;
				enabled = false;
				backToListening(0);
				closeAudio();
				// Discard (not flush) any held agent speech: reading it aloud
				// here would pour the agent's voice into the mic of the tab
				// that just took ownership. (v2.5.3, 검수 A2 #6)
				speech.abandon();
				setState("off");
			});

			let state = "off"; // off | arming | listening | recording | transcribing | error
			let errorText = "";
			let errorUntil = 0;

			let audioCtx = null;
			let mediaStream = null;
			let processor = null;
			let sourceNode = null;
			let muteNode = null;
			let hopMs = 85;

			let ring = null;
			let recorder = null;
			let chunks = [];
			let mime = "";
			let recorderStartedAt = 0;
			let cancelled = false;

			let mode = "idle"; // idle | candidate | recording | finishing
			let manualActive = false;
			let noiseFloor = 0.008;
			let onsetAt = 0;
			let wakePending = false;
			let wakeAbort = null;
			let cooldownUntil = 0;
			let secondChanceUntil = 0;
			let lastSpeechAt = 0;
			let commandStarted = false;
			let wakeConfirmedAt = 0;
			let hist = []; // recent {t, rms} frames, oldest first

			let inputActions = null;
			/** Current composer session: { sessionId, running } — fed by the slot component. */
			let sessionContext = { sessionId: undefined, running: false };
			/** (sessionId, mode) => boolean — service-backed submit with an explicit delivery mode. */
			let modeSubmit = null;

			const emit = () => {
				for (const fn of Array.from(listeners)) {
					try {
						fn();
					} catch {
						/* listener died */
					}
				}
			};

			const setState = (next) => {
				if (state === next) return;
				const wasBusy = state === "recording" || state === "transcribing";
				const nowBusy = next === "recording" || next === "transcribing";
				state = next;
				// Keep the mic clean: stop (and mute) the agent's voice while it
				// could be transcribed, resume once listening is safe again.
				if (nowBusy && !wasBusy) speech.hold();
				else if (!nowBusy && wasBusy) speech.flush();
				emit();
			};

			const showError = (text, ms = 4000) => {
				errorText = text;
				errorUntil = Date.now() + ms;
				setState("error");
				setTimeout(() => {
					if (state === "error" && Date.now() >= errorUntil) {
						errorText = "";
						setState(enabled ? "listening" : "off");
					}
				}, ms + 30);
			};

			const thresholds = () => ({
				speech: Math.max(WAKE.ABS_SPEECH, noiseFloor * WAKE.NOISE_RATIO),
				silence: Math.max(WAKE.ABS_SILENCE, noiseFloor * 1.8)
			});

			// ---- audible cues (best-effort; the mic path itself stays muted)

			const playTone = (freq, start, dur, gainValue) => {
				try {
					if (!audioCtx || audioCtx.state !== "running") return;
					const osc = audioCtx.createOscillator();
					const gain = audioCtx.createGain();
					const t0 = audioCtx.currentTime + start;
					osc.type = "sine";
					osc.frequency.value = freq;
					gain.gain.setValueAtTime(0.0001, t0);
					gain.gain.linearRampToValueAtTime(gainValue, t0 + 0.02);
					gain.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
					osc.connect(gain);
					gain.connect(audioCtx.destination);
					osc.start(t0);
					osc.stop(t0 + dur + 0.05);
				} catch {
					/* beep is best-effort */
				}
			};
			/** Rising two-tone: "깨어났다" confirmation. */
			const wakeCue = () => {
				playTone(880, 0, 0.12, 0.16);
				playTone(1318, 0.13, 0.18, 0.16);
			};
			/** Short low tone: transcript sent (queued for the next turn). */
			const sentCue = () => {
				playTone(660, 0, 0.1, 0.1);
			};
			/** Rising two-tone, higher than the wake cue: steered mid-turn. */
			const steerCue = () => {
				playTone(1175, 0, 0.09, 0.12);
				playTone(1568, 0.1, 0.12, 0.12);
			};

			const stopRecorderDiscard = () => {
				cancelled = true;
				if (recorder && recorder.state !== "inactive") {
					try {
						recorder.stop();
					} catch {
						/* already stopped */
					}
				}
				recorder = null;
				chunks = [];
			};

			const backToListening = (coolMs = 0) => {
				mode = "idle";
				wakePending = false;
				if (wakeAbort) {
					try {
						wakeAbort.abort();
					} catch {
						/* already done */
					}
					wakeAbort = null;
				}
				stopRecorderDiscard();
				hist = [];
				if (coolMs) cooldownUntil = performance.now() + coolMs;
				if (enabled) setState("listening");
			};

			// ---- final delivery: transcribe → strip wake phrase → insert → submit

			/** Duplicate-send guard: identical transcripts inside this window are dropped.
			 * 20 s because CPU turbo transcription of a long utterance takes ~9 s —
			 * a re-fired duplicate lands just past shorter windows. */
			const DUPLICATE_WINDOW_MS = 20000;
			let lastDeliver = { text: "", at: 0 };

			const deliver = async (rawText) => {
				const text = stripWakeLead(rawText);
				if (!text || text.replace(/[^\p{L}\p{N}]/gu, "").length < 2) {
					backToListening(WAKE.COOLDOWN_MS);
					showError(`${t$("empty")}`, 2500);
					return;
				}
				// Wake transcripts are sent unreviewed — tag them so the agent
				// reads them leniently (ASR errors like 오타→제모 become obvious).
				const outgoing = `[${t$("voiceTag")}] ${text}`;
				// The same transcript twice in a few seconds is never intentional:
				// overlapping captures, double-finished recorders, or cue-triggered
				// re-confirmations all collapse into one delivery.
				const now = Date.now();
				const normalized = text.replace(/\s+/g, "").toLowerCase();
				if (normalized && normalized === lastDeliver.text && now - lastDeliver.at < DUPLICATE_WINDOW_MS) {
					lastDeliver.at = now; // extend the window against rapid triple-fires
					backToListening(WAKE.COOLDOWN_MS);
					showError(`${t$("duplicateHeld")}`, 2600);
					return;
				}
				const ia = inputActions;
				let inserted = false;
				if (ia && typeof ia.insertText === "function" && typeof ia.captureInsertion === "function") {
					for (let attempt = 0; attempt < 3 && !inserted; attempt++) {
						try {
							inserted = ia.insertText(outgoing, ia.captureInsertion());
						} catch {
							inserted = false;
						}
						if (!inserted) await sleep(140);
					}
				}
				if (!inserted) {
					backToListening(0);
					showError(`${t$("failed")}: insert refused`, 4000);
					return;
				}
				// Auto-send: the whole point of wake mode. ALWAYS submit as a
				// Steer — a closed-window steer is degraded by the AgentLoop
				// into the next waking queue item by design, so this interrupts
				// the running turn whenever one exists and queues otherwise.
				// (v2.5.2: gating on the React-prop `running` flag made every
				// wake send queue whenever that flag lagged or never arrived.)
				// The queue-only InputActions.submit() is the fallback when the
				// steer bridge itself is unavailable.
				let sent = false;
				let steered = false;
				if (typeof modeSubmit === "function") {
					try {
						steered = modeSubmit(sessionContext.sessionId, "steer");
					} catch (error) {
						console.warn("[voice-transcribe] steer submit failed", error);
						steered = false;
					}
					sent = steered;
				}
				if (!sent) {
					try {
						if (ia && typeof ia.submit === "function") {
							ia.submit();
							sent = true;
						}
					} catch (error) {
						console.warn("[voice-transcribe] submit failed", error);
					}
				}
				if (sent && steered) steerCue();
				else if (sent) sentCue(); // audible "sent" confirmation
				if (sent) lastDeliver = { text: normalized, at: Date.now() };
				if (!sent && ia && typeof ia.notify === "function") {
					try {
						ia.notify("info", `[voice-transcribe] ${text}`);
					} catch {
						/* notice is best-effort */
					}
				}
				backToListening(1200); // let the send/steer cue tail pass before re-arming
			};

			const finishRecording = () => {
				if (mode !== "recording") return;
				mode = "finishing";
				setState("transcribing");
				const capturedChunks = chunks;
				const blobType = mime || "audio/webm";
				const doTranscribe = async () => {
					try {
						if (capturedChunks.length === 0) {
							backToListening(WAKE.COOLDOWN_MS);
							return;
						}
						const response = await fetch("/voice-transcribe/transcribe", {
							method: "POST",
							headers: { "content-type": blobType },
							body: new Blob(capturedChunks, { type: blobType })
						});
						const data = await response.json().catch(() => ({}));
						if (!response.ok || typeof data.text !== "string") {
							throw new Error(data.error || `HTTP ${response.status}`);
						}
						// Another client already delivered this very utterance
						// (multi-device wake capture) — keep it to one send.
						if (data.dup === true) {
							backToListening(WAKE.COOLDOWN_MS);
							showError(`${t$("duplicateHeld")}`, 2600);
							return;
						}
						await deliver(data.text);
					} catch (error) {
						backToListening(WAKE.COOLDOWN_MS);
						showError(`${t$("failed")}: ${String(error?.message ?? error)}`, 4500);
					}
				};
				if (recorder && recorder.state !== "inactive") {
					recorder.onstop = () => doTranscribe(); // rebind before stop fires
					recorder.stop();
				} else {
					doTranscribe();
				}
				recorder = null;
			};

			// ---- wake verification

			const sendWakeCheck = async () => {
				if (mode !== "candidate" || wakePending) return;
				wakePending = true;
				const clip = ring ? ring.readLast(WAKE.CLIP_SECONDS) : new Float32Array(0);
				const controller = new AbortController();
				wakeAbort = controller;
				const deadline = setTimeout(() => {
					try {
						controller.abort();
					} catch {
						/* noop */
					}
				}, WAKE.WAKE_TIMEOUT_MS);
				let verdict = null;
				try {
					const response = await fetch("/voice-transcribe/wake", {
						method: "POST",
						headers: { "content-type": "audio/wav" },
						body: encodeWav16k(clip),
						signal: controller.signal
					});
					const data = await response.json().catch(() => ({}));
					if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
					verdict = parseWakeVerdict(data);
				} catch (wakeError) {
					if (controller.signal.aborted) {
						// Timed out, or the candidate was torn down meanwhile. The
						// verdict is a cloud round trip (transcode-free WAV upload +
						// model inference) — a timeout means the backend is slow, a key
						// is missing, or a rate limit answered 429.
						clearTimeout(deadline);
						return;
					}
					verdict = null;
				}
				clearTimeout(deadline);
				wakePending = false;
				wakeAbort = null;
				if (mode !== "candidate" || cancelled) return;
				if (verdict && verdict.wake) {
					// Echo guard, second layer: a candidate that slipped in just
					// before the TTS started (or while it has since advanced
					// into a wake-sounding chunk) must not wake the agent.
					if (speech.isAudible() || speech.echoSuspectLate()) {
						backToListening(WAKE.COOLDOWN_MS);
						return;
					}
					mode = "recording";
					wakeConfirmedAt = performance.now();
					commandStarted = false; // the wake phrase itself is not a command
					hist = [];
					wakeCue(); // audible "I'm awake" confirmation
					setState("recording");
				} else {
					backToListening(WAKE.COOLDOWN_MS);
					// Second chance (Apple pattern): a near-miss score is most often
					// a genuine attempt with a clipped phrase — arm a short
					// extra-sensitive window; the next onset re-verifies immediately.
					if (verdict && verdict.score >= WAKE.SECOND_CHANCE_SCORE) {
						cooldownUntil = 0;
						secondChanceUntil = performance.now() + WAKE.SECOND_CHANCE_MS;
					} else {
						secondChanceUntil = 0;
						if (verdict && verdict.text && String(verdict.text).trim()) {
							showError(`${t$("wakeRejected")} "${String(verdict.text).trim().slice(0, 40)}"`, 2800);
						}
					}
				}
			};

			// ---- per-frame audio processing

			const onFrame = (t, rms, hop) => {
				const { speech: speechThr, silence: silenceThr } = thresholds();
				// Adapt the noise floor only outside speech so continuous speech
				// cannot walk the threshold up and truncate itself.
				if (rms < speechThr) {
					if (rms < noiseFloor) noiseFloor = rms;
					else noiseFloor += (rms - noiseFloor) * 0.02;
					noiseFloor = Math.min(Math.max(noiseFloor, 0.0008), 0.2);
				}
				hist.push({ t, rms });
				const keep = Math.ceil(WAKE.STEADY_NOISE_MS / hop) + 8;
				if (hist.length > keep) hist.splice(0, hist.length - keep);

				const isSpeech = rms >= speechThr;
				if (isSpeech) lastSpeechAt = t;

				if (mode === "idle") {
					// Echo guard, strict: while ANY speech is audible the mic is
					// deaf to wake onsets — the agent's own voice can never wake
					// it, whatever the text. To interrupt a reading, click the
					// speaker (stop) first, then speak.
					const suppress = speech.isAudible();
					if (enabled && !manualActive && !suppress && isSpeech && t >= cooldownUntil) {
						// Speech onset: start capturing immediately; verify the phrase
						// from the ring a moment later — sooner during a second-chance
						// window (the user is repeating the phrase right now).
						const delay = t < secondChanceUntil ? Math.min(500, WAKE.WAKE_DELAY_MS) : WAKE.WAKE_DELAY_MS;
						mode = "candidate";
						onsetAt = t - (WAKE.WAKE_DELAY_MS - delay); // faster verification
						wakePending = false;
						cancelled = false;
						chunks = [];
						hist = [];
						startRecorder();
						emit();
					}
					return;
				}

				if (mode === "candidate") {
					// While a wake check is in flight the capture keeps running, so a
					// slow verdict (busy server) must NOT discard the candidate — the
					// response is still worth waiting for.
					if (!wakePending && t - onsetAt >= WAKE.WAKE_DELAY_MS) sendWakeCheck();
					else if (!wakePending && t - onsetAt > WAKE.CANDIDATE_MAX_MS) backToListening(WAKE.COOLDOWN_MS);
					else if (wakePending && t - onsetAt > WAKE.PENDING_MAX_MS) backToListening(WAKE.COOLDOWN_MS);
					return;
				}

				if (mode === "recording") {
					const total = t - recorderStartedAt;
					// Only speech that starts well after the confirmation counts as a
					// command — the wake phrase itself must not end the recording.
					if (isSpeech && t > wakeConfirmedAt + 400) commandStarted = true;
					if (total >= WAKE.MAX_MS) {
						finishRecording();
						return;
					}
					if (commandStarted && speechHistory(hop) >= WAKE.MIN_SPEECH_MS
						&& t - lastSpeechAt >= WAKE.SILENCE_END_MS
						&& total >= WAKE.MIN_RECORD_MS) {
						finishRecording();
						return;
					}
					if (!commandStarted && t - wakeConfirmedAt >= WAKE.COMMAND_GRACE_MS) {
						backToListening(WAKE.COOLDOWN_MS);
						return;
					}
					if (steadyNoiseDetected(hop, speechThr, silenceThr)) {
						finishRecording();
						return;
					}
				}
			};

			/** Speech milliseconds observed after wake confirmation. */
			const speechHistory = (hop) => {
				// commandStarted already implies post-confirm speech; approximate the
				// accumulated amount from the frame history since confirmation.
				let ms = 0;
				for (const f of hist) {
					if (f.t > wakeConfirmedAt && f.rms >= thresholds().speech) ms += hop;
				}
				return Math.max(ms, commandStarted ? WAKE.MIN_SPEECH_MS : 0);
			};

			/**
			 * True when the last STEADY_NOISE_MS contains no quiet frame and the
			 * envelope is flat (fan/hum/TV bed), i.e. "일정한 노이즈만" — speech
			 * modulation (high CV) never triggers it.
			 */
			const steadyNoiseDetected = (hop, speechThr, silenceThr) => {
				const span = WAKE.STEADY_NOISE_MS;
				const tNow = hist.length ? hist[hist.length - 1].t : 0;
				const frames = hist.filter((f) => f.t > tNow - span);
				const needed = Math.floor(span / hop) - 2;
				if (frames.length < needed) return false;
				let min = Infinity;
				let max = 0;
				let sum = 0;
				for (const f of frames) {
					if (f.rms < min) min = f.rms;
					if (f.rms > max) max = f.rms;
					sum += f.rms;
				}
				const mean = sum / frames.length;
				if (min <= silenceThr) return false; // it does get quiet sometimes → not steady
				if (mean < speechThr * 0.8) return false; // too quiet to be "noise blocking us"
				if (max > min * 2.4) return false; // modulating → probably speech
				return true;
			};

			const startRecorder = () => {
				try {
					mime = pickMime();
					recorder = new MediaRecorder(mediaStream, mime ? { mimeType: mime } : undefined);
					recorder.ondataavailable = (event) => {
						if (event.data && event.data.size > 0) chunks.push(event.data);
					};
					recorder.onstop = () => {
						if (cancelled) {
							recorder = null;
							chunks = [];
							return;
						}
						// natural stop without finishRecording (race guard): treat as finish
						if (mode === "recording") finishRecording();
					};
					try {
						recorder.start(250);
					} catch {
						recorder.start();
					}
					recorderStartedAt = performance.now();
				} catch (error) {
					console.warn("[voice-transcribe] recorder failed", error);
					backToListening(WAKE.COOLDOWN_MS);
					showError(`${t$("failed")}: recorder`, 3000);
				}
			};

			// ---- lifecycle

			const closeAudio = () => {
				if (processor) {
					try {
						processor.disconnect();
						processor.onaudioprocess = null;
					} catch {
						/* noop */
					}
					processor = null;
				}
				if (sourceNode) {
					try {
						sourceNode.disconnect();
					} catch {
						/* noop */
					}
					sourceNode = null;
				}
				if (muteNode) {
					try {
						muteNode.disconnect();
					} catch {
						/* noop */
					}
					muteNode = null;
				}
				if (audioCtx) {
					try {
						audioCtx.close();
					} catch {
						/* noop */
					}
					audioCtx = null;
				}
				if (mediaStream) {
					for (const track of mediaStream.getTracks()) track.stop();
					mediaStream = null;
				}
			};

			const enable = async () => {
				if (enabled || state === "arming") return;
				const AC = window.AudioContext || window.webkitAudioContext;
				if (typeof MediaRecorder === "undefined") {
					showError(t$("noRecorder"), 4000);
					return;
				}
				if (!window.isSecureContext || !navigator.mediaDevices) {
					showError(`${location.origin} ← ${t$("insecure")}`, 5000);
					return;
				}
				if (!AC || !AC.prototype.createScriptProcessor) {
					showError(t$("wakeNoAudio"), 4000);
					return;
				}
				setState("arming");
				try {
					mediaStream = await navigator.mediaDevices.getUserMedia({
						audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
					});
					audioCtx = new AC();
					if (audioCtx.state === "suspended") await audioCtx.resume().catch(() => undefined);
					sourceNode = audioCtx.createMediaStreamSource(mediaStream);
					processor = audioCtx.createScriptProcessor(4096, 1, 1);
					muteNode = audioCtx.createGain();
					muteNode.gain.value = 0;
					sourceNode.connect(processor);
					processor.connect(muteNode);
					muteNode.connect(audioCtx.destination);
					hopMs = (4096 / audioCtx.sampleRate) * 1000;
					ring = createRing(WAKE.RING_SECONDS);
					noiseFloor = 0.008;
					hist = [];
					processor.onaudioprocess = (event) => {
						if (!enabled || audioCtx?.state !== "running") return;
						const input = event.inputBuffer.getChannelData(0);
						let sum = 0;
						for (let i = 0; i < input.length; i++) sum += input[i] * input[i];
						const rms = Math.sqrt(sum / input.length);
						ring.write(resampleTo16k(input, audioCtx.sampleRate));
						onFrame(performance.now(), rms, hopMs);
					};
					enabled = true;
					try {
						localStorage.setItem(WAKE_PREF_KEY, "1");
					} catch {
						/* storage unavailable */
					}
					try {
						localStorage.setItem(WAKE_OWNER_KEY, ownerId); // evict other tabs
					} catch {
						/* storage unavailable */
					}
					// Dead microphone (unplug / OS revocation) → shut down cleanly.
					for (const track of mediaStream.getTracks()) {
						track.onended = () => {
							if (enabled) {
								enabled = false;
								backToListening(0);
								closeAudio();
								setState("off");
								showError(`${t$("failed")}: mic lost`, 4000);
							}
						};
					}
					mode = "idle";
					cooldownUntil = 0;
					setState("listening");
				} catch (error) {
					enabled = false;
					closeAudio();
					const name = error?.name || "";
					setState("off");
					showError(name === "NotAllowedError" || name === "SecurityError" ? t$("denied") : `${t$("failed")}: ${String(error?.message ?? error)}`, 4500);
				}
			};

			const disable = ({ keepPref = false } = {}) => {
				enabled = false;
				backToListening(0);
				closeAudio();
				try {
					// keepPref: the zombie-takeover path disarms the previous
					// instance's microphone without erasing the user's saved
					// preference (v2.5.3, 검수 A BUG-1 / A2 #4).
					if (!keepPref) localStorage.setItem(WAKE_PREF_KEY, "0");
					// Only the owner clears the marker; a non-owner tab must
					// not revoke the microphone another tab legitimately holds.
					if (localStorage.getItem(WAKE_OWNER_KEY) === ownerId) localStorage.removeItem(WAKE_OWNER_KEY);
				} catch {
					/* storage unavailable */
				}
				setState("off");
			};

			const toggle = () => {
				if (enabled) disable();
				else enable();
			};

			/** Resume the saved preference once the page has settled — OPT-IN.
			 * After the morning incident (an armed mic auto-resumed on page load
			 * and shipped private room talk), auto-resume is disabled unless the
			 * user explicitly sets voice-transcribe:wake-auto=1. */
			let autoTried = false;
			const maybeAutoResume = () => {
				let auto = false;
				try {
					auto = localStorage.getItem("voice-transcribe:wake-auto") === "1";
				} catch {
					/* storage unavailable */
				}
				if (!auto || autoTried || !pref || enabled) return;
				autoTried = true;
				setTimeout(() => {
					if (!enabled && pref) enable();
				}, 900);
			};

			// Escape cancels an active capture but keeps listening.
			document.addEventListener("keydown", (event) => {
				if (event.key !== "Escape" || !enabled) return;
				if (mode === "candidate" || mode === "recording") {
					event.preventDefault();
					event.stopPropagation();
					backToListening(600);
				}
			}, true);

			// Background tab: drop any capture, pause processing, resume on return.
			document.addEventListener("visibilitychange", () => {
				if (document.visibilityState === "hidden") {
					if (mode === "candidate" || mode === "recording") backToListening(0);
					if (audioCtx && audioCtx.state === "running") audioCtx.suspend().catch(() => undefined);
				} else if (enabled && audioCtx) {
					audioCtx.resume().catch(() => undefined);
				}
			});

			return {
				toggle,
				enable,
				disable,
				/** Stop the wake capture now and send what we have. */
				finishNow() {
					if (mode === "recording") finishRecording();
				},
				/** Drop the current capture and go back to listening. */
				cancelCapture() {
					if (mode === "candidate" || mode === "recording") backToListening(600);
				},
				maybeAutoResume,
				setInputActions(ia) {
					inputActions = ia;
				},
				/** Composer session facts: steer needs the id; running picks the mode. */
				setSessionContext(next) {
					sessionContext = {
						sessionId: next?.sessionId,
						running: next?.running === true
					};
				},
				/** Install the service-backed submit-with-mode (steer) bridge. */
				setModeSubmitter(fn) {
					modeSubmit = typeof fn === "function" ? fn : null;
				},
				setManualActive(active) {
					manualActive = active;
				},
				isOn: () => enabled,
				snapshot: () => ({ state, errorText, enabled }),
				recorderStartedAt: () => recorderStartedAt,
				subscribe(fn) {
					listeners.add(fn);
					return () => listeners.delete(fn);
				}
			};
		}

		// Lazily bound translate function (rebound once the locale service applies).
		let t$ = (key) => DICT.ko[key] ?? key;

		// One live engine per page: a hot module swap (or double inject) must
		// not leave the previous instance's microphone open in the background —
		// a zombie would keep capturing and sending speech while the NEW
		// button honestly shows "off". Take the previous instance down first.
		const previousInstance = window.__voiceTranscribe__;
		if (previousInstance) {
			try {
				previousInstance.disableWake();
			} catch {
				/* previous instance already dead */
			}
			try {
				previousInstance.stopSpeech();
			} catch {
				/* previous instance already dead */
			}
		}
		const speech = createSpeechEngine();
		const engine = createWakeEngine();

		/** Host default for the manual button (Settings → Plugins → autoSend), read once from /health. */
		let autoSend = true;
		fetch("/voice-transcribe/health")
			.then((response) => response.json())
			.then((data) => {
				if (typeof data.autoSend === "boolean") autoSend = data.autoSend;
			})
			.catch(() => { /* Host unreachable — keep the default */ });
		window.__voiceTranscribe__ = {
			disableWake: () => engine.disable({ keepPref: true }),
			stopSpeech: () => speech.stop()
		};

		// ------------------------------------------------------------------ icons

		function MicIcon() {
			return h("svg", {
				width: 16, height: 16, viewBox: "0 0 24 24", "aria-hidden": true,
				fill: "none", stroke: "currentColor", strokeWidth: 2,
				strokeLinecap: "round", strokeLinejoin: "round"
			},
			h("rect", { x: 9, y: 2.5, width: 6, height: 11, rx: 3, fill: "currentColor", stroke: "none" }),
			h("path", { d: "M5 11a7 7 0 0 0 14 0" }),
			h("path", { d: "M12 18v3.5" }),
			h("path", { d: "M8.5 21.5h7" }));
		}

		function StopIcon() {
			return h("svg", {
				width: 16, height: 16, viewBox: "0 0 24 24", "aria-hidden": true
			},
			h("rect", { x: 6.5, y: 6.5, width: 11, height: 11, rx: 2.5, fill: "currentColor" }));
		}

		function EarIcon({ muted }) {
			return h("svg", {
				width: 16, height: 16, viewBox: "0 0 24 24", "aria-hidden": true,
				fill: "none", stroke: "currentColor", strokeWidth: 2,
				strokeLinecap: "round", strokeLinejoin: "round"
			},
			h("path", { d: "M6 8.5a6 6 0 0 1 12 0c0 3.2-2.4 4.6-3.6 6.2-.9 1.2-.9 3.3-2.9 3.3-1.6 0-2.4-1.1-2.7-2.2" }),
			h("path", { d: "M9.6 9.9a2.6 2.6 0 0 1 5.1.6c0 1.2-.7 1.9-1.5 2.5" }),
			muted ? h("path", { d: "M4 4l16 16" }) : null);
		}

		function SpeakerIcon({ muted }) {
			return h("svg", {
				width: 16, height: 16, viewBox: "0 0 24 24", "aria-hidden": true,
				fill: "none", stroke: "currentColor", strokeWidth: 2,
				strokeLinecap: "round", strokeLinejoin: "round"
			},
			h("path", { d: "M11 5.5 6.5 9H3.8a.8.8 0 0 0-.8.8v4.4c0 .44.36.8.8.8h2.7L11 18.5z", fill: "currentColor", stroke: "none" }),
			!muted ? h("path", { d: "M14.5 9.2a4 4 0 0 1 0 5.6" }) : null,
			!muted ? h("path", { d: "M17 6.7a7.5 7.5 0 0 1 0 10.6" }) : null,
			muted ? h("path", { d: "M15 9.5l5 5m0-5l-5 5" }) : null);
		}

		function SlotStyles() {
			return h("style", null, `
.vt-btn{display:inline-flex;align-items:center;gap:6px;height:28px;padding:0 8px;
	border:none;border-radius:8px;background:transparent;cursor:pointer;
	color:var(--dsw-alias-label-secondary);white-space:nowrap}
.vt-btn:hover{background:var(--dsw-alias-bg-layer-2);color:var(--dsw-alias-label-primary)}
.vt-btn:disabled{opacity:.45;cursor:default}
.vt-btn:focus-visible{outline:2px solid var(--dsw-alias-brand-primary);outline-offset:1px}
.vt-dot{width:9px;height:9px;border-radius:50%;flex:none;
	background:var(--dsw-alias-state-error-primary);animation:vt-pulse 1.1s ease-in-out infinite}
.vt-wakedot{width:8px;height:8px;border-radius:50%;flex:none;
	background:var(--dsw-alias-state-success-primary,var(--dsw-alias-brand-primary));
	animation:vt-pulse 1.6s ease-in-out infinite}
@keyframes vt-pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.45;transform:scale(.8)}}
.vt-time{font:11px/1 var(--dsw-font-mono,ui-monospace,SFMono-Regular,Menlo,monospace);
	color:var(--dsw-alias-label-secondary);font-variant-numeric:tabular-nums}
.vt-spin{width:12px;height:12px;border-radius:50%;flex:none;
	border:2px solid var(--dsw-alias-border-l2);border-top-color:var(--dsw-alias-brand-primary);
	animation:vt-rotate .8s linear infinite}
@keyframes vt-rotate{to{transform:rotate(360deg)}}
.vt-err{color:var(--dsw-alias-state-error-primary)}
.vt-wakelabel{color:var(--dsw-alias-state-error-primary);font-weight:600}
.vt-why{max-width:min(52vw,340px);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
	font:11px/1 var(--dsw-font-mono,ui-monospace,SFMono-Regular,Menlo,monospace)}
`);
		}

		// ------------------------------------------------------------------ manual button

		function VoiceButton({ inputActions, sessionId }) {
			const [state, setState] = React.useState("idle"); // idle | starting | recording | uploading | transcribing | sent | error
			const [elapsed, setElapsed] = React.useState(0);
			const [errorText, setErrorText] = React.useState("");
			const [, forceTick] = React.useReducer((x) => x + 1, 0);
			const runtime = React.useRef({
				stream: null,
				recorder: null,
				chunks: [],
				mime: "",
				timer: 0,
				startedAt: 0,
				span: null,
				cancelled: false,
				fetchController: null,
				keyHandler: null,
				job: null,        // Host job id once handed off (autoSend)
				serverJob: false, // true while the Host, not this page, owns the transcription
				pollTimer: 0,
				jobKeyHandler: null
			});

			// Mirror wake-engine activity: idle mic is disabled while it records.
			React.useEffect(() => engine.subscribe(forceTick), [forceTick]);

			const releaseCapture = React.useCallback(() => {
				const rt = runtime.current;
				engine.setManualActive(false);
				if (rt.timer) {
					clearInterval(rt.timer);
					rt.timer = 0;
				}
				if (rt.recorder && rt.recorder.state !== "inactive") {
					try {
						rt.recorder.stop();
					} catch {
						/* already stopped */
					}
				}
				rt.recorder = null;
				if (rt.stream) {
					for (const track of rt.stream.getTracks()) track.stop();
					rt.stream = null;
				}
				if (rt.keyHandler) {
					document.removeEventListener("keydown", rt.keyHandler);
					rt.keyHandler = null;
				}
				if (rt.pollTimer) {
					clearTimeout(rt.pollTimer);
					rt.pollTimer = 0;
				}
				if (rt.jobKeyHandler) {
					document.removeEventListener("keydown", rt.jobKeyHandler);
					rt.jobKeyHandler = null;
				}
			}, []);

			React.useEffect(() => releaseCapture, [releaseCapture]);

			const fail = React.useCallback((message) => {
				releaseCapture();
				setState("error");
				setErrorText(message);
				setTimeout(() => {
					setState((current) => (current === "error" ? "idle" : current));
				}, 3500);
			}, [releaseCapture]);

			const cancel = React.useCallback(() => {
				const rt = runtime.current;
				rt.cancelled = true;
				if (rt.fetchController) rt.fetchController.abort();
				// A job already handed to the Host is cancelled server-side (nothing is sent then).
				const job = rt.job;
				rt.job = null;
				releaseCapture();
				setState("idle");
				setElapsed(0);
				if (job) fetch(`/voice-transcribe/job?id=${encodeURIComponent(job)}`, { method: "DELETE" }).catch(() => {});
			}, [releaseCapture]);

			/** Watch a Host job until it settles; the page may close meanwhile without losing the transcript. */
			const pollJob = React.useCallback((id) => {
				const rt = runtime.current;
				rt.jobKeyHandler = (event) => {
					if (event.key !== "Escape") return;
					event.preventDefault();
					event.stopPropagation();
					cancel();
				};
				document.addEventListener("keydown", rt.jobKeyHandler, true);
				const tick = async () => {
					try {
						const response = await fetch(`/voice-transcribe/job?id=${encodeURIComponent(id)}`);
						const data = await response.json().catch(() => ({}));
						if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
						if (data.state === "sent") {
							releaseCapture();
							setState("sent");
							setElapsed(0);
							setTimeout(() => setState((current) => (current === "sent" ? "idle" : current)), 2500);
							return;
						}
						if (data.state === "cancelled") {
							releaseCapture();
							setState("idle");
							setElapsed(0);
							return;
						}
						if (data.state === "failed") {
							fail(`${t$("jobFailed")}: ${data.error || "unknown"}`);
							return;
						}
						rt.pollTimer = setTimeout(tick, 2000);
					} catch (error) {
						fail(`${t$("jobFailed")}: ${String(error?.message ?? error)}`);
					}
				};
				tick();
			}, [cancel, releaseCapture, fail]);

			const transcribe = React.useCallback(async (blob) => {
				const rt = runtime.current;
				rt.fetchController = new AbortController();
				try {
					if (autoSend && sessionId) {
						// Hand-off: the Host transcribes and submits; only this upload needs the page open.
						rt.serverJob = true;
						setState("uploading");
						const response = await fetch(`/voice-transcribe/transcribe?send=1&session=${encodeURIComponent(sessionId)}`, {
							method: "POST",
							headers: { "content-type": blob.type || "audio/webm" },
							body: blob,
							signal: rt.fetchController.signal
						});
						const data = await response.json().catch(() => ({}));
						if (!response.ok || typeof data.id !== "string") {
							throw new Error(data.error || `HTTP ${response.status}`);
						}
						rt.job = data.id;
						setState("transcribing");
						pollJob(data.id);
						return;
					}
					rt.serverJob = false;
					const response = await fetch("/voice-transcribe/transcribe", {
						method: "POST",
						headers: { "content-type": blob.type || "audio/webm" },
						body: blob,
						signal: rt.fetchController.signal
					});
					const data = await response.json().catch(() => ({}));
					if (!response.ok || typeof data.text !== "string") {
						throw new Error(data.error || `HTTP ${response.status}`);
					}
					const text = data.text.trim();
					if (!text) {
						fail(`${t$("empty")}`);
						return;
					}
					let inserted = false;
					if (inputActions && typeof inputActions.insertText === "function") {
						const span = rt.span;
						if (span) inserted = inputActions.insertText(text, span);
						if (!inserted) {
							try {
								inserted = inputActions.insertText(text, inputActions.captureInsertion());
							} catch {
								inserted = false;
							}
						}
					} else {
						console.warn("[voice-transcribe] inputActions unavailable; transcript dropped", text);
					}
					if (!inserted) console.warn("[voice-transcribe] draft insertion refused; transcript dropped", text);
					setState("idle");
					setElapsed(0);
				} catch (error) {
					if (error?.name === "AbortError") return; // cancelled meanwhile
					fail(`${t$("failed")}: ${String(error?.message ?? error)}`);
				} finally {
					rt.fetchController = null;
				}
			}, [inputActions, sessionId, fail, pollJob]);

			const finish = React.useCallback(() => {
				const rt = runtime.current;
				if (rt.recorder && rt.recorder.state !== "inactive") {
					rt.recorder.stop(); // onstop assembles the blob and transcribes
					return;
				}
				// Recorder already gone (auto-stop race): flush what we have.
				const chunks = rt.chunks;
				const mime = rt.mime;
				releaseCapture();
				if (chunks.length === 0) {
					setState("idle");
					return;
				}
				setState("transcribing");
				transcribe(new Blob(chunks, { type: mime || "audio/webm" }));
			}, [releaseCapture, transcribe]);

			const start = React.useCallback(async () => {
				if (typeof MediaRecorder === "undefined") {
					fail(t$("noRecorder"));
					return;
				}
				const rt = runtime.current;
				rt.cancelled = false;
				rt.chunks = [];
				rt.span = null;
				setState("starting");
				try {
					if (inputActions && typeof inputActions.captureInsertion === "function") {
						try {
							rt.span = inputActions.captureInsertion();
						} catch {
							rt.span = null;
						}
					}
					if (!window.isSecureContext || !navigator.mediaDevices) {
						// Origin first: on mobile the reason is truncated from the tail,
						// so the offending address must lead the message to be visible.
						fail(`${location.origin} ← ${t$("insecure")}`);
						return;
					}
					const stream = await navigator.mediaDevices.getUserMedia({
						audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
					});
					if (rt.cancelled) {
						for (const track of stream.getTracks()) track.stop();
						setState("idle");
						return;
					}
					rt.stream = stream;
					const mime = pickMime();
					rt.mime = mime ? mime.split(";")[0] : "audio/webm";
					const recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
					rt.recorder = recorder;
					recorder.ondataavailable = (event) => {
						if (event.data && event.data.size > 0) rt.chunks.push(event.data);
					};
					recorder.onstop = () => {
						const chunks = rt.chunks;
						const blobType = rt.mime;
						releaseCapture();
						if (rt.cancelled) {
							setState("idle");
							setElapsed(0);
							return;
						}
						if (chunks.length === 0) {
							fail(t$("empty"));
							return;
						}
						setState("transcribing");
						transcribe(new Blob(chunks, { type: blobType }));
					};
					try {
						recorder.start(250);
					} catch {
						recorder.start(); // older Safari rejects timeslice; one final chunk still arrives before onstop
					}
					rt.startedAt = Date.now();
					engine.setManualActive(true);
					setElapsed(0);
					setState("recording");
					rt.timer = setInterval(() => {
						const seconds = (Date.now() - rt.startedAt) / 1000;
						setElapsed(seconds);
						if (seconds >= MAX_SECONDS) finish();
					}, 250);
					rt.keyHandler = (event) => {
						if (event.key === "Escape") {
							event.preventDefault();
							event.stopPropagation();
							cancel();
						}
					};
					document.addEventListener("keydown", rt.keyHandler, true);
				} catch (error) {
					if (rt.cancelled) {
						setState("idle");
						return;
					}
					const name = error?.name || "";
					fail(name === "NotAllowedError" || name === "SecurityError" ? t$("denied") : `${t$("failed")}: ${String(error?.message ?? error)}`);
				}
			}, [inputActions, fail, finish, cancel, releaseCapture, transcribe]);

			const hidePage = React.useCallback(() => {
				if (document.visibilityState === "hidden" && runtime.current.recorder) cancel();
			}, [cancel]);
			React.useEffect(() => {
				document.addEventListener("visibilitychange", hidePage);
				return () => document.removeEventListener("visibilitychange", hidePage);
			}, [hidePage]);

			const wakeBusy = engine.snapshot().state === "recording" || engine.snapshot().state === "transcribing";
			const busy = state === "starting" || state === "uploading" || state === "transcribing";
			if (state === "recording") {
				return h(React.Fragment, null,
					h("button", {
						className: "vt-btn", type: "button", onClick: finish,
						"aria-label": t$("stop"), title: t$("stop")
					},
					h("span", { className: "vt-dot", "aria-hidden": true }),
					h("span", { className: "vt-time" }, fmtClock(elapsed)),
					h(StopIcon)),
					h("button", {
						className: "vt-btn", type: "button", onClick: cancel,
						"aria-label": t$("cancel"), title: t$("cancel")
					}, "✕"));
			}
			if (state === "uploading" || state === "transcribing") {
				// Hand-off mode: after the upload the Host owns the job — say so, and offer a server-side cancel.
				const label = state === "uploading" ? t$("uploading")
					: runtime.current.serverJob ? t$("serverTranscribing") : t$("transcribing");
				return h(React.Fragment, null,
					h("span", {
						className: "vt-btn", style: { cursor: "default" },
						"aria-label": label, title: label
					},
					h("span", { className: "vt-spin", "aria-hidden": true }),
					h("span", { className: "vt-time" }, label)),
					h("button", {
						className: "vt-btn", type: "button", onClick: cancel,
						"aria-label": t$("cancelSend"), title: t$("cancelSend")
					}, "✕"));
			}
			if (state === "sent") {
				return h("span", {
					className: "vt-btn", style: { cursor: "default" },
					"aria-label": t$("sent"), title: t$("sent")
				}, h("span", { className: "vt-time" }, t$("sent")));
			}
			if (state === "error") {
				return h(React.Fragment, null,
					h("button", {
						className: "vt-btn", type: "button", onClick: start,
						"aria-label": `${t$("failed")} — ${errorText}`, title: `${t$("failed")} — ${errorText}`
					},
					h("span", { className: "vt-err", "aria-hidden": true }, "!"),
					h("span", { className: "vt-time vt-err" }, "다시 시도")),
					// Visible reason: mobile has no way to read title tooltips.
					h("span", { className: "vt-why vt-err", title: errorText }, errorText));
			}
			return h(React.Fragment, null,
				h("button", {
					className: "vt-btn", type: "button", disabled: busy || wakeBusy, onClick: start,
					"aria-label": t$("record"), title: t$("record")
				},
				h(MicIcon)));
		}

		// ------------------------------------------------------------------ wake button

		function WakeButton({ inputActions }) {
			const [, force] = React.useReducer((x) => x + 1, 0);
			const [elapsed, setElapsed] = React.useState(0);

			React.useEffect(() => engine.subscribe(force), [force]);
			React.useEffect(() => {
				engine.setInputActions(inputActions);
			}, [inputActions]);
			React.useEffect(() => {
				engine.maybeAutoResume();
			}, []);
			React.useEffect(() => {
				if (engine.snapshot().state !== "recording") {
					setElapsed(0);
					return undefined;
				}
				const timer = setInterval(() => {
					setElapsed((performance.now() - engine.recorderStartedAt()) / 1000);
				}, 250);
				return () => clearInterval(timer);
			}, [engine.snapshot().state]);

			const snap = engine.snapshot();
			const on = snap.enabled;

			if (snap.state === "error") {
				return h(React.Fragment, null,
					h("button", {
						className: "vt-btn", type: "button", onClick: engine.toggle,
						"aria-label": `${t$("wakeEnable")} — ${snap.errorText}`, title: `${t$("wakeEnable")} — ${snap.errorText}`
					},
					h("span", { className: "vt-err", "aria-hidden": true }, "!"),
					h("span", { className: "vt-why vt-err", title: snap.errorText }, snap.errorText)));
			}
			if (snap.state === "recording") {
				return h(React.Fragment, null,
					h("button", {
						className: "vt-btn", type: "button",
						onClick: () => engine.finishNow(),
						"aria-label": `${t$("wakeRecording")} — ${t$("stop")}`,
						title: `${t$("wakeRecording")} — ${t$("stop")}`
					},
					h("span", { className: "vt-dot", "aria-hidden": true }),
					h("span", { className: "vt-time vt-wakelabel" }, t$("wakeRecording")),
					h("span", { className: "vt-time" }, fmtClock(elapsed)),
					h(StopIcon)),
					h("button", {
						className: "vt-btn", type: "button", onClick: () => engine.cancelCapture(),
						"aria-label": t$("cancel"), title: t$("cancel")
					}, "✕"));
			}
			if (snap.state === "transcribing") {
				return h("span", {
					className: "vt-btn", style: { cursor: "default" },
					"aria-label": t$("wakeSending"), title: t$("wakeSending")
				},
				h("span", { className: "vt-spin", "aria-hidden": true }),
				h("span", { className: "vt-time" }, t$("wakeSending")));
			}
			if (snap.state === "arming") {
				return h("span", {
					className: "vt-btn", style: { cursor: "default" },
					"aria-label": t$("wakeArming"), title: t$("wakeArming")
				},
				h("span", { className: "vt-spin", "aria-hidden": true }),
				h("span", { className: "vt-time" }, t$("wakeArming")));
			}
			if (on) {
				return h("button", {
					className: "vt-btn", type: "button", onClick: engine.toggle,
					"aria-label": `${t$("wakeListening")} — ${t$("wakeDisable")}`,
					title: `${t$("wakeListening")} — ${t$("wakeDisable")}`
				},
				h("span", { className: "vt-wakedot", "aria-hidden": true }),
				h(EarIcon, { muted: false }));
			}
			return h("button", {
				className: "vt-btn", type: "button", onClick: engine.toggle,
				"aria-label": t$("wakeEnable"), title: t$("wakeEnable")
			},
			h(EarIcon, { muted: true }));
		}

		// ------------------------------------------------------------------ speak button + message watcher

		function SpeakButton() {
			const [, force] = React.useReducer((x) => x + 1, 0);
			React.useEffect(() => speech.subscribe(force), [force]);
			const on = speech.isOn();
			const speaking = on && speech.isSpeaking();
			const label = on ? t$("speakDisable") : t$("speakEnable");
			return h("button", {
				className: "vt-btn", type: "button",
				// Pure toggle: ON (even while speaking) → stop current AND stay
				// off; OFF → enable. No silent "skip this message only" mode.
				onClick: () => speech.toggle(),
				"aria-label": label, title: label
			},
			speaking ? h("span", { className: "vt-wakedot", "aria-hidden": true }) : null,
			h(SpeakerIcon, { muted: !on }));
		}

		/**
		 * Invisible controller: feeds the composer session facts to the wake
		 * engine (for Steer) and watches finalized assistant messages — every
		 * plain message between tool calls, never reasoning — into speech.
		 */
		function TtsController({ useConversation, useSession, sessionId }) {
			const running = useSession ? useSession((s) => !!(s && s.running)) : false;
			const nodes = useConversation ? useConversation((c) => {
				const chat = c && c.views ? c.views.get("chat") : undefined;
				const list = chat?.legacy?.nodes;
				return list ? list.filter((n) => n && n.kind === "assistant") : [];
			}) : [];

			const seen = React.useRef(null);
			const since = React.useRef(0);

			React.useEffect(() => {
				speech.stop(); // a session switch interrupts any reading
				seen.current = new Set();
				since.current = Date.now() - 4000; // history flood guard
				engine.setSessionContext({ sessionId, running: false });
				return () => engine.setSessionContext({ sessionId: undefined, running: false });
			}, [sessionId]);

			React.useEffect(() => {
				engine.setSessionContext({ sessionId, running });
			}, [sessionId, running]);

			React.useEffect(() => {
				if (!seen.current) return;
				for (const node of nodes) {
					const key = `${node.turn}/${node.step}/${node.seq}`;
					if (seen.current.has(key)) continue;
					seen.current.add(key);
					if (node.interrupted === true) continue; // aborted prefix
					if (!node.time || node.time < since.current) continue; // history
					const text = speechText(
						(node.blocks || [])
							.filter((b) => b && b.kind === "text")
							.map((b) => b.text || "")
							.join("\n\n")
					);
					if (text) speech.speak(text);
				}
			}, [nodes]);

			return null;
		}

		// ------------------------------------------------------------------ slot wiring

		return {
			inject: ["slots", "locale"],
			apply(ctx) {
				try {
					ctx.locale.register(NS, DICT);
					const bound = ctx.locale.bind(NS);
					if (typeof bound === "function") t$ = bound;
				} catch (error) {
					console.warn("[voice-transcribe] locale service unavailable; using Korean literals", error);
				}

				ctx.slots.inject("conversation.input.right", () => ctx.slots.register(
					{
						name: "conversation.input.right",
						id: "voice-transcribe",
						order: 5,
						label: "Voice input (Voice Transcribe)"
					},
					function VoiceTranscribeEntry(props) {
						return h(React.Fragment, null,
							h(SlotStyles),
							h(VoiceButton, { inputActions: props?.inputActions, sessionId: props?.sessionId }),
							h(WakeButton, { inputActions: props?.inputActions }),
							h(SpeakButton, null),
							h(TtsController, {
								useConversation: props?.useConversation,
								useSession: props?.useSession,
								sessionId: props?.sessionId
							}));
					}
				));

				// Steer bridge: InputActions.submit() is queue-only by contract, so
				// resolve the session's real input machine through the conversation
				// service and submit with an explicit delivery mode.
				try {
					if (typeof ctx.inject === "function") {
						ctx.inject(["sessions", "conversation"], (scope) => {
							scope.effect(() => {
								const sessions = scope.get("sessions");
								const conversation = scope.get("conversation");
								engine.setModeSubmitter((sessionId, mode) => {
									try {
										if (!sessionId || !sessions || !conversation) return false;
										const binding = sessions.binding(sessionId);
										if (!binding || !binding.ctx) return false;
										const input = conversation.input?.for(binding.ctx);
										if (!input || typeof input.submit !== "function") return false;
										// A submit machine mid adjudication/submitting
										// silently discards enter events — only submit
										// when the machine can take it, else fall
										// back to the queue-only path. (v2.5.3, A2 #5)
										const phase = input.snapshot?.phase;
										if (phase !== undefined && phase !== "plain" && phase !== "claimed") return false;
										input.submit(mode);
										return true;
									} catch (error) {
										console.warn("[voice-transcribe] mode submit unavailable", error);
										return false;
									}
								});
								return () => engine.setModeSubmitter(null);
							});
						});
					}
				} catch (error) {
					console.warn("[voice-transcribe] conversation inject failed; wake sends will queue", error);
				}
			}
		};
	},
});


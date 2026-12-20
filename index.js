/**
 * Voice Transcribe — host half.
 *
 * Serves same-origin, trust-fenced routes on the Harness web server:
 *
 *   POST /voice-transcribe/transcribe  raw audio body → { text, seconds, elapsed, dup }
 *          ?send=1&session=<id>        → 202 { id } at once; the Host finishes the job in the
 *                                       background and submits the transcript to the Session
 *                                       itself, so the page may close at any time.
 *   GET    /voice-transcribe/job?id=   → { id, state: queued|transcribing|sending|sent|failed|cancelled, text?, error? }
 *   DELETE /voice-transcribe/job?id=   → cancels a job that has not been sent yet
 *   POST /voice-transcribe/wake        short WAV clip → { score, wake, elapsed, text }
 *   POST /voice-transcribe/tts         {text, voice?, rate?} → audio/mpeg (edge-tts neural voice)
 *   POST /voice-transcribe/tts-lease   {client, ms} → lease verdict
 *   GET  /voice-transcribe/health      → backend + configuration + ffmpeg status (no network call)
 *
 * The speech engine is a pluggable BACKEND (Config.backend) — nothing here is
 * tied to one model or vendor:
 *
 *   cohere      Cohere Transcribe 2 API shape — the bundled local server (loopback,
 *               no key) or api.cohere.com (key).            POST /v2/audio/transcriptions
 *   openai      OpenAI-compatible transcriptions: OpenAI, vLLM (Whisper, Cohere
 *               Transcribe), Ollama, speaches, faster-whisper-server, NIM, LocalAI.
 *                                                            POST /v1/audio/transcriptions
 *   whisper-cpp the whisper.cpp server.                      POST /inference
 *   raw         raw audio body → {text}: the Local Wispr / pi-voice-board gateway.
 *                                                            POST /api/transcribe?lang=
 *   custom      any HTTP endpoint: path, field names, extra fields, headers, body
 *               mode (multipart or JSON+base64) and response path come from Config.
 *
 * The browser records WebM/Opus through MediaRecorder. Each backend declares the
 * container it wants (passthrough, or 16 kHz mono WAV/FLAC/MP3 via ffmpeg: pipe
 * in, pipe out, nothing on disk; seekable temp-file retry for containers that
 * need it). Wake clips arrive as 16 kHz WAV from the client's PCM ring buffer;
 * the wake phrase is matched here whatever the model. API keys never reach the
 * browser. TTS is independent of the speech engine and goes through the same
 * fence to the local edge-tts bridge.
 */
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import z from "@deepseek-ai/schemastery";

export const inject = ["webServer", "connection", "sessionController"];

export const Config = z.object({
	/** Speech backend: cohere (local server or Cohere cloud), openai (OpenAI/vLLM/Ollama/speaches…), whisper-cpp, raw (Local Wispr gateway), custom. */
	backend: z.union(["cohere", "openai", "whisper-cpp", "raw", "custom"]).default("cohere"),
	/** Base URL of the backend. Loopback needs no API key. */
	baseUrl: z.string().min(1).default("http://127.0.0.1:8815"),
	/** API key sent as Bearer. Empty → COHERE_API_KEY / OPENAI_API_KEY / CO_API_KEY from the Host environment. */
	apiKey: z.string().role("secret").default(""),
	/** Transcription model name, passed to backends that take one. */
	model: z.string().min(1).default("cohere-transcribe-2.0"),
	/** Model for wake-word verification clips (2.8 s; speed matters more than the last word). */
	wakeModel: z.string().min(1).default("cohere-transcribe-2.0-nano"),
	/** ISO-639-1 language hint for recordings ("auto" lets the backend detect). */
	language: z.string().min(1).default("ko"),
	/** Language hint for wake clips — pin it: auto-detection is unreliable under 4 s. */
	wakeLanguage: z.string().min(1).default("ko"),
	/** Cohere only: verbatim keeps fillers and repeats; clean drops them. */
	transcriptMode: z.union(["verbatim", "clean"]).default("verbatim"),
	/** Comma-separated phrases that confirm the wake word (matched after normalization). */
	wakePhrases: z.string().default("hey deepseek,헤이 딥시크"),
	/** Upload container. auto = what the backend takes (local cohere/raw: browser bytes untouched; others: WAV). */
	format: z.union(["auto", "passthrough", "wav", "flac", "mp3"]).default("auto"),
	/** ffmpeg executable used for transcoding. */
	ffmpegPath: z.string().min(1).default("ffmpeg"),
	/** Deadline for one transcription request, including transcode, upload and inference (a 60 min take takes ~5 min on CPU). */
	timeoutMs: z.natural().min(1000).default(1800000),
	/** Deadline for one wake-word verification request (short clip). */
	wakeTimeoutMs: z.natural().min(1000).default(15000),
	/** Maximum accepted recording body size (60 min of browser Opus ≈ 15 MB). */
	maxBodyBytes: z.natural().min(1024).default(64 * 1024 * 1024),
	/** Identical transcripts inside this window are flagged dup (multi-device wake capture). 0 disables. */
	duplicateWindowMs: z.natural().min(0).default(20000),
	/** Manual mic button: hand the recording to the Host and auto-send the transcript to the Session (page may close). */
	autoSend: z.boolean().default(true),
	/** How the auto-sent transcript enters the Session: queue starts a turn when idle (else queues); steer interrupts a running turn. */
	sendMode: z.union(["queue", "steer"]).default("queue"),
	/** Prefix in front of auto-sent transcripts so the agent reads them leniently (ASR errors). Empty for none. */
	sendPrefix: z.string().default("[음성전사] "),
	/** Base URL of the edge-tts neural TTS bridge (speech replies). */
	ttsEndpoint: z.string().min(1).default("http://127.0.0.1:8814"),
	/** Default neural voice for speech replies. */
	ttsVoice: z.string().min(1).default("ko-KR-SunHiNeural"),
	/** Deadline for one TTS synthesis request. */
	ttsTimeoutMs: z.natural().min(1000).default(20000),
	// ---- custom backend only ----
	/** custom: endpoint path under baseUrl (default /v1/audio/transcriptions). */
	path: z.string().default(""),
	/** custom: multipart file upload, or JSON with the audio as base64. */
	bodyMode: z.union(["multipart", "json-base64"]).default("multipart"),
	/** custom: multipart field name for the file. */
	fileField: z.string().default("file"),
	/** custom: JSON field name for the base64 audio (json-base64 mode). */
	audioField: z.string().default("audio"),
	/** custom: field name for the model; empty to omit. */
	modelField: z.string().default("model"),
	/** custom: field name for the language; empty to omit. */
	languageField: z.string().default("language"),
	/** custom: extra fields merged into the body, as a JSON object (e.g. {"response_format":"json"}). */
	extraFields: z.string().default("{}"),
	/** custom: extra request headers, as a JSON object (e.g. {"api-key":"…"}). */
	headers: z.string().default("{}"),
	/** custom: dot path to the transcript inside the JSON response (e.g. "text" or "result.transcript"). */
	responsePath: z.string().default("text")
}).description("Voice Transcribe configuration.");

/** Wake clips are tiny (≤ 3 s WAV); mirror the client's ring size. */
const WAKE_MAX_BODY_BYTES = 3 * 1024 * 1024;
/** Cloud APIs reject uploads above this size; a loopback server is ours and may take a 60 min WAV. */
const CLOUD_MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const LOCAL_MAX_UPLOAD_BYTES = 256 * 1024 * 1024;

/** ffmpeg output flags per container. */
const FORMAT_ARGS = {
	wav: ["-f", "wav", "pipe:1"],
	flac: ["-f", "flac", "pipe:1"],
	mp3: ["-b:a", "48k", "-f", "mp3", "pipe:1"]
};
const FORMAT_MIME = { wav: "audio/wav", flac: "audio/flac", mp3: "audio/mpeg" };
const FORMAT_EXT = { wav: "wav", flac: "flac", mp3: "mp3" };
/** Browser containers forwarded untouched: content-type → file extension. */
const PASSTHROUGH_EXT = [
	[/^audio\/webm/, "webm"], [/^video\/webm/, "webm"], [/^audio\/mp4/, "m4a"], [/^video\/mp4/, "mp4"],
	[/^audio\/ogg/, "ogg"], [/^application\/ogg/, "ogg"], [/^audio\/mpeg/, "mp3"], [/^audio\/flac|^audio\/x-flac/, "flac"]
];

/**
 * Backend catalogue — request shapes only; every backend shares the host's
 * job, wake, duplicate and auto-send machinery above it. `audio` decides the
 * container under format=auto; `fields` builds the non-file fields.
 */
const BACKENDS = {
	cohere: {
		label: "Cohere Transcribe 2 — bundled local server (loopback) or api.cohere.com",
		path: () => "/v2/audio/transcriptions",
		fields: ({ model, language, transcriptMode }) => ({ model, language, ...(transcriptMode === "clean" ? { transcript_mode: "clean" } : {}) }),
		audio: (ctx) => (ctx.loopback ? "passthrough" : "wav"),
		responsePath: () => "text"
	},
	openai: {
		label: "OpenAI-compatible /v1/audio/transcriptions — OpenAI, vLLM, Ollama, speaches, faster-whisper-server, NIM, LocalAI",
		path: () => "/v1/audio/transcriptions",
		fields: ({ model, language }) => ({ model, ...(language === "auto" ? {} : { language }), response_format: "json" }),
		audio: () => "wav", // the one container every implementation takes (Ollama asks for WAV)
		responsePath: () => "text"
	},
	"whisper-cpp": {
		label: "whisper.cpp server (/inference)",
		path: () => "/inference",
		fields: ({ language }) => ({ response_format: "json", ...(language === "auto" ? {} : { language }), temperature: "0.0" }),
		audio: () => "wav",
		responsePath: () => "text"
	},
	raw: {
		label: "raw audio body → {text} — Local Wispr / pi-voice-board gateway",
		path: ({ language }) => `/api/transcribe?lang=${encodeURIComponent(language)}`,
		rawBody: true,
		fields: () => ({}),
		audio: () => "passthrough",
		responsePath: () => "text"
	},
	custom: {
		label: "custom HTTP endpoint — path, fields, headers and response path from Config",
		path: ({ path }) => path || "/v1/audio/transcriptions",
		fields: null, // built from Config
		audio: ({ format }) => format,
		responsePath: () => null // from Config
	}
};

/**
 * Mis-heard cores of "deepseek", on normalized (space-free) text. The head/tail
 * split follows the original Whisper gateway's cluster regex, which was tuned on
 * 33 real wake clips: strong heads (딥/deep-type) take short tails, weak heads
 * (디/집/칩) only full tails, so "디스크" or "집에서 식사" never wake — while
 * recorded mishearings like 팁식, 딥슉, Deep Tech or Dipsik do.
 */
const WAKE_CORE_RE = /(?:딥|딮|팁|deep|dip|dep|chip|jip|dead|did)(?:seek|seak|sik|chic|chik|check|cheek|tech|sheek|shik|stick|zik|zq|시크|씨크|세이크|세익|스틱|섹|쇽|식|칙|씩|셉|샥|슉|스)|(?:디|집|칩)(?:시크|씨크|세이크|세익)/;
/** Head of the wake name followed by the first syllable/letter of its tail — a clipped attempt. */
const WAKE_PARTIAL_RE = /(딥|딮|팁|deep|dip|dep|chip|jip)(시|씨|식|s|c|z)/;

/** @returns {Promise<Buffer>} the request body, or null when it exceeds limit. */
function readBody(req, limit) {
	return new Promise((resolve, reject) => {
		const chunks = [];
		let size = 0;
		req.on("data", (chunk) => {
			size += chunk.length;
			if (size > limit) {
				resolve(null);
				req.removeAllListeners("data");
				req.removeAllListeners("end");
				req.resume();
				return;
			}
			chunks.push(chunk);
		});
		req.on("end", () => resolve(Buffer.concat(chunks)));
		req.on("error", reject);
	});
}

/** True when the bytes already are a RIFF/WAVE file — content-type headers are often generic. */
function isWav(buffer) {
	return buffer.length > 44 && buffer.toString("latin1", 0, 4) === "RIFF" && buffer.toString("latin1", 8, 12) === "WAVE";
}

/**
 * Locate the fmt/data chunks of a RIFF/WAVE file. ffmpeg writes a LIST chunk
 * before data and leaves sizes at 0xFFFFFFFF when streaming to a pipe, so the
 * duration is derived from the bytes after the data marker, not its size field.
 * @returns {{ byteRate: number, dataOffset: number } | null}
 */
function wavInfo(buffer) {
	if (!isWav(buffer)) return null;
	let offset = 12;
	let byteRate = 0;
	while (offset + 8 <= buffer.length) {
		const id = buffer.toString("latin1", offset, offset + 4);
		const size = buffer.readUInt32LE(offset + 4);
		const body = offset + 8;
		if (id === "fmt ") byteRate = buffer.readUInt32LE(body + 8); // after format(2) + channels(2) + sampleRate(4)
		else if (id === "data") return { byteRate, dataOffset: body };
		offset = body + size + (size & 1); // chunks are word-aligned
	}
	return null;
}

/** Duration of a RIFF/WAVE file in seconds (0 when the header is unusable). */
function wavSeconds(buffer) {
	const info = wavInfo(buffer);
	if (!info || info.byteRate <= 0 || buffer.length <= info.dataOffset) return 0;
	return (buffer.length - info.dataOffset) / info.byteRate;
}

/**
 * Classify a request body by its magic bytes for diagnostics: when ffmpeg
 * cannot open a recording, the Host log names what actually arrived.
 * @returns {string} container family, or "text(ascii)" when the bytes are printable.
 */
function sniffContainer(buffer) {
	const head = buffer.subarray(0, 12).toString("latin1");
	if (buffer.length >= 4 && buffer.readUInt32BE(0) === 0x1a45dfa3) return "webm/matroska";
	if (head.startsWith("OggS")) return "ogg";
	if (isWav(buffer)) return "wav";
	if (head.slice(4, 8) === "ftyp") return "mp4/m4a";
	if (head.startsWith("fLaC")) return "flac";
	if (head.startsWith("ID3") || (buffer.length > 2 && buffer[0] === 0xff && (buffer[1] & 0xe0) === 0xe0)) return "mp3";
	const sample = buffer.subarray(0, Math.min(512, buffer.length));
	if (sample.length) {
		let printable = 0;
		for (const byte of sample) {
			if (byte === 9 || byte === 10 || byte === 13 || (byte >= 32 && byte < 127)) printable++;
		}
		if (printable / sample.length > 0.95) {
			return `text(${sample.toString("latin1").trimStart().startsWith("{") ? "json?" : "ascii"})`;
		}
	}
	return "unknown";
}

/** Compact description of a body for logs: size, sniff, leading bytes. */
function describeBody(buffer) {
	return `${buffer.length} bytes, ${sniffContainer(buffer)}, head=${buffer.subarray(0, 24).toString("hex")}`;
}

/**
 * Socket error code behind a failure: fetch wraps connect errors in a cause
 * that may itself be an AggregateError of per-address attempts.
 */
function causeCode(error) {
	const seen = new Set();
	const visit = (value) => {
		if (!value || typeof value !== "object" || seen.has(value)) return undefined;
		seen.add(value);
		if (typeof value.code === "string") return value.code;
		return visit(value.cause) ?? (Array.isArray(value.errors) ? value.errors.map(visit).find(Boolean) : undefined);
	};
	return visit(error);
}

/** Read a dot path ("result.transcript") from a JSON payload; undefined when absent. */
function getPath(payload, path) {
	return String(path ?? "").split(".").filter(Boolean).reduce((node, key) => (node && typeof node === "object" ? node[key] : undefined), payload);
}

/** Parse a Config field that must hold a JSON object; throws a readable error otherwise. */
function parseJsonObject(text, label) {
	try {
		const value = JSON.parse(text || "{}");
		if (value && typeof value === "object" && !Array.isArray(value)) return value;
	} catch {
		/* fall through */
	}
	throw new Error(`${label} must be a JSON object`);
}

/** Lowercase, NFKC, letters/digits only — so "Hey, DeepSeek!" and "hey deepseek" compare equal. */
function normalizeText(text) {
	return String(text ?? "").normalize("NFKC").toLowerCase().replace(/[^가-힣a-z0-9]/g, "");
}

/**
 * Pipe audio through ffmpeg → 16 kHz mono in the requested container. Pipe
 * input cannot seek; a container that needs it (an MP4 with its index at the
 * end, some clipped streams) gets one retry from a seekable temp file.
 * @param {string} ffmpegPath - executable to spawn.
 * @param {Buffer} input - encoded audio bytes.
 * @param {"wav"|"flac"|"mp3"} format - output container.
 * @param {number} timeoutMs - hard deadline; the child is killed past it.
 * @returns {Promise<Buffer>} transcoded bytes.
 */
async function transcode(ffmpegPath, input, format, timeoutMs) {
	try {
		return await runFfmpeg(ffmpegPath, ["-i", "pipe:0"], input, format, timeoutMs, true);
	} catch (pipeError) {
		if (pipeError?.code === "ENOENT" || /timed out/.test(pipeError?.message)) throw pipeError;
		const dir = await mkdtemp(join(tmpdir(), "voice-transcribe-"));
		const file = join(dir, "recording.bin");
		try {
			await writeFile(file, input);
			return await runFfmpeg(ffmpegPath, ["-i", file], Buffer.alloc(0), format, timeoutMs, false);
		} catch (fileError) {
			const message = String(fileError?.message ?? fileError);
			const pipe = String(pipeError?.message ?? pipeError);
			throw new Error(message === pipe ? message : `${message} (pipe: ${pipe})`);
		} finally {
			rm(dir, { recursive: true, force: true }).catch(() => {});
		}
	}
}

/** One ffmpeg run; feeds `input` to stdin when `piped`, resolves with stdout. */
function runFfmpeg(ffmpegPath, inputArgs, input, format, timeoutMs, piped) {
	return new Promise((resolve, reject) => {
		const args = ["-hide_banner", "-loglevel", "error", ...inputArgs, "-vn", "-ac", "1", "-ar", "16000", ...FORMAT_ARGS[format]];
		const child = spawn(ffmpegPath, args, { stdio: ["pipe", "pipe", "pipe"] });
		const out = [];
		let stderr = "";
		const timer = setTimeout(() => {
			child.kill("SIGKILL");
			reject(new Error(`ffmpeg timed out after ${timeoutMs} ms`));
		}, timeoutMs);
		child.stdout.on("data", (chunk) => out.push(chunk));
		child.stderr.on("data", (chunk) => {
			if (stderr.length < 4096) stderr += chunk.toString();
		});
		// EPIPE when ffmpeg exits before the body is fully written; close reports the cause.
		child.stdin.on("error", () => {});
		child.on("error", (error) => {
			clearTimeout(timer);
			reject(error);
		});
		child.on("close", (code, signal) => {
			clearTimeout(timer);
			if (code === 0) {
				resolve(Buffer.concat(out));
				return;
			}
			const lastLine = stderr.trim().split("\n").pop().slice(0, 240);
			reject(new Error(`ffmpeg exited ${code ?? signal}${lastLine ? `: ${lastLine}` : ""}`));
		});
		child.stdin.end(piped ? input : Buffer.alloc(0));
	});
}

/**
 * Register the transcription provider routes for the lifetime of this plugin.
 * @param {import('@deepseek-ai/cordis').Context} ctx - host registry context.
 * @param {object} config - validated configuration.
 */
export function apply(ctx, config) {
	const base = config.baseUrl.replace(/\/+$/, "");
	new URL(`${base}/`); // Fail fast on malformed endpoints.
	const ttsBase = config.ttsEndpoint.replace(/\/+$/, "");
	new URL(`${ttsBase}/`);
	const backend = BACKENDS[config.backend] ?? BACKENDS.cohere;
	const isLoopback = ["127.0.0.1", "localhost", "::1", "[::1]", "0.0.0.0"].includes(new URL(base).hostname);
	const maxUploadBytes = isLoopback ? LOCAL_MAX_UPLOAD_BYTES : CLOUD_MAX_UPLOAD_BYTES;

	const apiKey = config.apiKey.trim()
		|| process.env[config.backend === "openai" ? "OPENAI_API_KEY" : "COHERE_API_KEY"]?.trim()
		|| process.env.CO_API_KEY?.trim()
		|| "";
	const keySource = config.apiKey.trim() ? "config" : apiKey ? "env" : isLoopback ? "local" : "missing";
	if (!apiKey && !isLoopback) {
		console.warn(`[voice-transcribe] no API key — set apiKey in the plugin config or export ${config.backend === "openai" ? "OPENAI_API_KEY" : "COHERE_API_KEY"} for the Host process`);
	}

	const webServer = ctx.get("webServer");
	const connection = ctx.get("connection");
	const sessionController = ctx.get("sessionController");
	const hostTimeZone = Intl.DateTimeFormat().resolvedOptions().timeZone;
	if (webServer === undefined) {
		console.error("[voice-transcribe] webServer service unavailable; routes not registered");
		return;
	}

	const rejectUntrusted = (req, res) => {
		const rejection = connection?.requestRejection?.(req);
		if (rejection === undefined) return false;
		res.statusCode = rejection;
		res.end();
		return true;
	};

	const sendJson = (res, status, payload) => {
		res.statusCode = status;
		res.setHeader("content-type", "application/json; charset=utf-8");
		res.setHeader("cache-control", "no-store");
		res.end(JSON.stringify(payload));
	};

	/** Tag an Error with the HTTP status our routes should answer with. */
	const httpError = (status, message) => Object.assign(new Error(message), { status });

	/** Container the backend wants for this upload, honouring an explicit `format`. */
	const resolveFormat = () => {
		if (config.format === "passthrough") return "passthrough";
		if (config.format !== "auto") return FORMAT_ARGS[config.format] ? config.format : "wav";
		const wanted = backend.audio({ loopback: isLoopback, format: "wav" });
		return wanted === "passthrough" ? "passthrough" : FORMAT_ARGS[wanted] ? wanted : "wav";
	};
	const format = resolveFormat();

	/**
	 * Build the backend request: URL, headers and body (FormData, JSON or raw bytes).
	 */
	const buildRequest = ({ buffer, mime, filename, model, language }) => {
		const ctxArgs = { model, language, transcriptMode: config.transcriptMode, path: config.path, loopback: isLoopback };
		const headers = {};
		if (apiKey) headers.authorization = `Bearer ${apiKey}`;
		const url = `${base}${backend.path(ctxArgs)}`;
		if (backend.rawBody) {
			return { url, headers: { ...headers, "content-type": mime }, body: buffer };
		}
		let fields;
		let fileField = "file";
		let extraHeaders = {};
		if (config.backend === "custom") {
			fields = {};
			if (config.modelField) fields[config.modelField] = model;
			if (config.languageField) fields[config.languageField] = language;
			Object.assign(fields, parseJsonObject(config.extraFields, "extraFields"));
			fileField = config.fileField || "file";
			extraHeaders = parseJsonObject(config.headers, "headers");
			if (config.bodyMode === "json-base64") {
				fields[config.audioField || "audio"] = buffer.toString("base64");
				return { url, headers: { ...headers, ...extraHeaders, "content-type": "application/json" }, body: JSON.stringify(fields) };
			}
		} else {
			fields = backend.fields(ctxArgs);
		}
		const form = new FormData();
		for (const [key, value] of Object.entries(fields)) {
			if (value === undefined || value === null || value === "") continue;
			form.append(key, String(value));
		}
		form.append(fileField, new Blob([buffer], { type: mime }), filename);
		return { url, headers: { ...headers, ...extraHeaders }, body: form };
	};

	/**
	 * One round trip to the configured backend.
	 * @returns {Promise<string>} the transcript.
	 */
	const transcribe = async ({ buffer, mime, filename, model, language, timeoutMs, signal }) => {
		if (!apiKey && !isLoopback) {
			throw httpError(500, "API key is not set — fill apiKey in the plugin config or export it for the Host process");
		}
		if (buffer.length === 0) throw httpError(400, "Empty audio");
		if (buffer.length > maxUploadBytes) {
			throw httpError(413, `Upload is ${buffer.length} bytes; this backend accepts at most ${Math.round(maxUploadBytes / 1048576)} MB — record shorter, or set format to passthrough/flac/mp3`);
		}
		let request;
		try {
			request = buildRequest({ buffer, mime, filename, model, language });
		} catch (error) {
			throw httpError(500, String(error?.message ?? error));
		}
		const deadline = AbortSignal.timeout(timeoutMs);
		const response = await fetch(request.url, {
			method: "POST",
			headers: request.headers,
			body: request.body,
			signal: signal ? AbortSignal.any([deadline, signal]) : deadline
		});
		const payload = await response.json().catch(() => undefined);
		if (!response.ok) {
			const detail = typeof payload?.message === "string" ? payload.message
				: typeof payload?.error === "string" ? payload.error
					: typeof payload?.error?.message === "string" ? payload.error.message : "";
			let hint = "";
			if (response.status === 401) hint = " — the backend rejected the API key";
			else if (response.status === 429) hint = " — backend rate limit; retry shortly or use a paid key";
			else if (response.status === 413) hint = " — file too large for the backend";
			console.error(`[voice-transcribe] ${config.backend} backend responded ${response.status}${detail ? `: ${detail}` : ""}`);
			throw httpError(502, `Transcription backend responded ${response.status}${detail ? `: ${detail}` : ""}${hint}`);
		}
		const text = getPath(payload, config.backend === "custom" ? config.responsePath : backend.responsePath());
		if (typeof text !== "string") {
			throw httpError(502, `Transcription backend returned no transcript at "${config.backend === "custom" ? config.responsePath : "text"}"`);
		}
		return text;
	};

	/** Shared failure mapping: key/network/ffmpeg problems become readable 5xx answers. */
	const reportError = (res, error, label, timeoutMs) => {
		if (error?.name === "TimeoutError" || error?.code === "ABORT_ERR") {
			sendJson(res, 504, { error: `${label}: transcription backend timed out after ${timeoutMs} ms` });
			return;
		}
		const cause = causeCode(error);
		if (cause === "ECONNREFUSED" || cause === "ENOTFOUND" || cause === "ECONNRESET" || cause === "EAI_AGAIN" || cause === "ECONNABORTED"
			|| (cause === undefined && /fetch failed/i.test(String(error?.message)))) {
			const hint = config.backend === "cohere" && isLoopback ? " — start it with: systemctl --user start cohere-transcribe"
				: config.backend === "raw" ? " — start the Whisper gateway (pi-voice-board)" : "";
			sendJson(res, 502, { error: `${label}: ${config.backend} backend unreachable at ${base}${cause ? ` (${cause})` : ""}${hint}` });
			return;
		}
		if (cause === "ENOENT") {
			sendJson(res, 502, {
				error: `${label}: ffmpeg not found at "${config.ffmpegPath}" — install it (apt install ffmpeg) or set ffmpegPath`
			});
			return;
		}
		console.error(`[voice-transcribe] ${label}: ${String(error?.message ?? error)}`);
		sendJson(res, Number(error?.status) || 502, { error: `${label}: ${String(error?.message ?? error)}` });
	};

	// ---- wake-word verdict: transcript matching, independent of the model.
	const phraseNorms = config.wakePhrases.split(",").map((phrase) => normalizeText(phrase)).filter(Boolean);
	/** Greeting at the very start of the clip — Korean greetings in the first words, Latin words standing alone. */
	const greeted = (text) => {
		const words = String(text ?? "").normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, " ").trim().split(/\s+/).slice(0, 3);
		const leading = words.join(" ");
		return /헤이|해이|하이|에이|어이|여보|저기|오케이|오키|햇|핫/.test(leading)
			|| words.slice(0, 2).some((word) => /^(hey|hay|hi|yo|ok|okay|hei|ey)$/.test(word));
	};

	const judgeWake = (text) => {
		const norm = normalizeText(text);
		if (!norm) return { wake: false, score: 0 };
		if (phraseNorms.some((phrase) => norm.includes(phrase))) return { wake: true, score: 1 };
		if (WAKE_CORE_RE.test(norm)) return { wake: true, score: 0.9 };
		if (greeted(text) || WAKE_PARTIAL_RE.test(norm)) return { wake: false, score: 0.3 };
		return { wake: false, score: 0 };
	};

	// ---- duplicate-transcript guard (multi-device wake capture): normalized text → last seen.
	const recent = new Map();
	const markDuplicate = (text) => {
		const norm = normalizeText(text);
		if (!norm) return false;
		const now = Date.now();
		for (const [seen, at] of recent) {
			if (now - at > config.duplicateWindowMs) recent.delete(seen);
		}
		const dup = config.duplicateWindowMs > 0 && recent.has(norm);
		recent.set(norm, now);
		return dup;
	};

	// ---- ffmpeg presence for /health, probed lazily and cached for a minute.
	let ffmpegProbe = { at: 0, value: undefined };
	const probeFfmpeg = () => {
		if (ffmpegProbe.value !== undefined && Date.now() - ffmpegProbe.at < 60000) return Promise.resolve(ffmpegProbe.value);
		return new Promise((resolve) => {
			const child = spawn(config.ffmpegPath, ["-version"], { stdio: ["ignore", "pipe", "ignore"] });
			let head = "";
			const timer = setTimeout(() => {
				child.kill("SIGKILL");
			}, 3000);
			child.stdout.on("data", (chunk) => {
				if (head.length < 200) head += chunk.toString();
			});
			child.on("error", () => {
				clearTimeout(timer);
				ffmpegProbe = { at: Date.now(), value: null };
				resolve(null);
			});
			child.on("close", (code) => {
				clearTimeout(timer);
				const value = code === 0 ? head.split("\n")[0].trim() : null;
				ffmpegProbe = { at: Date.now(), value };
				resolve(value);
			});
		});
	};

	/**
	 * Prepare a body for upload. passthrough: browser bytes untouched (backends
	 * whose server decodes any container) — a 60 min Opus take stays ~15 MB.
	 * Otherwise WAV passes through and the rest is transcoded.
	 */
	const prepareAudio = async (body, timeoutMs, contentType = "") => {
		if (format === "passthrough") {
			const type = contentType.split(";")[0].trim().toLowerCase() || "application/octet-stream";
			const ext = PASSTHROUGH_EXT.find(([re]) => re.test(type))?.[1] ?? "bin";
			return { buffer: body, format: "passthrough", mime: type, filename: `audio.${ext}` };
		}
		if (isWav(body)) return { buffer: body, format: "wav" };
		try {
			return { buffer: await transcode(config.ffmpegPath, body, format, timeoutMs), format };
		} catch (error) {
			console.error(`[voice-transcribe] undecodable recording: content-type="${contentType}" ${describeBody(body)} — ${String(error?.message ?? error)}`);
			throw error;
		}
	};

	// ---- background jobs: the Host finishes and sends, the page only watches.
	/** Put a transcript into the Session as a user message through the session controller. */
	const submitToSession = async (sessionId, text, signal) => {
		if (!sessionController) throw new Error("sessionController service unavailable — cannot auto-send");
		await sessionController.prompt({
			requestId: randomUUID(),
			sessionId,
			mode: config.sendMode,
			content: [{ type: "text", text: `${config.sendPrefix}${text}` }],
			...(hostTimeZone ? { clientTimeZone: hostTimeZone } : {})
		}, signal);
	};

	const jobs = new Map(); // id → job
	const publicJob = (job) => ({
		id: job.id,
		state: job.state,
		sessionId: job.sessionId,
		elapsedMs: Date.now() - job.createdAt,
		...(job.text ? { text: job.text } : {}),
		...(job.error ? { error: job.error } : {})
	});
	const pruneJobs = () => {
		const now = Date.now();
		for (const [id, job] of jobs) {
			if (job.settled && now - job.settledAt > 3600000) jobs.delete(id);
		}
	};

	/** Detached: outlives the HTTP request that queued it (and the browser tab). */
	const runJob = async (job, body, contentType) => {
		const started = Date.now();
		const cancelled = () => job.controller.signal.aborted;
		try {
			job.state = "transcribing";
			const prepared = await prepareAudio(body, config.timeoutMs, contentType);
			if (cancelled()) throw Object.assign(new Error("cancelled"), { cancelled: true });
			const text = await transcribe({
				buffer: prepared.buffer,
				mime: prepared.mime ?? FORMAT_MIME[prepared.format],
				filename: prepared.filename ?? `audio.${FORMAT_EXT[prepared.format]}`,
				model: config.model,
				language: config.language,
				timeoutMs: config.timeoutMs,
				signal: job.controller.signal
			});
			if (cancelled()) throw Object.assign(new Error("cancelled"), { cancelled: true });
			const transcript = text.trim();
			if (!transcript) throw new Error("No speech recognized");
			job.text = transcript;
			job.state = "sending";
			await submitToSession(job.sessionId, transcript, job.controller.signal);
			job.state = "sent";
			console.log(`[voice-transcribe] job ${job.id.slice(0, 8)} ${config.sendMode} → session in ${Date.now() - started} ms (${transcript.length} chars)`);
		} catch (error) {
			if (cancelled() || error?.cancelled) {
				job.state = "cancelled";
			} else {
				job.state = "failed";
				job.error = String(error?.message ?? error);
				console.error(`[voice-transcribe] job ${job.id.slice(0, 8)} failed: ${job.error}`);
			}
		} finally {
			job.settled = true;
			job.settledAt = Date.now();
			pruneJobs();
		}
	};

	ctx.effect(() => {
		const disposers = [
			webServer.register({
				kind: "exact",
				path: "/voice-transcribe/job",
				handler: async (req, res) => {
					if (rejectUntrusted(req, res)) return;
					const id = new URL(req.url ?? "/", "http://x").searchParams.get("id") ?? "";
					const job = jobs.get(id);
					if (!job) {
						sendJson(res, 404, { error: "Unknown job" });
						return;
					}
					if (req.method === "DELETE") {
						if (!job.settled) {
							job.controller.abort();
							job.state = "cancelled";
							job.settled = true;
							job.settledAt = Date.now();
						}
						sendJson(res, 200, publicJob(job));
						return;
					}
					if (req.method !== "GET") {
						sendJson(res, 405, { error: "GET or DELETE with ?id=<job id>" });
						return;
					}
					sendJson(res, 200, publicJob(job));
				}
			}),
			webServer.register({
				kind: "exact",
				path: "/voice-transcribe/transcribe",
				handler: async (req, res) => {
					if (rejectUntrusted(req, res)) return;
					if (req.method !== "POST") {
						sendJson(res, 405, { error: "POST audio bytes; anything else is not accepted" });
						return;
					}
					const started = Date.now();
					try {
						const body = await readBody(req, config.maxBodyBytes);
						if (body === null) {
							sendJson(res, 413, { error: `Recording exceeds ${config.maxBodyBytes} bytes` });
							return;
						}
						if (body.length === 0) {
							sendJson(res, 400, { error: "Empty recording" });
							return;
						}
						// Hand-off: answer as soon as the bytes are in; the Host transcribes and sends.
						const query = new URL(req.url ?? "/", "http://x").searchParams;
						if (query.get("send") === "1" && query.get("session")) {
							const job = {
								id: randomUUID(), sessionId: query.get("session"), state: "queued",
								createdAt: Date.now(), controller: new AbortController(), settled: false
							};
							jobs.set(job.id, job);
							sendJson(res, 202, { id: job.id, state: job.state, sessionId: job.sessionId });
							runJob(job, body, String(req.headers["content-type"] || "")); // not awaited on purpose
							return;
						}
						const prepared = await prepareAudio(body, config.timeoutMs, String(req.headers["content-type"] || ""));
						const text = await transcribe({
							buffer: prepared.buffer,
							mime: prepared.mime ?? FORMAT_MIME[prepared.format],
							filename: prepared.filename ?? `audio.${FORMAT_EXT[prepared.format]}`,
							model: config.model,
							language: config.language,
							timeoutMs: config.timeoutMs
						});
						sendJson(res, 200, {
							text,
							seconds: prepared.format === "wav" ? wavSeconds(prepared.buffer) : 0,
							elapsed: Date.now() - started,
							dup: markDuplicate(text)
						});
					} catch (error) {
						reportError(res, error, "Transcription failed", config.timeoutMs);
					}
				}
			}),
			webServer.register({
				kind: "exact",
				path: "/voice-transcribe/wake",
				handler: async (req, res) => {
					if (rejectUntrusted(req, res)) return;
					if (req.method !== "POST") {
						sendJson(res, 405, { error: "POST a short wake clip; anything else is not accepted" });
						return;
					}
					const started = Date.now();
					try {
						const body = await readBody(req, WAKE_MAX_BODY_BYTES);
						if (body === null) {
							sendJson(res, 413, { error: `Wake clip exceeds ${WAKE_MAX_BODY_BYTES} bytes` });
							return;
						}
						if (body.length === 0) {
							sendJson(res, 400, { error: "Empty wake clip" });
							return;
						}
						// The client's clip is 16 kHz mono WAV already; other sources are transcoded.
						const buffer = isWav(body) ? body : await transcode(config.ffmpegPath, body, "wav", config.wakeTimeoutMs);
						const text = await transcribe({
							buffer,
							mime: FORMAT_MIME.wav,
							filename: "wake.wav",
							model: config.wakeModel,
							language: config.wakeLanguage,
							timeoutMs: config.wakeTimeoutMs
						});
						const verdict = judgeWake(text);
						sendJson(res, 200, {
							score: verdict.score,
							wake: verdict.wake,
							elapsed: Date.now() - started,
							text
						});
					} catch (error) {
						reportError(res, error, "Wake check failed", config.wakeTimeoutMs);
					}
				}
			}),
			webServer.register({
				kind: "exact",
				path: "/voice-transcribe/tts",
				handler: async (req, res) => {
					if (rejectUntrusted(req, res)) return;
					if (req.method !== "POST") {
						sendJson(res, 405, { error: "POST {text, voice?, rate?}; anything else is not accepted" });
						return;
					}
					try {
						const body = await readBody(req, 64 * 1024);
						if (body === null) {
							sendJson(res, 413, { error: "TTS body exceeds 64 KiB" });
							return;
						}
						let request = {};
						try {
							request = JSON.parse(body.toString("utf8"));
						} catch {
							sendJson(res, 400, { error: "Body must be JSON {text, voice?, rate?}" });
							return;
						}
						const text = typeof request.text === "string" ? request.text.trim() : "";
						if (!text || text.length > 2000) {
							sendJson(res, 400, { error: "text must be 1..2000 chars" });
							return;
						}
						const voice = typeof request.voice === "string" && request.voice ? request.voice : config.ttsVoice;
						const rate = typeof request.rate === "string" && /^[+-]\d{1,2}%$/.test(request.rate) ? request.rate : "+0%";
						const upstream = await fetch(`${ttsBase}/api/tts`, {
							method: "POST",
							headers: { "content-type": "application/json" },
							body: JSON.stringify({ text, voice, rate }),
							signal: AbortSignal.timeout(config.ttsTimeoutMs)
						});
						if (!upstream.ok) {
							const detail = await upstream.text().catch(() => "");
							sendJson(res, 502, { error: `edge-tts bridge responded ${upstream.status}: ${detail.slice(0, 200)}` });
							return;
						}
						const audio = Buffer.from(await upstream.arrayBuffer());
						res.statusCode = 200;
						res.setHeader("content-type", "audio/mpeg");
						res.setHeader("content-length", String(audio.length));
						res.setHeader("cache-control", "no-store");
						res.end(audio);
					} catch (error) {
						if (error?.name === "TimeoutError" || error?.code === "ABORT_ERR") {
							sendJson(res, 504, { error: `edge-tts timed out after ${config.ttsTimeoutMs} ms` });
							return;
						}
						if (error?.cause?.code === "ECONNREFUSED" || error?.code === "ECONNREFUSED") {
							sendJson(res, 502, {
								error: `edge-tts bridge unreachable at ${ttsBase} — start it with: systemctl --user start edge-tts-bridge`
							});
							return;
						}
						sendJson(res, 502, { error: `Speech failed: ${String(error?.message ?? error)}` });
					}
				}
			}),
			webServer.register({
				kind: "exact",
				path: "/voice-transcribe/tts-lease",
				handler: async (req, res) => {
					if (rejectUntrusted(req, res)) return;
					if (req.method !== "POST") {
						sendJson(res, 405, { error: "POST {client, ms}; anything else is not accepted" });
						return;
					}
					try {
						const body = await readBody(req, 4096);
						const text = body === null ? "" : body.toString("utf8");
						const upstream = await fetch(`${ttsBase}/api/lease`, {
							method: "POST",
							headers: { "content-type": "application/json" },
							body: text || "{}",
							signal: AbortSignal.timeout(5000)
						});
						const payload = await upstream.json().catch(() => undefined);
						if (!upstream.ok || payload === undefined) {
							sendJson(res, 502, { error: `edge-tts bridge responded ${upstream.status}` });
							return;
						}
						sendJson(res, 200, payload);
					} catch (error) {
						sendJson(res, 200, { granted: true, degraded: String(error?.message ?? error) });
					}
				}
			}),
			webServer.register({
				kind: "exact",
				path: "/voice-transcribe/health",
				handler: async (req, res) => {
					if (rejectUntrusted(req, res)) return;
					sendJson(res, 200, {
						ok: true,
						backend: config.backend,
						backendLabel: backend.label,
						baseUrl: base,
						endpoint: backend.path({ language: config.language, path: config.path }),
						format,
						model: config.model,
						wakeModel: config.wakeModel,
						language: config.language,
						wakeLanguage: config.wakeLanguage,
						apiKey: keySource,
						autoSend: config.autoSend,
						sendMode: config.sendMode,
						sessionController: sessionController !== undefined,
						ffmpeg: await probeFfmpeg()
					});
				}
			})
		];
		return () => {
			for (const dispose of disposers.splice(0)) {
				try {
					dispose();
				} catch {
					/* registry may have torn down first */
				}
			}
		};
	}, "voice-transcribe: web routes");
}

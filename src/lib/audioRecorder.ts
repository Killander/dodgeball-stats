/**
 * Lightweight browser MediaRecorder wrapper with reaction-time compensation,
 * 280 ms release tail pad, Safari mp4 fallback, and clean microphone teardown.
 */

export interface RecordedClipResult {
  blob: Blob;
  objectUrl: string;
  mimeType: string;
  ext: string;
  durationSec: number;
}

function pickAudioMime(): { mimeType: string; ext: string } {
  if (typeof MediaRecorder === "undefined") {
    return { mimeType: "audio/webm", ext: "webm" };
  }
  const candidates = [
    { mimeType: "audio/webm;codecs=opus", ext: "webm" },
    { mimeType: "audio/webm", ext: "webm" },
    { mimeType: "audio/mp4", ext: "m4a" },
    { mimeType: "audio/ogg;codecs=opus", ext: "ogg" },
  ];
  for (const c of candidates) {
    if (MediaRecorder.isTypeSupported(c.mimeType)) return c;
  }
  return { mimeType: "", ext: "webm" };
}

export class VoiceClipRecorder {
  private stream: MediaStream | null = null;
  private recorder: MediaRecorder | null = null;
  private chunks: BlobPart[] = [];
  private startedAtMs = 0;
  private stopTimer: number | null = null;
  private mimeInfo = { mimeType: "audio/webm", ext: "webm" };
  private isStopping = false;

  get active(): boolean {
    return Boolean(this.recorder && this.recorder.state === "recording" && !this.isStopping);
  }

  async ensureMic(): Promise<MediaStream> {
    if (this.stream && this.stream.active) return this.stream;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone recording is not supported in this browser (HTTPS or localhost required).");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    return this.stream;
  }

  async start(): Promise<void> {
    if (this.stopTimer !== null) {
      window.clearTimeout(this.stopTimer);
      this.stopTimer = null;
    }
    const stream = await this.ensureMic();
    this.mimeInfo = pickAudioMime();
    this.chunks = [];
    this.isStopping = false;

    const opts: MediaRecorderOptions = this.mimeInfo.mimeType
      ? { mimeType: this.mimeInfo.mimeType, audioBitsPerSecond: 48000 }
      : { audioBitsPerSecond: 48000 };
    const rec = new MediaRecorder(stream, opts);
    rec.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) this.chunks.push(ev.data);
    };
    this.recorder = rec;
    this.startedAtMs = performance.now();
    rec.start(200);
  }

  async stop(tailPadMs = 280): Promise<RecordedClipResult | null> {
    const rec = this.recorder;
    if (!rec || rec.state === "inactive" || this.isStopping) return null;
    this.isStopping = true;

    return new Promise((resolve) => {
      const finalize = () => {
        const mimeType = rec.mimeType || this.mimeInfo.mimeType || "audio/webm";
        const ext = mimeType.includes("mp4") ? "m4a" : mimeType.includes("ogg") ? "ogg" : "webm";
        const blob = new Blob(this.chunks, { type: mimeType });
        const durSec = Math.max(0.1, (performance.now() - this.startedAtMs) / 1000);
        this.chunks = [];
        this.recorder = null;
        this.isStopping = false;
        if (blob.size < 300) {
          resolve(null);
          return;
        }
        resolve({
          blob,
          objectUrl: URL.createObjectURL(blob),
          mimeType,
          ext,
          durationSec: Math.round(durSec * 100) / 100,
        });
      };

      rec.onstop = finalize;
      rec.onerror = () => resolve(null);

      if (tailPadMs > 0) {
        this.stopTimer = window.setTimeout(() => {
          this.stopTimer = null;
          if (rec.state !== "inactive") {
            try {
              rec.stop();
            } catch {
              finalize();
            }
          } else {
            finalize();
          }
        }, tailPadMs);
      } else {
        try {
          rec.stop();
        } catch {
          finalize();
        }
      }
    });
  }

  dispose(): void {
    if (this.stopTimer !== null) {
      window.clearTimeout(this.stopTimer);
      this.stopTimer = null;
    }
    if (this.recorder && this.recorder.state !== "inactive") {
      try {
        this.recorder.stop();
      } catch {
        // ignore
      }
    }
    this.recorder = null;
    if (this.stream) {
      for (const t of this.stream.getTracks()) t.stop();
      this.stream = null;
    }
  }
}

export const REACTION_OFFSET_SEC = 0.25;

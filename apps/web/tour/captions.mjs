/**
 * The caption track of the recorded tour: from "this text was shown at this moment" to WebVTT.
 * Kept apart from the recorder so that it can be tested without a browser.
 */

/** `[{at, text}]` in milliseconds from the start, plus the total length, to cues with an end. */
export function cues(shown, length) {
  const list = [];
  shown.forEach((entry, index) => {
    const end = index + 1 < shown.length ? shown[index + 1].at : length;
    if (entry.text && end > entry.at) {
      list.push({ start: entry.at, end, text: entry.text, ...(entry.preview ? { preview: true } : {}) });
    }
  });
  return list;
}

/** Milliseconds as a WebVTT timestamp, `hh:mm:ss.ttt`. */
export function stamp(ms) {
  const whole = Math.max(0, Math.round(ms));
  const pad = (value, width = 2) => String(value).padStart(width, "0");
  const hours = Math.floor(whole / 3_600_000);
  const minutes = Math.floor((whole % 3_600_000) / 60_000);
  const seconds = Math.floor((whole % 60_000) / 1000);
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}.${pad(whole % 1000, 3)}`;
}

/** A WebVTT file. A cue's text may not hold "-->" or an empty line, and "<" and "&" are escaped. */
export function toVtt(list) {
  const clean = (text) =>
    text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/-->/g, "→").replace(/\s*\n\s*/g, " ").trim();
  const body = list.map((cue, index) => `${index + 1}\n${stamp(cue.start)} --> ${stamp(cue.end)}\n${clean(cue.text)}\n`);
  return `WEBVTT\n\n${body.join("\n")}`;
}

/** Frames a second of the recording: the rate at which ffmpeg reads a list of still pictures. */
export const FPS = 25;

/**
 * The frame list ffmpeg's concat reader takes: one line for every tick of the video, naming the
 * picture that tick shows.
 *
 * Chrome sends a frame only when the page changes: a still page is one frame for seconds, and an
 * animation sends them faster than the video's rate. Every tick shows the newest frame drawn by
 * then, so a still picture is named many times and the ones in between two ticks are left out.
 * The list carries no durations on purpose: measured with ffmpeg 9.0, a list of pictures with a
 * `duration` each came out 4 s longer than its 98 s once a frame-rate filter was applied, and the
 * captions ran ahead of the picture; one picture per tick is exactly as long as the recording.
 *
 * With `ranges` (`[{start, end}]` in milliseconds) only the ticks inside one of them are listed:
 * the cut a short preview is made from.
 */
export function frameList(frames, length, fps = FPS, ranges = null) {
  const tick = 1000 / fps;
  const ticks = Math.max(1, Math.ceil(length / tick));
  const lines = ["ffconcat version 1.0"];
  let next = 0;
  for (let index = 0; index < ticks && frames.length; index += 1) {
    const at = index * tick;
    while (next < frames.length && frames[next].at <= at) next += 1;
    if (ranges && !ranges.some((range) => at >= range.start && at < range.end)) continue;
    lines.push(`file '${frames[Math.max(0, next - 1)].name}'`);
  }
  return `${lines.join("\n")}\n`;
}

/** The length, in seconds, of the video a frame list gives. */
export function listedSeconds(list, fps = FPS) {
  return (list.match(/^file /gm) ?? []).length / fps;
}

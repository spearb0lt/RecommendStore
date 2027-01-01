import assert from "node:assert/strict";
import { test } from "node:test";

import { cues, frameList, listedSeconds, stamp, toVtt } from "./captions.mjs";

test("a caption lasts until the next one, and an empty text is a gap", () => {
  const shown = [
    { at: 1000, text: "one" },
    { at: 4000, text: "" },
    { at: 6000, text: "two" },
  ];
  assert.deepEqual(cues(shown, 9000), [
    { start: 1000, end: 4000, text: "one" },
    { start: 6000, end: 9000, text: "two" },
  ]);
  assert.deepEqual(cues([], 5000), []);
  // a caption shown at the very end has no time left and is left out
  assert.deepEqual(cues([{ at: 5000, text: "late" }], 5000), []);
});

test("time stamps are hh:mm:ss.ttt", () => {
  assert.equal(stamp(0), "00:00:00.000");
  assert.equal(stamp(1219), "00:00:01.219");
  assert.equal(stamp(61_837), "00:01:01.837");
  assert.equal(stamp(3_600_000 + 2 * 60_000 + 3004), "01:02:03.004");
  assert.equal(stamp(-5), "00:00:00.000");
});

test("the caption file is valid WebVTT whatever the text holds", () => {
  const vtt = toVtt([
    { start: 0, end: 1500, text: "a < b & c --> d" },
    { start: 1500, end: 3000, text: "two\n\nlines" },
  ]);
  assert.ok(vtt.startsWith("WEBVTT\n\n"));
  const blocks = vtt.trim().split("\n\n").slice(1);
  assert.equal(blocks.length, 2); // an empty line inside a text would have made a third block
  assert.equal(blocks[0], "1\n00:00:00.000 --> 00:00:01.500\na &lt; b &amp; c → d");
  assert.equal(blocks[1], "2\n00:00:01.500 --> 00:00:03.000\ntwo lines");
  assert.equal(vtt.match(/-->/g).length, 2); // only the two timing lines hold an arrow
});

test("the frame list is exactly as long as the recording, however fast the frames came", () => {
  // a still second, then frames every 10 ms (faster than the video's 25 a second), then still
  const frames = [{ name: "a.jpg", at: 0 }];
  for (let at = 1000; at < 2000; at += 10) frames.push({ name: `m${at}.jpg`, at });
  frames.push({ name: "z.jpg", at: 2000 });
  const list = frameList(frames, 5000);
  const names = list.trim().split("\n").slice(1).map((line) => line.match(/^file '(.+)'$/)[1]);
  assert.equal(list.split("\n")[0], "ffconcat version 1.0");
  assert.equal(names.length, 125); // 5 s at 25 a second, one line a tick
  assert.equal(listedSeconds(list), 5);
  assert.ok(!list.includes("duration"));
  // the still picture fills its second; tick 25 is the first of the motion
  assert.deepEqual([...new Set(names.slice(0, 25))], ["a.jpg"]);
  // every tick of the motion shows the newest frame drawn by then; the ones in between are left out
  assert.deepEqual(names.slice(25, 28), ["m1000.jpg", "m1040.jpg", "m1080.jpg"]);
  assert.ok(!names.includes("m1010.jpg"));
  // the last picture stays to the end
  assert.deepEqual([...new Set(names.slice(50))], ["z.jpg"]);
});

test("a frame list of odd lengths", () => {
  assert.equal(frameList([], 3000), "ffconcat version 1.0\n");
  assert.equal(listedSeconds(frameList([{ name: "a.jpg", at: 0 }], 90)), 0.12); // rounded up to whole ticks
  assert.equal(frameList([{ name: "a.jpg", at: 0 }], 0), "ffconcat version 1.0\nfile 'a.jpg'\n");
  // a frame that arrives after the first tick still opens the video
  assert.equal(frameList([{ name: "late.jpg", at: 500 }], 80), "ffconcat version 1.0\nfile 'late.jpg'\nfile 'late.jpg'\n");
  // another rate
  assert.equal(listedSeconds(frameList([{ name: "a.jpg", at: 0 }], 1000, 10), 10), 1);
});

test("a preview lists only the ticks of the chosen scenes", () => {
  const frames = [
    { name: "a.jpg", at: 0 },
    { name: "b.jpg", at: 1000 },
    { name: "c.jpg", at: 2000 },
    { name: "d.jpg", at: 3000 },
  ];
  const shown = [
    { at: 0, text: "intro" },
    { at: 1000, text: "kept", preview: true },
    { at: 2000, text: "left out" },
    { at: 3000, text: "kept too", preview: true },
  ];
  const all = cues(shown, 4000);
  assert.deepEqual(all.map((cue) => Boolean(cue.preview)), [false, true, false, true]);
  const list = frameList(frames, 4000, 25, all.filter((cue) => cue.preview));
  const names = list.trim().split("\n").slice(1).map((line) => line.match(/^file '(.+)'$/)[1]);
  assert.equal(listedSeconds(list), 2);
  assert.deepEqual([...new Set(names)], ["b.jpg", "d.jpg"]);
  // a range that starts between two frames opens on the picture that was on screen then
  assert.ok(frameList(frames, 4000, 25, [{ start: 500, end: 620 }]).endsWith("file 'a.jpg'\nfile 'a.jpg'\nfile 'a.jpg'\n"));
  // no scene chosen: an empty list, not the whole recording
  assert.equal(frameList(frames, 4000, 25, []), "ffconcat version 1.0\n");
});

// Colab page fix: discard the bodies of failed requests that the page never reads.
//
// Why. A Colab page that is connected to a VM asks the VM every 11 seconds for two files that do
// not exist there (/root/.gemini/antigravity-cli/settings.json and .../cache/onboarding.*), gets
// a 404 each time and never reads the two responses. In Chrome an unread response keeps its
// transfer buffer, a 2 MB shared-memory section that is charged to the machine's committed
// memory and to no process's private bytes. Measured on 2027-01-02: 10.7 sections a minute,
// 1.2 GB an hour; one tab held 15.8 GB after 19.5 hours and filled the laptop's pagefile
// (scripts/local/section_census.ps1 shows it; PROGRESS.md, notes of that day).
//
// What it does. It wraps the page's fetch: five seconds after a response that is not ok (4xx,
// 5xx) has arrived, if nobody has read or locked its body, the body is cancelled, which gives
// the buffer back. Responses that are ok are not touched, and neither is a body somebody reads.
// Measured with it: the tab stayed at 0.87 GB for 3.5 minutes while the requests went on
// (38 bodies discarded), where it had grown by 20 MB a minute before.
//
// How to use it. Paste the whole file into the DevTools console of the Colab tab (F12, Console),
// once for every page load: a reload or a new tab starts without it. Sections that leaked before
// it was installed stay until the page is reloaded. `window.__recoFetchFix` shows since when it
// runs and how many bodies it has discarded. It changes nothing in the VM or the notebook.
(() => {
  if (window.__recoFetchFix) {
    return `already installed since ${window.__recoFetchFix.since}; discarded ${window.__recoFetchFix.discarded}`;
  }
  const original = window.fetch;
  const state = { since: new Date().toISOString(), discarded: 0 };
  window.__recoFetchFix = state;
  window.fetch = function (...args) {
    const pending = original.apply(this, args);
    pending.then(
      (response) => {
        if (response.ok) return;
        setTimeout(() => {
          try {
            if (!response.bodyUsed && response.body && !response.body.locked) {
              response.body.cancel();
              state.discarded += 1;
            }
          } catch (_) {
            // a body that cannot be cancelled is left as it is
          }
        }, 5000);
      },
      () => {},
    );
    return pending;
  };
  return "installed";
})();

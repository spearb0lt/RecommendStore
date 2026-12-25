export const THEME_STORAGE_KEY = "rs-theme";

/**
 * Inline script for <head>: resolves the stored preference (or the OS setting) and stamps
 * `data-theme` on <html> before the first paint, so there is no flash of the wrong theme.
 * Kept free of React imports so the root layout (a Server Component) can import it.
 */
export const THEME_INIT_SCRIPT = `(function(){try{var p=localStorage.getItem(${JSON.stringify(
  THEME_STORAGE_KEY,
)});var d=p==="dark"||(p!=="light"&&window.matchMedia("(prefers-color-scheme: dark)").matches);document.documentElement.setAttribute("data-theme",d?"dark":"light")}catch(e){}})()`;

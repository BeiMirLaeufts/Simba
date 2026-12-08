// Gemeinsam: Hell/Dunkel-Umschalter.
export function setupTheme() {
  const root = document.documentElement, btn = document.getElementById('theme');
  const saved = localStorage.getItem('simba-theme'); if (saved) root.dataset.theme = saved;
  btn?.addEventListener('click', () => {
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark'; localStorage.setItem('simba-theme', root.dataset.theme);
  });
}
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

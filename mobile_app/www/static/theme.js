(function () {
  const storageKey = 'faceAttendTheme';
  const versionKey = 'faceAttendThemeVersion';
  const whiteDefaultVersion = 'silver-white-v4';
  const root = document.documentElement;
  if (localStorage.getItem(versionKey) !== whiteDefaultVersion) {
    localStorage.setItem(storageKey, 'light');
    localStorage.setItem(versionKey, whiteDefaultVersion);
  }
  const saved = localStorage.getItem(storageKey);
  const initialTheme = saved === 'dark' ? 'dark' : 'light';

  function applyTheme(theme) {
    root.dataset.theme = theme;
    localStorage.setItem(storageKey, theme);
    document.querySelectorAll('[data-theme-toggle]').forEach(button => {
      button.setAttribute('aria-label', theme === 'dark' ? 'Switch to white theme' : 'Switch to black theme');
      button.setAttribute('aria-pressed', theme === 'dark' ? 'true' : 'false');
    });
    const themeColor = document.querySelector('meta[name="theme-color"]');
    if (themeColor) {
      themeColor.setAttribute('content', theme === 'dark' ? '#0a0a0f' : '#eef1f5');
    }
    window.dispatchEvent(new CustomEvent('themechanged', { detail: { theme } }));
  }

  applyTheme(initialTheme);

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-theme-toggle]').forEach(button => {
      button.addEventListener('click', () => {
        applyTheme(root.dataset.theme === 'dark' ? 'light' : 'dark');
      });
    });
  });
})();

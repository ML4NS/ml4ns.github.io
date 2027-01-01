// Theme button and phone menu for the guide page, working as they do on the home page.
(function () {
  const root = document.documentElement;
  const theme = document.querySelector('.theme');
  const showTheme = () => theme.setAttribute('aria-pressed', String(root.dataset.theme === 'dark'));
  showTheme();
  theme.addEventListener('click', () => {
    root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch (e) { }
    showTheme();
  });

  const menu = document.querySelector('.menu');
  const nav = document.getElementById('nav');
  const setMenu = (open) => {
    nav.classList.toggle('open', open);
    menu.setAttribute('aria-expanded', String(open));
  };
  menu.addEventListener('click', () => setMenu(!nav.classList.contains('open')));
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && nav.classList.contains('open')) { setMenu(false); menu.focus(); }
  });
})();

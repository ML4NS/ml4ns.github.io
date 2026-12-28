// Theme button, phone menu, current section in the menu, copy buttons, and the demo.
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
  nav.addEventListener('click', (e) => { if (e.target.closest('a')) setMenu(false); });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && nav.classList.contains('open')) { setMenu(false); menu.focus(); }
  });

  const links = [...nav.querySelectorAll('a')];
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      const link = links.find((a) => a.hash === '#' + entry.target.id);
      if (entry.isIntersecting) link.setAttribute('aria-current', 'true');
      else link.removeAttribute('aria-current');
    });
  }, { rootMargin: '-35% 0px -64% 0px' });
  links.forEach((a) => spy.observe(document.querySelector(a.hash)));

  // Older links on other pages point to #conda_env, so open that part when it is the target.
  const openTarget = () => {
    const target = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
    if (target && target.tagName === 'DETAILS') target.open = true;
  };
  openTarget();
  window.addEventListener('hashchange', openTarget);

  document.querySelectorAll('.copy').forEach((button) => {
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(button.parentElement.querySelector('code').textContent);
        button.textContent = 'Copied';
      } catch (e) {
        button.textContent = 'Select the text to copy';
      }
      setTimeout(() => { button.textContent = 'Copy'; }, 2000);
    });
  });

  // The demo uses a large library, so load it only when the visitor reaches that section.
  const form = document.getElementById('myForm');
  form.addEventListener('submit', (e) => e.preventDefault());
  const demo = new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    demo.disconnect();
    import('./model_demo.js').catch(() => {
      document.getElementById('model_output').textContent =
        'The demo could not be loaded. Please check your connection and reload the page.';
    });
  }, { rootMargin: '300px' });
  demo.observe(form);
})();

import { $ } from './ui.js';

// Preserve bookmarks from the former single page, including in-page history changes.
function redirectBookmark() {
  const target = location.hash;
  if (['#headline', '#sec-family', '#sec-results'].includes(target) && !$('sec-results')) {
    location.replace('factory-archive.html' + location.search + target);
    return true;
  }
  return false;
}

function navigation() {
  const menu = document.querySelector('.factory-menu');
  const nav = menu.querySelector('.secnav');
  const sections = [...document.querySelectorAll('main > [data-nav]:not([hidden])')];
  const links = sections.map(section => {
    const link = document.createElement('a');
    link.href = '#' + section.id;
    link.textContent = section.dataset.nav;
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      if (section.matches('details')) section.open = true;
      if (location.hash === link.hash) section.scrollIntoView();
    });
    nav.append(link);
    return link;
  });

  let menuHeight = 0, current;
  function highlight() {
    const bottom = scrollY > 0 && innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    const index = bottom ? sections.length - 1
      : Math.max(0, sections.findLastIndex(section => section.getBoundingClientRect().top <= menuHeight + 20));
    if (current === index) return;
    links[current]?.removeAttribute('aria-current');
    links[index]?.setAttribute('aria-current', 'location');
    current = index;
  }
  function measure() {
    menuHeight = menu.offsetHeight;
    document.documentElement.style.setProperty('--menu-height', menuHeight + 'px');
    highlight();
  }
  function reveal() {
    if (redirectBookmark()) return;
    const section = sections.find(s => '#' + s.id === location.hash);
    if (!section) return;
    if (section.matches('details')) section.open = true;
    section.scrollIntoView();
    highlight();
  }
  measure();
  new ResizeObserver(measure).observe(menu);
  new ResizeObserver(highlight).observe(document.querySelector('main'));
  window.addEventListener('scroll', highlight, { passive: true });
  window.addEventListener('hashchange', reveal);
  reveal();
}

export async function startPage(renderers) {
  if (redirectBookmark()) return;
  const status = $('load-status');
  try {
    const response = await fetch('data/factory.json', { cache: 'no-store' });
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json();
    // A missing chart or malformed record must not take down unrelated panels.
    for (const section of document.querySelectorAll('main > [data-nav]')) {
      try {
        renderers[section.id](data);
      } catch (error) {
        console.error(section.id, error);
        const message = document.createElement('p');
        message.textContent = 'This section could not be displayed for this snapshot.';
        section.hidden = false;
        section.replaceChildren(section.querySelector('summary, h2'), message);
      }
    }
    $('updated').textContent = `Factory snapshot · ${data.updated} Brussels time · Queue, experiment reports and curated results`;
    status.hidden = true;
    navigation();
  } catch (error) {
    console.error(error);
    status.hidden = false;
    status.setAttribute('role', 'alert');
    status.textContent = 'Could not load the factory snapshot. ';
    const retry = document.createElement('button');
    retry.className = 'btn';
    retry.textContent = 'Retry';
    retry.onclick = () => location.reload();
    status.append(retry);
  }
}

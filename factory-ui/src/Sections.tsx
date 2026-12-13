import { Component, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import './sections.css';

export type Panel = { id: string; label: string; summary?: string; content: ReactNode };

export class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    return this.state.failed
      ? <p role="alert">This section could not be displayed for this snapshot.</p>
      : this.props.children;
  }
}

export function redirectBookmark(archive?: boolean) {
  if (archive !== false || !['#headline', '#sec-family', '#sec-results'].includes(location.hash)) return false;
  location.replace('factory-archive.html' + location.search + location.hash);
  return true;
}

// A repeat click has no hashchange. Open the target before the browser follows
// the link, whether it came from the sticky menu or from inside a panel.
function openPanel(event: MouseEvent<HTMLElement>) {
  if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  const link = event.target instanceof Element && event.target.closest<HTMLAnchorElement>('a[href^="#"]');
  if (!link) return;
  const panel = document.getElementById(link.hash.slice(1));
  if (panel instanceof HTMLDetailsElement) panel.open = true;
}

function Navigation({ archive, panels }: { archive?: boolean; panels: Panel[] }) {
  const bar = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(panels[0]?.id);
  const ids = panels.map(p => p.id).join(' ');
  useLayoutEffect(() => {
    const menu = bar.current!;
    const sections = ids.split(' ').map(id => document.getElementById(id)!);
    const target = () => sections.find(s => '#' + s.id === location.hash);
    let menuHeight = 0;
    function highlight() {
      const bottom = scrollY > 0 && innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
      // Several short sections can fit at the bottom. Keep the requested one
      // active until its heading has scrolled behind the menu.
      const requested = bottom && target();
      const section = requested && requested.getBoundingClientRect().top >= menuHeight - 1
        ? requested : bottom ? sections.at(-1)
          : sections.findLast(el => el.getBoundingClientRect().top <= menuHeight + 20);
      setActive((section ?? sections[0]).id);
    }
    function measure() {
      menuHeight = menu.offsetHeight;
      document.documentElement.style.setProperty('--menu-height', menuHeight + 'px');
      highlight();
    }
    function reveal() {
      if (redirectBookmark(archive)) return;
      const section = target();
      if (!section) return;
      if (section instanceof HTMLDetailsElement) section.open = true;
      section.scrollIntoView();
      highlight();
    }
    const observer = new ResizeObserver(measure);
    observer.observe(menu);
    observer.observe(document.querySelector('main')!);
    measure();
    reveal();
    window.addEventListener('scroll', highlight, { passive: true });
    window.addEventListener('hashchange', reveal);
    return () => {
      observer.disconnect();
      window.removeEventListener('scroll', highlight);
      window.removeEventListener('hashchange', reveal);
    };
  }, [archive, ids]);
  return <div ref={bar} className="factory-menu"><div className="wrap">
    {archive != null && <nav className="page-switch" aria-label="Factory pages">
      <a href="factory.html" aria-current={!archive ? 'page' : undefined}>Overview</a>
      <a href="factory-archive.html" aria-current={archive ? 'page' : undefined}>Archive</a>
    </nav>}
    <nav className="secnav" aria-label="On this page" onClick={openPanel}>
      {panels.map(({ id, label }) => <a key={id} href={'#' + id}
        aria-current={active === id ? 'location' : undefined}>{label}</a>)}
    </nav>
  </div></div>;
}

export function Sections({ archive, panels, before, after }: {
  archive?: boolean; panels: Panel[]; before?: ReactNode; after?: ReactNode;
}) {
  return <>
    <Navigation panels={panels} archive={archive} />
    <main className="wrap" onClick={openPanel}>
      {before}
      {panels.map(({ id, label, summary, content }) => summary
        ? <details key={id} id={id} className="panel snapshot" data-nav={label} open>
            <summary>{summary}</summary><Boundary>{content}</Boundary>
          </details>
        : <section key={id} id={id} className="panel" data-nav={label}><Boundary>{content}</Boundary></section>)}
      {after}
    </main>
  </>;
}

import { Component, useEffect, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { createRoot } from 'react-dom/client';
import { parseSnapshot } from './data';
import type { Snapshot } from './types';

export type Panel = { id: string; label: string; summary?: string; content: ReactNode };
export type Page = { archive: boolean; panels: (data: Snapshot) => Panel[] };

class Boundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() {
    return this.state.failed
      ? <p role="alert">This section could not be displayed for this snapshot.</p>
      : this.props.children;
  }
}

function redirectBookmark(archive: boolean) {
  if (archive || !['#headline', '#sec-family', '#sec-results'].includes(location.hash)) return false;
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

function Navigation({ archive, panels }: { archive: boolean; panels: Panel[] }) {
  const bar = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(panels[0]?.id);
  useLayoutEffect(() => {
    const menu = bar.current!;
    const sections = panels.map(p => document.getElementById(p.id)!);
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
  }, [archive, panels]);
  return <div ref={bar} className="factory-menu"><div className="wrap">
    <nav className="page-switch" aria-label="Factory pages">
      <a href="factory.html" aria-current={!archive ? 'page' : undefined}>Overview</a>
      <a href="factory-archive.html" aria-current={archive ? 'page' : undefined}>Archive</a>
    </nav>
    <nav className="secnav" aria-label="On this page" onClick={openPanel}>
      {panels.map(({ id, label }) => <a key={id} href={'#' + id}
        aria-current={active === id ? 'location' : undefined}>{label}</a>)}
    </nav>
  </div></div>;
}

export function Dashboard({ data, page }: { data: Snapshot; page: Page }) {
  const panels = page.panels(data);
  return <>
    <Navigation panels={panels} archive={page.archive} />
    <main className="wrap" onClick={openPanel}>
      {panels.map(({ id, label, summary, content }) => summary
        ? <details key={id} id={id} className="panel snapshot" data-nav={label} open>
            <summary>{summary}</summary><Boundary>{content}</Boundary>
          </details>
        : <section key={id} id={id} className="panel" data-nav={label}><Boundary>{content}</Boundary></section>)}
      <p className="muted" id="updated">Factory snapshot · {data.updated} Brussels time · Queue, experiment reports and curated results</p>
    </main>
  </>;
}

function DonationCount() {
  const [stats, setStats] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    fetch('data/donations.json', { cache: 'no-store', signal: controller.signal })
      .then(res => res.json()).then(({ donations: d }) =>
        setStats(` · ${d.donors_with_reviews.toLocaleString('en-US')} donors · ${d.reviews_unique.toLocaleString('en-US')} unique reviews`))
      .catch(() => { /* Optional data campaign counter. */ });
    return () => controller.abort();
  }, []);
  const counter = document.getElementById('don-stat');
  return counter && createPortal(stats, counter);
}

function App({ page }: { page: Page }) {
  const [data, setData] = useState<Snapshot>();
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    // Decode the publisher's character references only. All fields render as text.
    const decoder = document.createElement('textarea');
    const decode = (entity: string) => { decoder.innerHTML = entity; return decoder.value; };
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(30_000)]);
    fetch('data/factory.json', { cache: 'no-store', signal })
      .then(res => {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.text();
      })
      .then(text => setData(parseSnapshot(text, decode)))
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [attempt]);
  if (failed) return <p id="load-status" role="alert" className="wrap">Could not load the factory snapshot.{' '}
    <button className="btn" onClick={() => { setFailed(false); setAttempt(attempt + 1); }}>Retry</button></p>;
  if (!data) return <p id="load-status" className="wrap" role="status">Loading factory data…</p>;
  return <>{!page.archive && <DonationCount />}<Dashboard page={page} data={data} /></>;
}

export function mount(page: Page) {
  if (!redirectBookmark(page.archive)) {
    createRoot(document.getElementById('factory-app')!).render(<App page={page} />);
  }
}

import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { createRoot } from 'react-dom/client';
import type { Snapshot } from './types';
import { Sections, redirectBookmark, type Panel } from './Sections';
import { Load, readFactory, readText } from './resource';

export type { Panel };
export type Page = { archive: boolean; panels: (data: Snapshot) => Panel[] };

export function Dashboard({ data, page }: { data: Snapshot; page: Page }) {
  return <Sections archive={page.archive} panels={page.panels(data)}
    after={<p className="muted" id="updated">Factory snapshot · {data.updated} Brussels time · Queue, experiment reports and curated results</p>} />;
}

function DonationCount() {
  const [stats, setStats] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    readText('donations.json', controller.signal)
      .then(text => JSON.parse(text)).then(({ donations: d }) =>
        setStats(` · ${d.donors_with_reviews.toLocaleString('en-US')} donors · ${d.reviews_unique.toLocaleString('en-US')} unique reviews`))
      .catch(() => { /* Optional data campaign counter. */ });
    return () => controller.abort();
  }, []);
  const counter = document.getElementById('don-stat');
  return counter && createPortal(stats, counter);
}

// Look for a newer snapshot every five minutes, and when the reader comes back to the tab.
const always = () => true;

function App({ page }: { page: Page }) {
  return <Load read={readFactory} label="factory snapshot" refresh={page.archive ? undefined : always}>{data => <>
    {!page.archive && <DonationCount />}
    <Dashboard page={page} data={data} />
  </>}</Load>;
}

export function mount(page: Page) {
  if (!redirectBookmark(page.archive)) {
    createRoot(document.getElementById('factory-app')!).render(<App page={page} />);
  }
}

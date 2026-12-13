import { useEffect, useState, type ReactNode } from 'react';
import { parseSnapshot } from './data';
import { Boundary } from './Sections';

export const fmt = (n?: number | null) => n == null ? '–' : Math.round(n).toLocaleString('en-US');

export async function readText(file: string, signal: AbortSignal) {
  const res = await fetch('data/' + file, { cache: 'no-store', signal: AbortSignal.any([signal, AbortSignal.timeout(30_000)]) });
  if (!res.ok) throw new Error('HTTP ' + res.status);
  return res.text();
}

export async function readFactory(signal: AbortSignal) {
  const decoder = document.createElement('textarea');
  return parseSnapshot(await readText('factory.json', signal), entity => {
    decoder.innerHTML = entity;
    return decoder.value;
  });
}

type Reader<T> = (signal: AbortSignal) => Promise<T>;

export function Load<T>({ read, label, refresh, children }: {
  read: Reader<T>; label: string; refresh?: (data: T) => boolean; children: (data: T) => ReactNode;
}) {
  const [data, setData] = useState<T>();
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const update = () => {
      if (!document.hidden) setAttempt(i => i + 1);
    };
    let timer: number | undefined;
    read(controller.signal).then(result => {
      if (controller.signal.aborted) return;
      if (result == null) throw new Error('Empty response');
      setData(result);
      setFailed(false);
      if (refresh?.(result)) {
        timer = window.setTimeout(update, 300_000);
        document.addEventListener('visibilitychange', update);
      }
    }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => {
      controller.abort();
      window.clearTimeout(timer);
      document.removeEventListener('visibilitychange', update);
    };
  }, [read, attempt, refresh]);
  if (!failed && !data) return <p id="load-status" role="status" className="wrap">Loading {label}…</p>;
  return <>
    {failed && <p id="load-status" role="alert" className="wrap">Could not load the {label}.{' '}
      {data && 'Showing the last successful snapshot. '}
      <button className="btn" onClick={() => { setFailed(false); setAttempt(i => i + 1); }}>Retry</button></p>}
    {data && <Boundary>{children(data)}</Boundary>}
  </>;
}

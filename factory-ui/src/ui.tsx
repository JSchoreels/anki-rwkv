import { Fragment, useState, type ReactNode } from 'react';

const labels: Record<string, string> = {
  'gpu-train': 'GPU training', 'gpu-score': 'GPU scoring', 'gpu-speed': 'GPU speed',
  'gpu-check': 'GPU checks', gpu: 'GPU', cpu: 'CPU analysis', collection: 'own collection',
  break: 'break', next: 'next', eval: 'evaluation',
};

export function Tag({ value, label }: { value?: string; label?: string }) {
  return value ? <span className={`tag ${value}`}>{label ?? labels[value] ?? value}</span> : null;
}

// A few historical fields contain explicit emphasis. Treat every other tag as text.
export function Text({ value = '' }: { value?: string }) {
  return value.split(/<strong>([\s\S]*?)<\/strong>/gi).map((text, i) =>
    i % 2 ? <strong key={i}>{text}</strong> : <Fragment key={i}>{text}</Fragment>);
}

export function Name({ title, id, track }: { title: string; id?: string; track?: string }) {
  return <>{title}{id && !title.includes(`(${id})`) && <> <span className="id">({id})</span></>}
    {track && <> <Tag value={track} /></>}</>;
}

export function Filters({ id, label, items, selected, onSelect }: {
  id: string; label: string; items: string[]; selected: string; onSelect: (key: string) => void;
}) {
  const counts = new Map<string, number>();
  for (const key of items) counts.set(key, (counts.get(key) ?? 0) + 1);
  if (selected !== 'all' && !counts.has(selected)) counts.set(selected, 0);
  return <div id={id} className="filters" role="group" aria-label={label}>
    {['all', ...counts.keys()].map(key => <button key={key} type="button" className="chip"
      aria-pressed={selected === key} onClick={() => onSelect(key)}>
      {labels[key] ?? key} ({key === 'all' ? items.length : counts.get(key)})
    </button>)}
  </div>;
}

export function Paged<T>({ id, label, size = 12, rows, children }: {
  id: string; label: string; size?: number; rows: T[]; children: (rows: T[]) => ReactNode;
}) {
  const [index, setIndex] = useState(0);
  const pages = Math.ceil(rows.length / size);
  const page = Math.max(0, Math.min(index, pages - 1));
  const start = page * size;
  const slice = rows.slice(start, start + size);
  return <>
    <div className="pager" id={id + '-pages'}>
      <span aria-live="polite">{rows.length
        ? `${start + 1}–${start + slice.length} of ${rows.length} ${label}` : `No matching ${label}.`}</span>
      {pages > 1 && <div>
        <button className="btn" aria-label={'Previous page of ' + label} disabled={!page}
          onClick={() => setIndex(page - 1)}>Previous</button>
        <select className="btn" aria-label={'Page of ' + label} value={page}
          onChange={event => setIndex(Number(event.target.value))}>
          {Array.from({ length: pages }, (_, i) => <option key={i} value={i}>{i + 1} / {pages}</option>)}
        </select>
        <button className="btn" aria-label={'Next page of ' + label} disabled={page === pages - 1}
          onClick={() => setIndex(page + 1)}>Next</button>
      </div>}
    </div>
    {children(slice)}
  </>;
}

export function ResponsiveTable({ id, headers, children, cards }: {
  id: string; headers: string[]; children: ReactNode; cards: ReactNode;
}) {
  return <>
    <div className="table-wrap free tablewrap-sm">
      <table className="sm-table" id={id}>
        <thead><tr>{headers.map(h => <th scope="col" key={h}>{h}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
    <div className="cardlist" id={id + '-cards'}>{cards}</div>
  </>;
}

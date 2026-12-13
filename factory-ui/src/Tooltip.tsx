import { useState, type ReactNode, type PointerEvent } from 'react';

// One delegated tooltip per diagram, including touch input.
export function Tooltip({ children }: { children: ReactNode }) {
  const [tip, setTip] = useState<{ value: string; left: number; top: number }>();
  function show(e: PointerEvent) {
    const value = e.target instanceof Element && e.target.closest('[data-tip]')?.getAttribute('data-tip');
    setTip(value ? { value, left: Math.max(8, Math.min(e.clientX + 10, innerWidth - 296)),
      top: e.clientY > innerHeight - 144 ? e.clientY - 134 : e.clientY + 12 } : undefined);
  }
  return <div onPointerMove={show} onPointerDown={show} onPointerLeave={() => setTip(undefined)}>
    {children}
    {tip && <div role="tooltip" className="diagram-tip" style={{ left: tip.left, top: tip.top }}>{tip.value}</div>}
  </div>;
}

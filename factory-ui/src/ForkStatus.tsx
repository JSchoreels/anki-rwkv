import type { Pair, RankedModel, Size } from './types';

const fork = 'https://github.com/JSchoreels/anki';
const tags = {
  124: '26.11b1+fsrs7.build.124',
  125: '26.11b1+fsrs7.build.125',
};
type Build = keyof typeof tags;
type Status =
  | { state: 'pending' }
  | { state: 'main'; commit: string }
  | { state: 'released'; included: Build; defaultSince?: Build; curveFix?: Build };

// Release evidence changes independently of the frozen benchmark. Match both
// model IDs in scheduler order, including the deployed blend for Tiny.
const verified: Record<Size, { models: Pair['optional']; weight?: number } & Status> = {
  Big: { models: ['sm187', 'sm188'], state: 'released', included: 124, defaultSince: 125, curveFix: 125 },
  Small: { models: ['sm195th', 'sm205sio'], state: 'released', included: 125, defaultSince: 125 },
  Tiny: { models: ['sm217tth', 'sm217tio'], weight: 0.68, state: 'released', included: 125, defaultSince: 125 },
};

export function forkStatus(pair: Pair, tinyWeight: number): Status | undefined {
  const entry = verified[pair.size];
  if (!entry || !entry.models.every((id, i) => id === pair.optional[i].toLowerCase())) return;
  if (pair.size === 'Tiny' && entry.weight !== tinyWeight) return;
  return entry;
}

// Individual checkpoints can ship before their current pair. The role describes
// the trained heads, even when both kinds of model are ranked on Instant.
const pending: Status = { state: 'pending' };
const released = (included: Build, defaultSince?: Build): Status => ({ state: 'released', included, defaultSince });
const checkpoints: [trial: string, size: Size, role: 'both' | 'instant', status: Status][] = [
  ['SM183', 'Tiny', 'both', pending],
  ['SM183', 'Tiny', 'instant', pending],
  ['SM185', 'Small', 'both', pending],
  ['SM185', 'Small', 'instant', pending],
  ['SM187', 'Big', 'both', released(124, 125)],
  ['SM188', 'Big', 'instant', released(124, 125)],
  ['SM189', 'Tiny', 'instant', released(124)],
  ['SM195', 'Small', 'both', released(124, 125)],
  ['SM197', 'Small', 'instant', released(124)],
  ['SM197', 'Tiny', 'both', released(124)],
  ['SM204', 'Tiny', 'instant', released(125)],
  ['SM205', 'Small', 'instant', released(125, 125)],
  ['SM209', 'Tiny', 'both', released(125)],
  ['SM217', 'Tiny', 'both', released(125, 125)],
  ['SM217', 'Tiny', 'instant', released(125, 125)],
  ['SM222', 'Tiny', 'instant', pending],
  ['SM223', 'Tiny', 'instant', pending],
];

export function checkpointStatus(row: RankedModel): Status | undefined {
  const role = row.curve === null ? 'instant' : 'both';
  return checkpoints.find(([id, size, head]) => id === row.id && size === row.size && head === role)?.[3];
}

function Release({ build }: { build: Build }) {
  const tag = tags[build];
  return <a href={fork + '/releases/tag/' + encodeURIComponent(tag)} title={tag}>build {build}</a>;
}

export function Availability({ status }: { status?: Status }) {
  if (!status) return 'Version unverified';
  if (status.state === 'pending') return <span className="fork-pending">Not yet integrated</span>;
  if (status.state === 'main') return <><a href={fork + '/commit/' + status.commit}>On main</a> · Unreleased</>;
  if (!status.defaultSince) return <>Included in <Release build={status.included} /></>;
  return <><span className="fork-default">Default</span> since <Release build={status.defaultSince} /></>;
}

export function ForkStatus({ status }: { status?: Status }) {
  return <div className="fork-status"><span>Anki fork</span><span><Availability status={status} /></span></div>;
}

export function ForkHistory({ size, status }: { size: Size; status?: Status }) {
  if (status?.state !== 'released' || !status.defaultSince || status.included === status.defaultSince) return null;
  return <p>The {size} pair was first available behind a switch in <Release build={status.included} />.
    {status.curveFix && <> Its Curve score uses the correction in <a
      href={fork + '/blob/' + encodeURIComponent(tags[status.curveFix]) + '/rslib/src/rwkv/engine.rs'}>{tags[status.curveFix]}</a>.</>}</p>;
}

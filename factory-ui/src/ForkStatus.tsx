import type { Pair, RankedModel, Size } from './types';

const fork = 'https://github.com/JSchoreels/anki';
const tags = {
  124: '26.11b1+fsrs7.build.124',
  126: '26.11b1+fsrs7.build.126',
};
type Build = keyof typeof tags;
type Status =
  | { state: 'pending' }
  | { state: 'main'; commit: string }
  | { state: 'reverted'; included: Build | 125; revertedIn: Build }
  | { state: 'released'; included: Build; defaultSince?: Build; curveFix?: Build };

// Release evidence changes independently of the frozen benchmark. Match both
// model IDs in scheduler order, including the deployed blend for Tiny.
// The release page for withdrawn build 125 is no longer public. Its history
// belongs on the rollback record, never in the set of live release links.
const reverted = (included: Build | 125): Status => ({ state: 'reverted', included, revertedIn: 126 });
const defaults: Record<Size, string> = {
  Big: 'Legacy Big + SM99',
  Small: 'SM118 + SM113',
  Tiny: 'SM130th + SM130io',
};
const verified: Record<Size, { models: Pair['optional']; weight?: number } & Status> = {
  Big: { models: ['sm187', 'sm188'], ...reverted(124) },
  Small: { models: ['sm195th', 'sm205sio'], ...reverted(125) },
  Tiny: { models: ['sm217tth', 'sm217tio'], weight: 0.68, ...reverted(125) },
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
  ['SM187', 'Big', 'both', reverted(124)],
  ['SM188', 'Big', 'instant', reverted(124)],
  ['SM189', 'Tiny', 'instant', released(124)],
  ['SM195', 'Small', 'both', reverted(124)],
  ['SM197', 'Small', 'instant', released(124)],
  ['SM197', 'Tiny', 'both', released(124)],
  ['SM204', 'Tiny', 'instant', released(126)],
  ['SM205', 'Small', 'instant', reverted(125)],
  ['SM209', 'Tiny', 'both', released(126)],
  ['SM217', 'Tiny', 'both', reverted(125)],
  ['SM217', 'Tiny', 'instant', reverted(125)],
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
  if (status.state === 'reverted') return <>Bundled · Reverted in <Release build={status.revertedIn} /></>;
  if (!status.defaultSince) return <>Included in <Release build={status.included} /></>;
  return <><span className="fork-default">Default</span> since <Release build={status.defaultSince} /></>;
}

export function ForkStatus({ status }: { status?: Status }) {
  return <div className="fork-status"><span>Anki fork</span><span><Availability status={status} /></span></div>;
}

export function ForkHistory({ size, status }: { size: Size; status?: Status }) {
  if (status?.state === 'reverted') return <p>{size} uses <strong>{defaults[size]}</strong> in <Release build={status.revertedIn} />.
    The leader pair was the default in withdrawn build 125.{status.included === 124 && <> It was first bundled in <Release build={124} />.</>}</p>;
  if (status?.state !== 'released' || !status.defaultSince || status.included === status.defaultSince) return null;
  return <p>The {size} pair was first available behind a switch in <Release build={status.included} />.
    {status.curveFix && <> Its Curve score uses the correction in <a
      href={fork + '/blob/' + encodeURIComponent(tags[status.curveFix]) + '/rslib/src/rwkv/engine.rs'}>{tags[status.curveFix]}</a>.</>}</p>;
}

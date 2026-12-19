"""Read-only batch lookup of identity and day features for known cards."""
from dataclasses import astuple


def gather(state, known, queries, periods):
    """Use one frozen prefix per call. The caller supplies the trusted prefix entity map."""
    import numpy as np
    import torch

    if not queries or not known:
        raise ValueError("empty prefix or query")
    tables, phases, first = state.frozen
    rows = []
    user = queries[0][0].user
    for entity, day in queries:
        if (entity.user != user or entity != known.get(entity.card) or
                entity.card not in first or type(day) is not int or day < first[entity.card]):
            raise ValueError("unknown entity, changed metadata or inadmissible day")
        rows.append((*astuple(entity)[:4], day))
    blocks = []
    # Each entity type has a different equivalence relation, even when numeric IDs coincide.
    for i, key in enumerate(("card_id", "note_id", "deck_id", "preset_id")):
        positions = {}
        index = [positions.setdefault(row[i], len(positions)) for row in rows]
        if not positions.keys() <= tables[key].keys():
            raise ValueError("missing frozen entity code")
        vectors = torch.stack([tables[key][v] for v in positions])
        blocks.append(vectors[torch.tensor(index)])
    current = torch.tensor([r[4] for r in rows])
    initial = torch.tensor([first[r[0]] for r in rows])
    for phase, period in zip(phases, periods, strict=True):
        for day in (current, initial):
            angles = 2*np.pi/period * ((phase + day) % period)
            blocks.append(torch.stack([torch.sin(angles), torch.cos(angles)], dim=1))
    result = torch.cat(blocks, dim=1)
    if result.shape != (len(rows), 68) or not torch.isfinite(result).all():
        raise ValueError("invalid code matrix")
    return result

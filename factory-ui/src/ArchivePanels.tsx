import { Benchmarks } from './Benchmarks';
import { FamilyHistory } from './FamilyHistory';
import type { Page, Panel } from './Page';
import { ResultArchive } from './Results';
import { Backlog, ExperimentPlan } from './Work';

export const archive: Page = {
  archive: true,
  panels(data) {
    const panels: Panel[] = [
      { id: 'sec-results', label: 'Results', content: <ResultArchive rows={data.results} /> },
      { id: 'headline', label: 'Historical benchmarks', summary: 'Historical benchmark comparisons', content: <Benchmarks data={data} /> },
    ];
    if (data.family) panels.push({
      id: 'sec-family', label: 'Family history', summary: 'November 2026 family comparison', content: <FamilyHistory family={data.family} />,
    });
    panels.push(
      { id: 'sec-plan', label: 'Earlier plans', summary: 'Earlier and deferred plans', content: <ExperimentPlan data={data} archive /> },
      { id: 'sec-backlog', label: 'Backlog history', summary: 'Backlog history', content: <Backlog rows={data.backlog} archive /> },
    );
    return panels;
  },
};

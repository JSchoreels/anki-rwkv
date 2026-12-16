import { createRoot } from 'react-dom/client';
import { DonationCampaign } from './DonationCampaign';

const app = document.getElementById('app')!;
// Use the same public request that clients discover before React replaces the fallback.
const requestUrl = app.querySelector<HTMLAnchorElement>('#campaign-request')?.href;
createRoot(app).render(<DonationCampaign requestUrl={requestUrl} />);

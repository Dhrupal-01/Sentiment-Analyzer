import { useCallback, useEffect, useState } from 'react';
import { parseSiteData, type SiteData } from './siteData';

/** Where the build puts public/data/site-data.json, under the site's base path. */
export const SITE_DATA_URL = `${import.meta.env.BASE_URL}data/site-data.json`;

/** Fetch the site's data and check it against its schema; any failure says what went wrong. */
export async function fetchSiteData(fetcher: typeof fetch = fetch): Promise<SiteData> {
  const response = await fetcher(SITE_DATA_URL);
  if (!response.ok) {
    throw new Error(`The site's data could not be loaded: HTTP ${response.status}.`);
  }
  return parseSiteData(await response.json());
}

export type SiteDataState =
  { status: 'loading' } | { status: 'ready'; data: SiteData } | { status: 'failed'; error: string };

/** The site's data as it loads, and a way to load it again after a failure. */
export function useSiteData(fetcher: typeof fetch = fetch): [SiteDataState, () => void] {
  const [state, setState] = useState<SiteDataState>({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    fetchSiteData(fetcher).then(
      (data) => current && setState({ status: 'ready', data }),
      (error: unknown) =>
        current &&
        setState({
          status: 'failed',
          error: error instanceof Error ? error.message : String(error),
        })
    );
    return () => {
      current = false;
    };
  }, [fetcher, attempt]);
  const retry = useCallback(() => {
    setState({ status: 'loading' });
    setAttempt((n) => n + 1);
  }, []);
  return [state, retry];
}

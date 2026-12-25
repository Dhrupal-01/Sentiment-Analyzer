import { Component, Suspense, lazy, useEffect, useState, type ReactNode } from 'react';
import { Moon, Sun } from 'lucide-react';
import { DataText } from './components/Num';
import { Notice, Skeleton } from './components/primitives';
import type { SiteData } from './data/siteData';
import { useSiteData, type SiteDataState } from './data/useSiteData';
import { buildHash, useHashRoute, type Page } from './lib/router';

const ResultsPage = lazy(() => import('./pages/ResultsPage'));
const ExplorePage = lazy(() => import('./pages/ExplorePage'));
const TryPage = lazy(() => import('./pages/TryPage'));

const NAV: { page: Page; label: string }[] = [
  { page: 'results', label: 'Results' },
  { page: 'explore', label: 'Explore' },
  { page: 'try', label: 'Try a headline' },
];

const TITLES: Record<Page, string> = {
  results: 'Results',
  explore: 'Explore the headlines',
  try: 'Try a headline',
};

const SOURCE_URL = 'https://github.com/Dhrupal-01/Sentiment-Analyzer';

type Theme = 'light' | 'dark';

function readStoredTheme(): Theme | null {
  try {
    const value = window.localStorage.getItem('theme');
    return value === 'light' || value === 'dark' ? value : null;
  } catch {
    // Storage can be unavailable (private mode); the system theme is used instead.
    return null;
  }
}

function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    const stored = readStoredTheme();
    if (stored) return stored;
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = () =>
    setTheme((current) => {
      const next = current === 'dark' ? 'light' : 'dark';
      try {
        window.localStorage.setItem('theme', next);
      } catch {
        // Storage can be unavailable (private mode); the choice then lasts for this visit.
      }
      return next;
    });
  return [theme, toggle];
}

export function App({ fetcher }: { fetcher?: typeof fetch }) {
  const route = useHashRoute();
  const [theme, toggleTheme] = useTheme();
  const [site, retry] = useSiteData(fetcher);

  useEffect(() => {
    document.title = `${TITLES[route.page]} | News Sentiment Analyzer`;
  }, [route.page]);

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar__inner">
          <a className="wordmark" href={buildHash('results')}>
            <span className="wordmark__glyph" aria-hidden="true">
              <span />
              <span />
              <span />
            </span>
            News Sentiment Analyzer
          </a>
          <nav className="nav" aria-label="Main">
            {NAV.map((item) => (
              <a
                key={item.page}
                className="nav__link"
                href={buildHash(item.page)}
                aria-current={route.page === item.page ? 'page' : undefined}
              >
                {item.label}
              </a>
            ))}
          </nav>
          <div className="topbar__end">
            <button
              type="button"
              className="icon-button"
              onClick={toggleTheme}
              aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            >
              {theme === 'dark' ? (
                <Sun size={17} aria-hidden="true" />
              ) : (
                <Moon size={17} aria-hidden="true" />
              )}
            </button>
          </div>
        </div>
      </header>

      <main className="main" id="main">
        <PageBoundary key={route.page}>
          <Suspense fallback={<Loading />}>
            <WithSiteData site={site} retry={retry}>
              {(data) =>
                route.page === 'results' ? (
                  <ResultsPage data={data} />
                ) : route.page === 'explore' ? (
                  <ExplorePage data={data} />
                ) : (
                  <TryPage data={data} />
                )
              }
            </WithSiteData>
          </Suspense>
        </PageBoundary>
      </main>

      <footer className="footer">
        <div className="footer__inner">
          {site.status === 'ready' ? (
            <span>
              Data:{' '}
              {site.data.datasets.map((d, i) => (
                <span key={d.key}>
                  {i > 0 ? '; ' : ''}
                  <DataText>{d.name}</DataText> (<DataText>{d.licence}</DataText>)
                </span>
              ))}
              . Citations and licences are on the Explore page.
            </span>
          ) : (
            <span />
          )}
          <span>
            <a href={SOURCE_URL}>Source on GitHub</a>
          </span>
        </div>
      </footer>
    </div>
  );
}

function Loading() {
  return (
    <div className="page" style={{ paddingTop: 40 }}>
      <Skeleton height={320} />
    </div>
  );
}

/** A page that needs the site's data: a placeholder while it loads, and its error if it fails. */
function WithSiteData({
  site,
  retry,
  children,
}: {
  site: SiteDataState;
  retry: () => void;
  children: (data: SiteData) => ReactNode;
}) {
  if (site.status === 'loading') return <Loading />;
  if (site.status === 'failed') {
    return (
      <div className="page" style={{ paddingTop: 40 }}>
        <Notice
          tone="error"
          title="The site's data could not be read"
          actions={
            <button type="button" className="button" onClick={retry}>
              Try again
            </button>
          }
        >
          {site.error}
        </Notice>
      </div>
    );
  }
  return <>{children(site.data)}</>;
}

/**
 * A page that fails to render, or whose code fails to download (an old tab after a new
 * deployment, say), shows its error and a way to reload, instead of a blank page. Each page
 * has its own, so the others still open.
 */
class PageBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: unknown): { error: Error } {
    return { error: error instanceof Error ? error : new Error(String(error)) };
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="page" style={{ paddingTop: 40 }}>
        <Notice
          tone="error"
          title="This page could not be shown"
          actions={
            <button type="button" className="button" onClick={() => window.location.reload()}>
              Reload the page
            </button>
          }
        >
          {this.state.error.message}
        </Notice>
      </div>
    );
  }
}

export default App;

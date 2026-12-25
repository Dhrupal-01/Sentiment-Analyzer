import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiClient } from '../api/client';
import { ValenceMarker } from '../components/primitives';
import { TokenMarkup } from '../components/TokenMarkup';
import HeadlinesPage from '../pages/HeadlinesPage';

afterEach(() => {
  vi.restoreAllMocks();
});

describe('TokenMarkup', () => {
  it('marks words by the direction they moved the score', () => {
    const { container } = render(
      <TokenMarkup
        text="Not a bad quarter"
        attributions={[
          { token: 'Not', weight: 0.9 },
          { token: 'a', weight: 0 },
          { token: 'bad', weight: -0.3 },
          { token: 'quarter', weight: 0 },
        ]}
      />
    );
    const marked = container.querySelectorAll('.markup__token');
    expect(marked).toHaveLength(2);
    expect(marked[0]).toHaveAttribute('data-sign', 'positive');
    expect(marked[1]).toHaveAttribute('data-sign', 'negative');
    expect(container.textContent).toContain('quarter');
  });
});

describe('ValenceMarker', () => {
  it('describes the score for screen readers', () => {
    render(<ValenceMarker score={-0.45} label="negative" />);
    expect(screen.getByRole('img')).toHaveAttribute(
      'aria-label',
      'Score −0.45 on a scale from −1 to +1'
    );
  });
});

describe('HeadlinesPage', () => {
  it('shows stored labels for list-shaped predictions instead of "unscored"', async () => {
    vi.spyOn(apiClient, 'listTopics').mockResolvedValue({
      total: 1,
      topics: [
        {
          id: 7,
          name: 'markets',
          query: 'stocks',
          is_active: true,
          created_at: '2026-10-01T00:00:00Z',
          article_count: 1,
        },
      ],
    });
    vi.spyOn(apiClient, 'getTopicSummary').mockResolvedValue({
      topic_id: 7,
      topic_name: 'markets',
      model_name: 'vader',
      total_headlines: 1,
      sentiment_distribution: { positive: 0, neutral: 0, negative: 1 },
      sentiment_percentages: { positive: 0, neutral: 0, negative: 100 },
      average_score: -0.6,
      date_range: { start: null, end: null },
    });
    vi.spyOn(apiClient, 'getTopicTrend').mockResolvedValue({
      topic_id: 7,
      topic_name: 'markets',
      model_name: 'vader',
      time_series: [],
    });
    vi.spyOn(apiClient, 'getTopicHeadlines').mockResolvedValue({
      total: 1,
      page: 1,
      page_size: 100,
      total_pages: 1,
      items: [
        {
          id: 1,
          title: 'Bank collapses amid fraud probe',
          url: 'https://example.com/1',
          outlet: 'Reuters',
          published_at: '2026-10-02T09:00:00Z',
          topic: 'markets',
          provider: 'gdelt',
          predictions: [
            {
              model_name: 'vader',
              model_version: '3.3.2',
              label: 'negative',
              score: -0.6,
              probabilities: {},
              created_at: '2026-10-02T09:00:00Z',
            },
          ],
        },
      ],
    });

    render(
      <HeadlinesPage
        params={new URLSearchParams()}
        replaceParams={() => undefined}
        registeredModels={['vader']}
      />
    );

    expect(await screen.findByText('Bank collapses amid fraud probe')).toBeInTheDocument();
    const list = within(screen.getByRole('list'));
    expect(list.getByText('\u22120.60')).toBeInTheDocument();
    expect(list.getByText('Negative')).toBeInTheDocument();
  });
});

describe('HeadlinesPage admin flag', () => {
  const renderEmpty = async () => {
    vi.spyOn(apiClient, 'listTopics').mockResolvedValue({ total: 0, topics: [] });
    render(
      <HeadlinesPage
        params={new URLSearchParams()}
        replaceParams={() => undefined}
        registeredModels={['vader']}
      />
    );
    expect(await screen.findByText('No topics yet')).toBeInTheDocument();
  };

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it('hides "Add topic" unless VITE_ENABLE_ADMIN is set', async () => {
    vi.stubEnv('VITE_ENABLE_ADMIN', '');
    await renderEmpty();
    expect(screen.queryByRole('button', { name: /add topic/i })).not.toBeInTheDocument();
  });

  it('shows "Add topic" and asks for the API key when VITE_ENABLE_ADMIN=true', async () => {
    vi.stubEnv('VITE_ENABLE_ADMIN', 'true');
    await renderEmpty();
    await userEvent.click(screen.getByRole('button', { name: /add topic/i }));
    expect(screen.getByLabelText(/api key/i)).toHaveAttribute('type', 'password');
  });
});
